# -*- coding: utf-8 -*-
"""
Unified Model Module

Contains model factory functions and all model architectures:
- DynamicSurvivalModel (base)
- EnhancedDynamicSurvivalModel (advanced features)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import warnings
from typing import Dict, Optional, List, Tuple, Type, Any, Union
from pathlib import Path
import torchvision.models as models

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    timm = None
    _HAS_TIMM = False

from .config import Config

# Timm encoder registry: known-good timm model names for survival analysis
_TIMM_REGISTRY = {
    'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2',
    'convnext_tiny', 'convnext_small',
    'vit_small_patch16_224', 'vit_tiny_patch16_224',
    'mobilenetv3_small_100', 'mobilenetv3_large_100',
}


def compute_risk_at_horizon(h_days: float, hazard_probs: torch.Tensor,
                            surv_curve: torch.Tensor, K: int,
                            bin_size_days: float) -> torch.Tensor:
    max_edge = bin_size_days * K
    if h_days >= max_edge:
        S_h = surv_curve[:, -1]
        return (1.0 - S_h).unsqueeze(-1)

    q = h_days / bin_size_days
    if abs(q - round(q)) < 1e-8 and q > 0:
        k = int(round(q)) - 1
        frac = 1.0
    else:
        k = int(h_days // bin_size_days)
        frac = (h_days - k * bin_size_days) / bin_size_days

    if k == 0:
        S_prev = torch.ones_like(surv_curve[:, 0])
    else:
        S_prev = surv_curve[:, k - 1]

    one_minus_p = (1.0 - hazard_probs[:, k]).clamp(min=1e-8)
    S_h = S_prev * torch.pow(one_minus_p, float(frac))
    return (1.0 - S_h).unsqueeze(-1)


# =============================================================================
# Discrete Hazard Head
# =============================================================================
class DiscreteHazardHead(nn.Module):
    """
 Neural network head for discrete-time hazard prediction with parameter sharing.

 Uses time embedding so that hazard(t) = f(feature, time_embedding)
 instead of outputting K independent logits. This shares parameters across
 time bins, which is more stable for small datasets.

 Architecture:
   For each bin k: logit_k = MLP(concat(fused_features, time_embed(k)))
 """

    def __init__(self, input_dim: int, num_bins: int = 12, hidden_dim: Optional[int] = None,
                 dropout: float = 0.3, time_embed_dim: int = 16):
        super().__init__()
        self.num_bins = num_bins
        if hidden_dim is None:
            hidden_dim = input_dim // 2

        # Time embedding for bin indices (parameter-sharing across bins)
        self.time_embed_dim = time_embed_dim
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # Shared MLP: takes (features, time_embed) -> single hazard logit
        self.shared_head = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        # Pre-compute normalized bin positions [0, 1]
        self.register_buffer(
            'bin_positions',
            torch.linspace(0, 1, num_bins).unsqueeze(-1)  # [K, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, input_dim] fused features
        Returns:
            hazard_logits: [B, K] logits for each time bin
        """
        B = x.shape[0]
        K = self.num_bins

        # Get time embeddings for all bins: [K, time_embed_dim]
        t_emb = self.time_embed(self.bin_positions)  # [K, time_embed_dim]

        # Expand for batch: x -> [B, K, input_dim], t_emb -> [B, K, time_embed_dim]
        x_expanded = x.unsqueeze(1).expand(B, K, -1)           # [B, K, input_dim]
        t_expanded = t_emb.unsqueeze(0).expand(B, K, -1)       # [B, K, time_embed_dim]

        # Concat and pass through shared head
        combined = torch.cat([x_expanded, t_expanded], dim=-1)  # [B, K, input_dim+time_embed_dim]
        logits = self.shared_head(combined).squeeze(-1)         # [B, K]

        return logits


# =============================================================================
# Auxiliary Image-Specific Head (direct CNN supervision)
# =============================================================================
class ImageAuxiliaryHead(nn.Module):
    """Auxiliary survival head that operates directly on image embeddings.

    Purpose: Provide direct gradient signal to the CNN encoder, bypassing the
    fusion layer.  Without this, CNN gradients are diluted through:
        image → CNN → [CONCAT/CrossAttn with labs,drugs,t] → MLP → survival_loss
    which causes modality laziness — the fusion layer learns to rely on labs/drugs
    and the CNN gets weak/noisy gradients.

    With the auxiliary head, the CNN also gets a direct path:
        image → CNN → aux_head → aux_survival_loss
    giving it a clear, undiluted signal that its features must be survival-predictive.

    Architecture:
        image_embedding (IMAGE_OUT_DIM) → LayerNorm → Linear → ReLU → Dropout → Linear → 1
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Small init to prevent aux head from dominating early training
        nn.init.xavier_uniform_(self.head[1].weight, gain=0.5)
        nn.init.zeros_(self.head[1].bias)
        nn.init.xavier_uniform_(self.head[4].weight, gain=0.1)
        nn.init.zeros_(self.head[4].bias)

    def forward(self, image_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image_embedding: [B, IMAGE_OUT_DIM] — raw image encoder output
        Returns:
            aux_risk: [B, 1] — image-only log-hazard for auxiliary loss
        """
        return self.head(image_embedding)


class TabularAuxiliaryHead(nn.Module):
    """Auxiliary survival head on concatenated tabular (labs+drugs) features.
    Provides per-modality C-index for OGM-GE comparison.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.xavier_uniform_(self.head[1].weight, gain=0.5)
        nn.init.zeros_(self.head[1].bias)
        nn.init.xavier_uniform_(self.head[4].weight, gain=0.1)
        nn.init.zeros_(self.head[4].bias)

    def forward(self, tabular_embedding: torch.Tensor) -> torch.Tensor:
        return self.head(tabular_embedding)


def _create_output_head(cfg: Config, input_dim: int) -> nn.Module:
    """
 Create the appropriate survival head based on configuration.

 Args:
 cfg: Configuration object with SURVIVAL_HEAD_TYPE
 input_dim: Dimension of input features (typically FUSION_HIDDEN_DIM)

 Returns:
 nn.Module for survival prediction
 """
    head_type = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower()
    dropout = getattr(cfg, 'FUSION_DROPOUT', 0.3)

    if head_type == 'discrete':
        dh_cfg = getattr(cfg, 'DISCRETE_HAZARD', None)
        num_bins = dh_cfg.get_num_bins() if dh_cfg else 24
        print(f"  Creating Discrete Hazard Head (K={num_bins} bins, "
              f"from ceil({dh_cfg.MAX_HORIZON_DAYS}/{dh_cfg.BIN_SIZE_DAYS}))")
        return DiscreteHazardHead(
            input_dim=input_dim,
            num_bins=num_bins,
            hidden_dim=input_dim // 2,
            dropout=dropout
        )
    else:
        print(" Creating Cox Hazard Head (single output)")
        return nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, 1)
        )


# =============================================================================
class MutationEncoder(nn.Module):

    def __init__(self, cfg: Config, n_mut_genes: int = 5000):
        super().__init__()
        self.cfg = cfg
        out_dim = getattr(cfg, 'MUTATION_OUT_DIM', 64)
        dropout = getattr(cfg, 'MUTATION_DROPOUT', 0.3)
        hidden = min(512, n_mut_genes // 2)
        if hidden < 64:
            hidden = 64

        self.encoder = nn.Sequential(
            nn.Linear(n_mut_genes, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        n_params = sum(p.numel() for p in self.parameters())
        print(f"  MutationEncoder: {n_mut_genes} -> {hidden} -> {out_dim} "
              f"({n_params/1e6:.2f}M params)")

    def forward(self, mutation: torch.Tensor, mutation_mask: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(mutation)
        feat = feat * mutation_mask.unsqueeze(-1)
        return feat


class OmicsOnlyModel(nn.Module):
    """Ablation model using raw omics vectors (expression + mutation) via MLP."""

    def __init__(self, cfg: Config, n_expr_genes: int = 5000, n_mut_genes: int = 0):
        super().__init__()
        self.cfg = cfg
        self._head_type = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower()
        self._n_expr = n_expr_genes
        self._n_mut = n_mut_genes
        n_input = n_expr_genes + n_mut_genes

        hidden_dim = 256
        dropout = 0.3

        self.omics_encoder = nn.Sequential(
            nn.Linear(n_input, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.t_embedding = None
        proj_input_dim = hidden_dim
        if cfg.DYNAMIC_T_INPUT and cfg.USE_T_EMBEDDING:
            self.t_embedding = TEmbedding(cfg)
            proj_input_dim += cfg.T_EMBED_DIM

        self.projection = nn.Sequential(
            nn.Linear(proj_input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        if self._head_type == 'discrete':
            dh_cfg = getattr(cfg, 'DISCRETE_HAZARD', None)
            num_bins = dh_cfg.get_num_bins() if dh_cfg else 24
            self.output_head = DiscreteHazardHead(
                input_dim=128, num_bins=num_bins, hidden_dim=64, dropout=dropout)
        else:
            self.output_head = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        self.aux_image_head = None
        self.aux_tabular_head = None

    def forward(self, batch):
        parts_omics = []
        if 'expression' in batch and self._n_expr > 0:
            parts_omics.append(batch['expression'])
        if 'mutation' in batch and self._n_mut > 0:
            parts_omics.append(batch['mutation'])

        if len(parts_omics) == 0:
            raise ValueError("OmicsOnlyModel requires 'expression' and/or 'mutation' in batch")

        omics_input = torch.cat(parts_omics, dim=-1) if len(parts_omics) > 1 else parts_omics[0]
        omics_feat = self.omics_encoder(omics_input)

        parts = [omics_feat]
        if self.t_embedding is not None and 't_month' in batch:
            parts.append(self.t_embedding(batch['t_month']))

        fused = torch.cat(parts, dim=-1)
        features = self.projection(fused)

        if self._head_type == 'discrete':
            hazard_logits = self.output_head(features)
            hazard_probs = torch.sigmoid(hazard_logits)
            surv_curve = torch.cumprod(1.0 - hazard_probs, dim=-1)
            rank_score = (1.0 - surv_curve[:, -1]).unsqueeze(-1)
            _nan = torch.full_like(rank_score, float('nan'))
            return {
                'head_type': 'discrete',
                'risk_score': rank_score,
                'rank_score': rank_score,
                'surv_curve': surv_curve,
                'hazard_logits': hazard_logits,
                'cox_hazard': _nan,
                'log_hazard': _nan,
                'surv_prob': surv_curve,
                'fused_features': features,
                'image_embedding': None,
                'fusion_weights': None,
                'fusion_attention': None,
            }
        else:
            log_hazard = self.output_head(features)
            return {
                'head_type': 'cox',
                'log_hazard': log_hazard,
                'risk_score': log_hazard,
                'cox_hazard': log_hazard,
                'fused_features': features,
                'image_embedding': None,
                'fusion_weights': None,
                'fusion_attention': None,
            }

    def get_parameter_groups(self, base_lr):
        return [{'params': self.parameters(), 'lr': base_lr}]

    def set_image_backbone_trainable(self, trainable: bool):
        pass

    def unfreeze_image_stage(self, stage: int, keep_bn_frozen: bool = True):
        pass

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


ExpressionOnlyModel = OmicsOnlyModel


# Image-Only Student Model (for knowledge distillation)
# =============================================================================
class ImageOnlyStudentModel(nn.Module):
    """Student model for knowledge distillation.

    Supports three modes:
    1. Image-only: image_encoder → MLP → survival_head
    2. Image + Summary Clinical: image + last lab values → MLP → head
    3. Dual-path (Expression + Image): expr_MLP + image_CNN → fusion → head
       For external validation where raw gene expression is available.

    The image encoder is initialized from the teacher's image encoder.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self._head_type = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower()

        dist_cfg = cfg.DISTILLATION
        hidden_dim = dist_cfg.STUDENT_HIDDEN_DIM
        dropout = dist_cfg.STUDENT_DROPOUT
        n_layers = dist_cfg.STUDENT_NUM_LAYERS

        # Mode flags
        self._use_summary_clinical = getattr(dist_cfg, 'STUDENT_USE_SUMMARY_CLINICAL', False)
        self._num_clinical_features = getattr(dist_cfg, 'STUDENT_NUM_CLINICAL_FEATURES', 10)
        self._use_expression = getattr(dist_cfg, 'STUDENT_USE_EXPRESSION', False)
        self._n_genes = getattr(dist_cfg, 'STUDENT_N_GENES', 0)

        expression_only = getattr(dist_cfg, 'EXPRESSION_ONLY_MODE', False)
        if expression_only:
            self._use_summary_clinical = False

        # Image encoder (same architecture as teacher)
        self.image_encoder = ImageEncoder(cfg)

        # T embedding (same as teacher for dynamic-t)
        if cfg.DYNAMIC_T_INPUT and cfg.USE_T_EMBEDDING:
            self.t_embedding = TEmbedding(cfg)
        else:
            self.t_embedding = None

        # Expression MLP (dual-path mode)
        self.expr_encoder = None
        expr_out_dim = 0
        if self._use_expression and self._n_genes > 0:
            # Bottleneck MLP: n_genes → 512 → expr_hidden
            expr_hidden = getattr(dist_cfg, 'STUDENT_EXPR_HIDDEN_DIM', 128)
            self.expr_encoder = nn.Sequential(
                nn.Linear(self._n_genes, 512),
                nn.LayerNorm(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(512, expr_hidden),
                nn.LayerNorm(expr_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            expr_out_dim = expr_hidden
            print(f"  Student expression MLP: {self._n_genes} → 512 → {expr_hidden}")

        # Projection from combined features to hidden
        proj_input_dim = cfg.IMAGE_OUT_DIM + expr_out_dim
        if self.t_embedding is not None:
            proj_input_dim += cfg.T_EMBED_DIM
        if self._use_summary_clinical:
            proj_input_dim += self._num_clinical_features
            self.clinical_proj = nn.Sequential(
                nn.Linear(self._num_clinical_features, self._num_clinical_features),
                nn.LayerNorm(self._num_clinical_features),
                nn.ReLU(inplace=True),
            )

        layers = []
        in_dim = proj_input_dim
        for i in range(n_layers):
            out_dim = hidden_dim if i < n_layers - 1 else hidden_dim
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_dim = out_dim
        self.projection = nn.Sequential(*layers)

        # Survival head (same type as teacher)
        if self._head_type == 'discrete':
            dh_cfg = getattr(cfg, 'DISCRETE_HAZARD', None)
            num_bins = dh_cfg.get_num_bins() if dh_cfg else 24
            self.output_head = DiscreteHazardHead(
                input_dim=hidden_dim,
                num_bins=num_bins,
                hidden_dim=hidden_dim // 2,
                dropout=dropout,
            )
        else:
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Image encoding
        img_feat = self.image_encoder(batch['image'], batch['image_mask'])
        image_embedding = img_feat

        # Build feature parts
        parts = [img_feat]

        # Expression branch (dual-path)
        if self.expr_encoder is not None and 'expression' in batch:
            expr_feat = self.expr_encoder(batch['expression'])
            # Mask by expression availability
            if 'expression_mask' in batch:
                expr_feat = expr_feat * batch['expression_mask'].unsqueeze(-1)
            parts.append(expr_feat)

        # T embedding
        if self.t_embedding is not None and 't_month' in batch:
            t_feat = self.t_embedding(batch['t_month'])
            parts.append(t_feat)

        # Summary clinical features (last-timepoint lab values)
        if self._use_summary_clinical and 'summary_clinical' in batch:
            clin_feat = self.clinical_proj(batch['summary_clinical'])
            parts.append(clin_feat)

        combined = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        fused = self.projection(combined)

        head_out = self.output_head(fused)

        if self._head_type == 'discrete':
            hazard_logits = head_out
            K = self.cfg.DISCRETE_HAZARD.get_num_bins()
            hazard_probs = torch.sigmoid(hazard_logits)
            surv_curve = torch.cumprod(1.0 - hazard_probs, dim=-1)
            rank_score = (1.0 - surv_curve[:, -1]).unsqueeze(-1)

            bin_size = float(self.cfg.DISCRETE_HAZARD.BIN_SIZE_DAYS)
            risk_1y = compute_risk_at_horizon(365.0, hazard_probs, surv_curve, K, bin_size)
            risk_2y = compute_risk_at_horizon(730.0, hazard_probs, surv_curve, K, bin_size)
            _nan = torch.full_like(rank_score, float('nan'))

            return {
                'head_type': 'discrete',
                'risk_score': rank_score,
                'rank_score': rank_score,
                'risk_1y': risk_1y,
                'risk_2y': risk_2y,
                'surv_curve': surv_curve,
                'hazard_logits': hazard_logits,
                'cox_hazard': _nan,
                'log_hazard': _nan,
                'surv_prob': surv_curve,
                'fused_features': fused,
                'image_embedding': image_embedding,
                'fusion_weights': None,
                'fusion_attention': None,
            }
        else:
            hazard = head_out
            return {
                'head_type': 'cox',
                'risk_score': hazard,
                'cox_hazard': hazard,
                'log_hazard': hazard,
                'fused_features': fused,
                'image_embedding': image_embedding,
                'fusion_weights': None,
                'fusion_attention': None,
            }

    def get_parameter_groups(self, base_lr: float) -> list:
        backbone_mult = getattr(self.cfg, 'IMAGE_BACKBONE_LR_MULT', 0.01)
        groups = self.image_encoder.get_parameter_groups(base_lr, backbone_mult)

        other_params = []
        for name, module in [
            ('t_embedding', self.t_embedding),
            ('expr_encoder', self.expr_encoder),
            ('clinical_proj', getattr(self, 'clinical_proj', None)),
            ('projection', self.projection),
            ('output_head', self.output_head),
        ]:
            if module is not None:
                other_params.extend(list(module.parameters()))
        if other_params:
            groups.append({'params': other_params, 'lr': base_lr, 'name': 'student_head'})
        return groups

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def set_image_backbone_trainable(self, trainable: bool):
        if self.image_encoder is not None:
            self.image_encoder.set_backbone_trainable(trainable)

    def unfreeze_image_stage(self, stage: int, keep_bn_frozen: bool = True):
        if self.image_encoder is not None and hasattr(self.image_encoder, 'unfreeze_stage'):
            self.image_encoder.unfreeze_stage(stage, keep_bn_frozen=keep_bn_frozen)


# =============================================================================
# Model Factory (Single Entry Point)
# =============================================================================
def get_model_class(cfg: Config) -> Type:
    """Get the appropriate model class based on configuration."""
    use_enhanced = getattr(cfg, 'USE_ENHANCED_MODEL', False)
    if use_enhanced:
        return EnhancedDynamicSurvivalModel
    return DynamicSurvivalModel


def create_model(cfg: Config, **kwargs) -> nn.Module:
    """Create model instance from configuration."""
    ModelClass = get_model_class(cfg)
    return ModelClass(cfg, **kwargs)


def create_student_model(cfg: Config) -> ImageOnlyStudentModel:
    """Create image-only student model for distillation."""
    return ImageOnlyStudentModel(cfg)



def print_model_info(cfg: Config) -> None:
    """Print model configuration."""
    use_enhanced = getattr(cfg, 'USE_ENHANCED_MODEL', False)
    print(f"\nModel: {'Enhanced' if use_enhanced else 'Base'} DynamicSurvivalModel")
    print(f"  Gene Expression: {getattr(cfg, 'USE_GENE_EXPRESSION', True)}")
    print(f"  Lab Values: {getattr(cfg, 'USE_LAB_VALUES', True)}")


# ==================== Simple CNN (Fallback) ====================

class SimpleCNNEncoder(nn.Module):
    """Simple CNN encoder (fallback)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        in_channels = cfg.IMAGE_INPUT_CHANNELS
        out_dim = cfg.IMAGE_OUT_DIM
        hidden_dims = cfg.CNN_HIDDEN_DIMS
        dropout = cfg.CNN_DROPOUT

        layers = []
        prev_dim = in_channels

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Conv2d(prev_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout)
            ])
            prev_dim = hidden_dim

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(hidden_dims[-1], out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        features = self.conv(x)
        features = self.pool(features)
        features = features.view(batch_size, -1)
        features = self.fc(features)
        return features


# ==================== Lightweight CNN (Trainable from scratch) ====================

class LightweightCNNEncoder(nn.Module):
    """Lightweight CNN encoder designed to be trained from scratch.

    Appropriate capacity for small/medium datasets (~100-1000 patients).
    No pretrained weights — all layers are trainable from epoch 0.

    Architecture: 5 conv blocks with increasing channels, global average pool,
    then a projection MLP. ~1.2M parameters (vs 11M for ResNet-18).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        in_channels = cfg.IMAGE_INPUT_CHANNELS
        out_dim = cfg.IMAGE_OUT_DIM
        dropout = cfg.CNN_DROPOUT

        # 5 conv blocks: 2ch -> 32 -> 64 -> 128 -> 256 -> 256
        self.features = nn.Sequential(
            # Block 1: 224x224 -> 112x112
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Block 2: 112x112 -> 56x56
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),

            # Block 3: 56x56 -> 28x28
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Block 4: 28x28 -> 14x14
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),

            # Block 5: 14x14 -> 7x7
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True),
        )

        # Kaiming init for all conv layers
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"  LightweightCNN: {in_channels}ch -> 256d -> {out_dim}d "
              f"({n_params/1e6:.2f}M params, fully trainable)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.proj(x)
        return x

    def set_backbone_trainable(self, trainable: bool):
        """All layers always trainable — no-op for compatibility."""
        pass

    def unfreeze_stage(self, stage: int, keep_bn_frozen: bool = True):
        """No-op — all layers are always trainable."""
        pass

    def get_parameter_groups(self, base_lr: float, backbone_lr_mult: float = 0.1):
        """All params at IMAGE_LR_MULT * base_lr (default 1.0 = full LR)."""
        img_lr_mult = getattr(self.cfg, 'IMAGE_LR_MULT', 1.0)
        effective_lr = base_lr * img_lr_mult
        return [{'params': list(self.parameters()), 'lr': effective_lr, 'name': 'lightweight_cnn'}]


# ==================== ResNet Encoder ====================

class ResNetEncoder(nn.Module):
    """ResNet-based image encoder with proper BN freeze."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        encoder_type = cfg.IMAGE_ENCODER
        in_channels = cfg.IMAGE_INPUT_CHANNELS
        out_dim = cfg.IMAGE_OUT_DIM
        pretrained = cfg.IMAGE_PRETRAINED

        if encoder_type == 'resnet18':
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet18(weights=weights)
            backbone_out_features = 512
        elif encoder_type == 'resnet34':
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet34(weights=weights)
            backbone_out_features = 512
        elif encoder_type == 'resnet50':
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet50(weights=weights)
            backbone_out_features = 2048
        else:
            raise ValueError(f"Unknown ResNet type: {encoder_type}")

        original_conv1 = backbone.conv1
        self.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=7, stride=2, padding=3, bias=False
        )

        if pretrained and in_channels != 3:
            with torch.no_grad():
                if in_channels == 2:
                    self.conv1.weight[:, 0] = original_conv1.weight[:, 0]
                    self.conv1.weight[:, 1] = (original_conv1.weight[:, 1] +
                                               original_conv1.weight[:, 2]) / 2
                elif in_channels == 1:
                    self.conv1.weight[:, 0] = original_conv1.weight.mean(dim=1)
                else:
                    for i in range(in_channels):
                        self.conv1.weight[:, i] = original_conv1.weight[:, i % 3]
        elif not pretrained:
            nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        proj_dropout = getattr(cfg, 'CNN_DROPOUT', 0.3)
        self.proj = nn.Sequential(
            nn.Dropout(proj_dropout),
            nn.Linear(backbone_out_features, out_dim),
            nn.ReLU(inplace=True)
        )

        self._backbone_frozen = False
        self._freeze_bn_stats = getattr(cfg, 'FREEZE_IMAGE_BN_STATS', True)
        self._freeze_mode = getattr(cfg, 'IMAGE_FREEZE_MODE', 'full')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.proj(x)

        return x

    def train(self, mode: bool = True):
        super().train(mode)
        if self._backbone_frozen and self._freeze_bn_stats:
            self._set_bn_eval()
        return self

    def _set_bn_eval(self):
        """Set all frozen BN layers to eval mode."""
        frozen_modules = self._get_frozen_modules()
        for module in frozen_modules:
            for m in module.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    m.eval()
        # Also check top-level bn1
        if hasattr(self, 'bn1') and not self.bn1.weight.requires_grad:
            self.bn1.eval()

    def _get_frozen_modules(self):
        """Return list of modules that should be frozen based on freeze_mode."""
        if self._freeze_mode in ('full', 'progressive'):
            return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]
        elif self._freeze_mode == 'partial':
            return [self.conv1, self.bn1, self.layer1, self.layer2]
        else:  # 'none'
            return []

    def _get_trainable_modules(self):
        """Return list of modules that should remain trainable."""
        if self._freeze_mode in ('full', 'progressive'):
            return []  # only proj is trainable; progressive unfreeze happens later
        elif self._freeze_mode == 'partial':
            return [self.layer3, self.layer4]
        else:  # 'none'
            return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]

    def set_backbone_trainable(self, trainable: bool):
        self._backbone_frozen = not trainable

        if not trainable:
            frozen_modules = self._get_frozen_modules()
            trainable_modules = self._get_trainable_modules()

            for module in frozen_modules:
                for param in module.parameters():
                    param.requires_grad = False

            for module in trainable_modules:
                for param in module.parameters():
                    param.requires_grad = True

            for param in self.proj.parameters():
                param.requires_grad = True

            if self._freeze_bn_stats:
                self._set_bn_eval()

            n_frozen = sum(1 for p in self.parameters() if not p.requires_grad)
            n_trainable = sum(1 for p in self.parameters() if p.requires_grad)
            n_frozen_params = sum(p.numel() for p in self.parameters() if not p.requires_grad)
            n_trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"  Image freeze mode='{self._freeze_mode}': "
                  f"{n_frozen} frozen ({n_frozen_params/1e6:.1f}M), "
                  f"{n_trainable} trainable ({n_trainable_params/1e6:.1f}M)")
        else:
            for param in self.parameters():
                param.requires_grad = True

    def unfreeze_stage(self, stage: int, keep_bn_frozen: bool = True):
        """Progressive unfreeze by stage.

        Stage 0: only proj trainable (initial state)
        Stage 1: layer4 unfrozen
        Stage 2: layer3 + layer4 unfrozen
        Stage 3: full backbone unfrozen
        """
        stage_layers = {
            1: [self.layer4],
            2: [self.layer3, self.layer4],
            3: [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4],
        }

        if stage not in stage_layers:
            return

        layers_to_unfreeze = stage_layers[stage]
        for layer in layers_to_unfreeze:
            for param in layer.parameters():
                param.requires_grad = True

        if keep_bn_frozen:
            for layer in layers_to_unfreeze:
                for m in layer.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                        m.eval()
                        for p in m.parameters():
                            p.requires_grad = False

        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        layer_names = {
            1: 'layer4',
            2: 'layer3+layer4',
            3: 'full backbone',
        }
        print(f"  [Progressive Unfreeze] Stage {stage}: {layer_names[stage]} "
              f"unfrozen ({n_trainable/1e6:.2f}M trainable)")

    def get_parameter_groups(self, base_lr: float, backbone_lr_mult: float = 0.1):
        img_lr_mult = getattr(self.cfg, 'IMAGE_LR_MULT', 1.0)
        backbone_params = []
        head_params = []

        for name, param in self.named_parameters():
            if param.requires_grad:
                if name.startswith('proj'):
                    head_params.append(param)
                else:
                    backbone_params.append(param)

        groups = []
        if backbone_params:
            effective_mult = backbone_lr_mult if self._freeze_mode != 'none' else 1.0
            groups.append({'params': backbone_params, 'lr': base_lr * effective_mult * img_lr_mult, 'name': 'backbone'})
        groups.append({'params': head_params, 'lr': base_lr * img_lr_mult, 'name': 'head'})
        return groups


# ==================== Timm Encoder (Extensible Backbone Registry) ====================

class TimmEncoder(nn.Module):
    """Image encoder using timm library for extensible backbone support.

    Supports any timm model: efficientnet_b0, convnext_tiny, vit_small_patch16_224, etc.
    Automatically handles non-3-channel inputs by replacing the first conv layer.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        encoder_name = cfg.IMAGE_ENCODER
        # Strip 'timm:' prefix if present
        if encoder_name.startswith('timm:'):
            encoder_name = encoder_name[5:]

        in_channels = cfg.IMAGE_INPUT_CHANNELS
        out_dim = cfg.IMAGE_OUT_DIM
        pretrained = cfg.IMAGE_PRETRAINED

        if not _HAS_TIMM:
            raise ImportError(
                f"timm is required for encoder '{encoder_name}'. "
                "Install with: pip install timm>=0.9"
            )

        # Create timm model with features_only=False (we want the classifier head removed)
        self.backbone = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0,  # Remove classifier, get features
        )

        # Get feature dimension from the model
        backbone_out_features = self.backbone.num_features

        self.proj = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(backbone_out_features, out_dim),
            nn.ReLU(inplace=True)
        )

        self._backbone_frozen = False
        self._freeze_bn_stats = getattr(cfg, 'FREEZE_IMAGE_BN_STATS', True)
        self._freeze_mode = getattr(cfg, 'IMAGE_FREEZE_MODE', 'full')
        print(f"  TimmEncoder: {encoder_name} -> {backbone_out_features}d -> proj -> {out_dim}d"
              f" (pretrained={pretrained}, in_chans={in_channels})")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # [B, backbone_out_features]
        features = self.proj(features)
        return features

    def train(self, mode: bool = True):
        super().train(mode)
        if self._backbone_frozen and self._freeze_bn_stats:
            self._set_bn_eval()
        return self

    def _set_bn_eval(self):
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if not any(p.requires_grad for p in m.parameters()):
                    m.eval()

    def set_backbone_trainable(self, trainable: bool):
        self._backbone_frozen = not trainable

        if not trainable:
            if self._freeze_mode == 'full':
                for param in self.backbone.parameters():
                    param.requires_grad = False
            elif self._freeze_mode == 'partial':
                # For timm models: freeze ~first half of named children
                children = list(self.backbone.named_children())
                n_freeze = len(children) // 2
                for i, (name, module) in enumerate(children):
                    if i < n_freeze:
                        for param in module.parameters():
                            param.requires_grad = False
                    else:
                        for param in module.parameters():
                            param.requires_grad = True
            # else 'none': all trainable
        else:
            for param in self.backbone.parameters():
                param.requires_grad = True

        # Always keep proj trainable
        for param in self.proj.parameters():
            param.requires_grad = True
        if not trainable and self._freeze_bn_stats:
            self._set_bn_eval()

        n_frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if not trainable:
            print(f"  TimmEncoder freeze mode='{self._freeze_mode}': "
                  f"frozen={n_frozen/1e6:.1f}M, trainable={n_trainable/1e6:.1f}M")

    def get_parameter_groups(self, base_lr: float, backbone_lr_mult: float = 0.1):
        img_lr_mult = getattr(self.cfg, 'IMAGE_LR_MULT', 1.0)
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = list(self.proj.parameters())
        groups = []
        if backbone_params:
            effective_mult = backbone_lr_mult if self._freeze_mode != 'none' else 1.0
            groups.append({'params': backbone_params, 'lr': base_lr * effective_mult * img_lr_mult, 'name': 'backbone'})
        groups.append({'params': head_params, 'lr': base_lr * img_lr_mult, 'name': 'head'})
        return groups


# ==================== Image Encoder Wrapper ====================

class ImageEncoder(nn.Module):
    """Unified image encoder."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        encoder_type = cfg.IMAGE_ENCODER.lower()

        if encoder_type == 'simple_cnn':
            self.encoder = SimpleCNNEncoder(cfg)
            self._is_resnet = False
            self._is_timm = False
        elif encoder_type == 'lightweight_cnn':
            self.encoder = LightweightCNNEncoder(cfg)
            self._is_resnet = False
            self._is_timm = False
        elif encoder_type in ['resnet18', 'resnet34', 'resnet50']:
            self.encoder = ResNetEncoder(cfg)
            self._is_resnet = True
            self._is_timm = False
        elif encoder_type.startswith('timm:') or (_HAS_TIMM and encoder_type in _TIMM_REGISTRY):
            self.encoder = TimmEncoder(cfg)
            self._is_resnet = False
            self._is_timm = True
        else:
            # Default: try timm first, fall back to SimpleCNN
            if _HAS_TIMM:
                try:
                    self.encoder = TimmEncoder(cfg)
                    self._is_resnet = False
                    self._is_timm = True
                except Exception as e:
                    print(f"[WARN] timm encoder '{encoder_type}' failed: {e}, using SimpleCNN")
                    self.encoder = SimpleCNNEncoder(cfg)
                    self._is_resnet = False
                    self._is_timm = False
            else:
                print(f"[WARN] Unknown encoder '{encoder_type}' and timm not installed, using SimpleCNN")
                self.encoder = SimpleCNNEncoder(cfg)
                self._is_resnet = False
                self._is_timm = False

        self.out_dim = cfg.IMAGE_OUT_DIM

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expected_ch = self.cfg.IMAGE_INPUT_CHANNELS
        actual_ch = x.shape[1] if x.dim() == 4 else expected_ch

        # Channel adaptation for external validation (e.g. 1-ch gene expression only)
        if actual_ch < expected_ch:
            pad = torch.zeros(x.shape[0], expected_ch - actual_ch, *x.shape[2:],
                              device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)

        features = self.encoder(x)
        mask = mask.view(-1, 1)
        features = features * mask
        return features

    def train(self, mode: bool = True):
        super().train(mode)
        if self._is_resnet or self._is_timm:
            self.encoder.train(mode)
        return self

    def set_backbone_trainable(self, trainable: bool):
        if hasattr(self.encoder, 'set_backbone_trainable'):
            self.encoder.set_backbone_trainable(trainable)

    def unfreeze_stage(self, stage: int, keep_bn_frozen: bool = True):
        if hasattr(self.encoder, 'unfreeze_stage'):
            self.encoder.unfreeze_stage(stage, keep_bn_frozen=keep_bn_frozen)

    def get_parameter_groups(self, base_lr: float, backbone_lr_mult: float = 0.1):
        if hasattr(self.encoder, 'get_parameter_groups'):
            return self.encoder.get_parameter_groups(base_lr, backbone_lr_mult)
        else:
            return [{'params': self.parameters(), 'lr': base_lr}]


# ==================== Lab Encoder ====================

class LabEncoder(nn.Module):
    """Transformer-based lab time-series encoder with missing data features."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        md = cfg.MISSING_DATA

        num_labs = cfg.NUM_LAB_TYPES
        embed_dim = cfg.LAB_EMBED_DIM
        hidden_dim = cfg.LAB_TRANSFORMER_HIDDEN_DIM
        dropout = cfg.LAB_TRANSFORMER_DROPOUT
        num_time_bins = cfg.NUM_TIME_BINS

        input_dim = num_labs * 2

        if md.USE_LAB_TSLO:
            input_dim += num_labs

        extra_dim = 0
        if md.USE_LAB_DENSITY:
            extra_dim += 1
        if md.USE_LAB_ANY_FLAG:
            extra_dim += 1

        self.use_tslo = md.USE_LAB_TSLO
        self.use_density = md.USE_LAB_DENSITY
        self.use_any_flag = md.USE_LAB_ANY_FLAG

        total_input_dim = input_dim + extra_dim

        self.lab_embed = nn.Linear(total_input_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_time_bins, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=getattr(cfg, 'LAB_NUM_HEADS', 4),
            dim_feedforward=getattr(cfg, 'LAB_FF_DIM', hidden_dim),
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=getattr(cfg, 'LAB_NUM_LAYERS', 2)
        )

        self.output = nn.Linear(embed_dim, hidden_dim)

    def forward(self, values: torch.Tensor, mask: torch.Tensor,
                lab_attn_mask: torch.Tensor,
                lab_tslo: Optional[torch.Tensor] = None,
                lab_density: Optional[torch.Tensor] = None,
                lab_any: Optional[torch.Tensor] = None,
                window_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, L = values.shape
        device = values.device

        input_parts = [values, mask]

        if self.use_tslo and lab_tslo is not None:
            input_parts.append(lab_tslo)
        elif self.use_tslo:
            input_parts.append(torch.zeros_like(values))

        x_main = torch.cat(input_parts, dim=-1)

        extra_parts = []
        if self.use_density:
            if lab_density is not None:
                extra_parts.append(lab_density.unsqueeze(-1))
            else:
                extra_parts.append(torch.zeros(B, T, 1, device=device))

        if self.use_any_flag:
            if lab_any is not None:
                extra_parts.append(lab_any.unsqueeze(-1))
            else:
                extra_parts.append(torch.zeros(B, T, 1, device=device))

        if extra_parts:
            x_extra = torch.cat(extra_parts, dim=-1)
            x_in = torch.cat([x_main, x_extra], dim=-1)
        else:
            x_in = x_main

        x = self.lab_embed(x_in)
        x = x + self.pos_embed[:, :T, :]

        if lab_attn_mask.dtype != torch.bool:
            lab_attn_mask = lab_attn_mask.bool()

        # Optionally restrict attention to the defined observation window
        use_window = getattr(self.cfg, 'LAB_USE_WINDOW_IN_ATTENTION', True)
        if use_window and (window_mask is not None):
            wm = window_mask
            if wm.dtype != torch.bool:
                wm = wm.bool()
            token_mask = lab_attn_mask & wm
        else:
            token_mask = lab_attn_mask

        attn_padding_mask = ~token_mask

        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        x = self.transformer(x, src_key_padding_mask=attn_padding_mask)

        if window_mask is not None:
            pool_mask = window_mask.float().unsqueeze(-1)
        else:
            pool_mask = token_mask.float().unsqueeze(-1)

        x_masked = x * pool_mask
        sum_features = x_masked.sum(dim=1)
        sum_mask = pool_mask.sum(dim=1).clamp(min=1)
        x = sum_features / sum_mask

        return self.output(x)

    def get_density_summary(self, lab_density: torch.Tensor,
                            window_mask: torch.Tensor) -> torch.Tensor:
        """ Get average density for gated fusion."""
        if lab_density is None:
            return torch.zeros(window_mask.shape[0], device=window_mask.device)

        mask = window_mask.float()
        masked_density = lab_density * mask
        sum_density = masked_density.sum(dim=1)
        sum_mask = mask.sum(dim=1).clamp(min=1)
        return sum_density / sum_mask


# ==================== Drug Encoder ====================

class DrugEncoder(nn.Module):
    """Temporal drug usage encoder with missing data features."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        md = cfg.MISSING_DATA

        num_drugs = cfg.NUM_DRUG_TYPES
        embed_dim = cfg.DRUG_EMBED_DIM
        num_time_bins = cfg.NUM_TIME_BINS
        dropout = cfg.DRUG_ENCODER_DROPOUT

        input_dim = num_drugs

        if md.USE_DRUG_TSLO:
            input_dim += 1

        extra_dim = 0
        if md.USE_DRUG_DENSITY:
            extra_dim += 1
        if md.USE_DRUG_ANY_FLAG:
            extra_dim += 1

        self.use_tslo = md.USE_DRUG_TSLO
        self.use_density = md.USE_DRUG_DENSITY
        self.use_any_flag = md.USE_DRUG_ANY_FLAG

        total_input_dim = input_dim + extra_dim

        self.drug_embed = nn.Linear(total_input_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_time_bins, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=cfg.DRUG_NUM_HEADS,
            dim_feedforward=cfg.DRUG_FF_DIM,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.DRUG_NUM_LAYERS)

        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, drug_usage: torch.Tensor, drug_attn_mask: torch.Tensor,
                drug_tslo: Optional[torch.Tensor] = None,
                drug_density: Optional[torch.Tensor] = None,
                drug_any: Optional[torch.Tensor] = None,
                window_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = drug_usage.shape
        device = drug_usage.device

        input_parts = [drug_usage]

        if self.use_tslo:
            if drug_tslo is not None:
                input_parts.append(drug_tslo.unsqueeze(-1))
            else:
                input_parts.append(torch.zeros(B, T, 1, device=device))

        x_main = torch.cat(input_parts, dim=-1)

        extra_parts = []
        if self.use_density:
            if drug_density is not None:
                extra_parts.append(drug_density.unsqueeze(-1))
            else:
                extra_parts.append(torch.zeros(B, T, 1, device=device))

        if self.use_any_flag:
            if drug_any is not None:
                extra_parts.append(drug_any.unsqueeze(-1))
            else:
                extra_parts.append(torch.zeros(B, T, 1, device=device))

        if extra_parts:
            x_extra = torch.cat(extra_parts, dim=-1)
            x_in = torch.cat([x_main, x_extra], dim=-1)
        else:
            x_in = x_main

        x = self.drug_embed(x_in)
        x = x + self.pos_embed[:, :T, :]

        if drug_attn_mask.dtype != torch.bool:
            drug_attn_mask = drug_attn_mask.bool()

        use_window = getattr(self.cfg, 'DRUG_USE_WINDOW_IN_ATTENTION', True)
        if use_window and (window_mask is not None):
            wm = window_mask
            if wm.dtype != torch.bool:
                wm = wm.bool()
            token_mask = drug_attn_mask & wm
        else:
            token_mask = drug_attn_mask

        attn_padding_mask = ~token_mask

        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        x = self.transformer(x, src_key_padding_mask=attn_padding_mask)

        if window_mask is not None:
            pool_mask = window_mask.float().unsqueeze(-1)
        else:
            pool_mask = token_mask.float().unsqueeze(-1)

        x_masked = x * pool_mask
        sum_features = x_masked.sum(dim=1)
        sum_mask = pool_mask.sum(dim=1).clamp(min=1)
        x = sum_features / sum_mask

        return self.output(x)

    def get_density_summary(self, drug_density: torch.Tensor,
                            window_mask: torch.Tensor) -> torch.Tensor:
        """ Get average density for gated fusion."""
        if drug_density is None:
            return torch.zeros(window_mask.shape[0], device=window_mask.device)

        mask = window_mask.float()
        masked_density = drug_density * mask
        sum_density = masked_density.sum(dim=1)
        sum_mask = mask.sum(dim=1).clamp(min=1)
        return sum_density / sum_mask


# ==================== Demographics Encoder ====================

class DemographicsEncoder(nn.Module):
    """Simple MLP encoder for demographics."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        input_dim = cfg.DEMOGRAPHIC_INPUT_DIM
        hidden_dim = cfg.DEMOGRAPHIC_HIDDEN_DIM
        dropout = cfg.DEMOGRAPHIC_DROPOUT

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ==================== T-Embedding ====================

class TEmbedding(nn.Module):
    """Embedding for prediction time point t."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        max_t = cfg.MAX_T_MONTHS + 1
        embed_dim = cfg.T_EMBED_DIM

        self.embedding = nn.Embedding(max_t, embed_dim)

    def forward(self, t_month: torch.Tensor) -> torch.Tensor:
        return self.embedding(t_month)


# ==================== Cross-Modal Attention Fusion (Original + Enhancements) ====================

class ConcatFusion(nn.Module):
    """Simple concatenation fusion with projection.

    Concatenates all modality features, then projects to FUSION_HIDDEN_DIM.
    Lowest parameter overhead, most stable on small datasets.

    Interface matches GatedFusion/CrossModalFusion: returns (fused, info_dict).
    """

    def __init__(self, cfg, input_dims: Dict[str, int]):
        super().__init__()
        self.cfg = cfg
        self.modality_names = list(input_dims.keys())
        total_dim = sum(input_dims.values())
        hidden_dim = cfg.FUSION_HIDDEN_DIM
        dropout = cfg.FUSION_DROPOUT

        # Feature normalization per modality (prevents one modality dominating)
        self._use_feature_norm = getattr(cfg, 'FUSION_FEATURE_NORM', True)
        if self._use_feature_norm:
            self.feature_norms = nn.ModuleDict()
            for name, dim in input_dims.items():
                self.feature_norms[name] = nn.LayerNorm(dim)

        # Project concatenated features to hidden_dim
        self.proj = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, features: Dict[str, torch.Tensor],
                modality_masks: Optional[Dict[str, torch.Tensor]] = None,
                return_diagnostics: bool = False,
                **kwargs) -> Tuple[torch.Tensor, Dict]:
        if len(features) == 0:
            batch_size = 1
            device = 'cpu'
            return torch.zeros(batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device), {}

        batch_size = next(iter(features.values())).shape[0]
        device = next(iter(features.values())).device

        parts = []
        for name in self.modality_names:
            if name in features:
                feat = features[name]
                if self._use_feature_norm and name in self.feature_norms:
                    feat = self.feature_norms[name](feat)
                # Zero out unavailable modalities
                if modality_masks is not None and name in modality_masks:
                    mask = modality_masks[name].unsqueeze(-1)  # [B, 1]
                    feat = feat * mask
                parts.append(feat)
            else:
                # Fill with zeros for missing modality
                dim = self.feature_norms[name].normalized_shape[0] if self._use_feature_norm else 0
                if dim == 0:
                    # fallback: infer from proj input dim
                    continue
                parts.append(torch.zeros(batch_size, dim, device=device))

        if len(parts) == 0:
            return torch.zeros(batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device), {}

        concat = torch.cat(parts, dim=-1)
        fused = self.proj(concat)

        return fused, {}


class CrossModalFusion(nn.Module):
    """
 Cross-modal attention fusion with modality-aware masking.

 Enhancements:
 - Optional feature normalization before fusion (prevents one modality dominating)
 - Returns diagnostic information (attention weights)
 - Supports entropy regularization for attention distribution
 """

    def __init__(self, cfg: Config, input_dims: Dict[str, int]):
        super().__init__()
        self.cfg = cfg
        self.modality_names = list(input_dims.keys())

        hidden_dim = cfg.FUSION_HIDDEN_DIM
        num_heads = cfg.FUSION_NUM_HEADS
        dropout = cfg.FUSION_DROPOUT

        self.projections = nn.ModuleDict()
        for name, dim in input_dims.items():
            self.projections[name] = nn.Linear(dim, hidden_dim)

        num_modalities = len(input_dims)
        self.modality_type_embed = nn.Embedding(num_modalities, hidden_dim)
        self.modality_name_to_idx = {name: i for i, name in enumerate(input_dims.keys())}

        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Feature normalization before fusion (to prevent image dominance)
        self._use_feature_norm = getattr(cfg, 'FUSION_FEATURE_NORM', True)
        if self._use_feature_norm:
            self.feature_norms = nn.ModuleDict()
            for name in input_dims.keys():
                self.feature_norms[name] = nn.LayerNorm(hidden_dim)

    def forward(self, features: Dict[str, torch.Tensor],
                modality_masks: Optional[Dict[str, torch.Tensor]] = None,
                return_diagnostics: bool = False,
                **kwargs) -> torch.Tensor:
        if len(features) == 0:
            batch_size = 1
            device = 'cpu'
            result = torch.zeros(batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device)
            if return_diagnostics:
                return result, {}
            return result

        batch_size = next(iter(features.values())).shape[0]
        device = next(iter(features.values())).device

        projected = []
        availability_mask = []
        modality_names_used = []

        for name in self.modality_names:
            if name not in features:
                continue

            feat = features[name]
            proj_feat = self.projections[name](feat)

            # Apply feature normalization to prevent modality dominance
            if self._use_feature_norm and name in self.feature_norms:
                proj_feat = self.feature_norms[name](proj_feat)

            mod_idx = self.modality_name_to_idx[name]
            mod_type_embed = self.modality_type_embed(
                torch.tensor([mod_idx], device=device)
            )
            proj_feat = proj_feat + mod_type_embed

            projected.append(proj_feat)
            modality_names_used.append(name)

            if modality_masks is not None and name in modality_masks:
                availability_mask.append(modality_masks[name])
            else:
                availability_mask.append(torch.ones(batch_size, device=device))

        if len(projected) == 0:
            result = torch.zeros(batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device)
            if return_diagnostics:
                return result, {}
            return result

        x = torch.stack(projected, dim=1)
        avail_mask = torch.stack(availability_mask, dim=1)

        attn_padding_mask = (avail_mask == 0)

        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        attn_out, attn_weights = self.attention(
            x, x, x, key_padding_mask=attn_padding_mask,
            need_weights=return_diagnostics
        )
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        pool_mask = avail_mask.unsqueeze(-1)
        x_masked = x * pool_mask
        sum_features = x_masked.sum(dim=1)
        sum_mask = pool_mask.sum(dim=1).clamp(min=1)
        x = sum_features / sum_mask

        if return_diagnostics:
            diagnostics = {
                'attention': attn_weights,  # [B, num_heads, T, T]
                'modality_names': modality_names_used,
                'availability_mask': avail_mask  # [B, num_modalities]
            }
            return x, diagnostics

        return x, {}


# ==================== Gated Fusion ====================

class GatedFusion(nn.Module):
    """
 .1/ Gated fusion using missingness summaries to weight modalities.

 Gate inputs:
 - t_embed: prediction time embedding
 - density_summary: average observation density per modality
 - tslo_summary: average TSLO per modality (optional)

 Enhancements:
 - Feature normalization before fusion (prevents modality dominance)
 - Entropy regularization option (encourages using multiple modalities)
 - Returns diagnostic information (gate weights per sample)
 - Minimum weight floor to prevent any modality from being completely ignored
 """

    def __init__(self, cfg: Config, input_dims: Dict[str, int]):
        super().__init__()
        self.cfg = cfg
        self.gf_cfg = cfg.GATED_FUSION
        self.modality_names = list(input_dims.keys())
        self.num_modalities = len(input_dims)

        hidden_dim = cfg.FUSION_HIDDEN_DIM
        gate_hidden = self.gf_cfg.GATE_HIDDEN_DIM
        dropout = self.gf_cfg.GATE_DROPOUT

        # Project all modalities to same dimension
        self.projections = nn.ModuleDict()
        for name, dim in input_dims.items():
            self.projections[name] = nn.Linear(dim, hidden_dim)

        # Feature normalization (to prevent image from dominating)
        self._use_feature_norm = getattr(cfg, 'FUSION_FEATURE_NORM', True)
        if self._use_feature_norm:
            self.feature_norms = nn.ModuleDict()
            for name in input_dims.keys():
                self.feature_norms[name] = nn.LayerNorm(hidden_dim)

        # Gate MLP input dimension
        gate_input_dim = 0

        # T embedding contribution
        if self.gf_cfg.USE_T_EMBED_IN_GATE and 't_embed' in input_dims:
            gate_input_dim += cfg.T_EMBED_DIM

        # Density summary: one per main modality (image, labs, drugs)
        if self.gf_cfg.USE_DENSITY_SUMMARY_IN_GATE:
            gate_input_dim += 4

        if self.gf_cfg.USE_TSLO_SUMMARY_IN_GATE:
            gate_input_dim += 4

        # Fallback if no gate inputs
        if gate_input_dim == 0:
            gate_input_dim = cfg.T_EMBED_DIM if cfg.USE_T_EMBEDDING else 8

        # Gate MLP
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_input_dim, gate_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, self.num_modalities)
        )

        # Output layer norm
        self.output_norm = nn.LayerNorm(hidden_dim)

        # Minimum weight floor (prevents any modality from being completely ignored)
        self._min_weight = getattr(self.gf_cfg, 'MIN_WEIGHT', 0.05)

        # Entropy regularization strength (encourages balanced weights)
        self._entropy_reg = getattr(self.gf_cfg, 'ENTROPY_REG', 0.0)

    def forward(self, features: Dict[str, torch.Tensor],
                modality_masks: Optional[Dict[str, torch.Tensor]] = None,
                gate_inputs: Optional[Dict[str, torch.Tensor]] = None,
                return_diagnostics: bool = False,
                **kwargs) -> torch.Tensor:
        """
 Args:
 features: Dict of modality features, each [B, dim]
 modality_masks: Optional dict of masks [B], 1 if modality available
 gate_inputs: Dict with keys:
 - t_embed: [B, t_dim]
 - lab_density_summary: [B]
 - drug_density_summary: [B]
 - lab_tslo_summary: [B]
 - drug_tslo_summary: [B]
 return_diagnostics: If True, return (fused, diagnostics_dict)
 """
        if len(features) == 0:
            batch_size = 1
            device = 'cpu'
            result = torch.zeros(batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device)
            if return_diagnostics:
                return result, {}
            return result, {}

        batch_size = next(iter(features.values())).shape[0]
        device = next(iter(features.values())).device

        # Project and normalize all features
        projected = {}
        for name in self.modality_names:
            if name in features:
                proj = self.projections[name](features[name])
                # Apply feature normalization
                if self._use_feature_norm and name in self.feature_norms:
                    proj = self.feature_norms[name](proj)
                projected[name] = proj
            else:
                projected[name] = torch.zeros(
                    batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device
                )

        # Build gate input
        gate_parts = []

        if self.gf_cfg.USE_T_EMBED_IN_GATE and gate_inputs and 't_embed' in gate_inputs:
            gate_parts.append(gate_inputs['t_embed'])

        if self.gf_cfg.USE_DENSITY_SUMMARY_IN_GATE and gate_inputs:
            if modality_masks and 'image' in modality_masks:
                img_density = modality_masks['image'].unsqueeze(-1)
            else:
                img_density = torch.ones(batch_size, 1, device=device)

            lab_density = gate_inputs.get('lab_density_summary',
                                          torch.zeros(batch_size, device=device))
            if lab_density.dim() == 1:
                lab_density = lab_density.unsqueeze(-1)

            drug_density = gate_inputs.get('drug_density_summary',
                                           torch.zeros(batch_size, device=device))
            if drug_density.dim() == 1:
                drug_density = drug_density.unsqueeze(-1)

            if modality_masks and 'mutation' in modality_masks:
                mut_density = modality_masks['mutation'].unsqueeze(-1)
            else:
                mut_density = torch.zeros(batch_size, 1, device=device)

            gate_parts.extend([img_density, lab_density, drug_density, mut_density])

        if self.gf_cfg.USE_TSLO_SUMMARY_IN_GATE and gate_inputs:
            img_tslo = torch.zeros(batch_size, 1, device=device)

            lab_tslo = gate_inputs.get('lab_tslo_summary',
                                       torch.zeros(batch_size, device=device))
            if lab_tslo.dim() == 1:
                lab_tslo = lab_tslo.unsqueeze(-1)

            drug_tslo = gate_inputs.get('drug_tslo_summary',
                                        torch.zeros(batch_size, device=device))
            if drug_tslo.dim() == 1:
                drug_tslo = drug_tslo.unsqueeze(-1)

            mut_tslo = torch.zeros(batch_size, 1, device=device)

            gate_parts.extend([img_tslo, lab_tslo, drug_tslo, mut_tslo])

        # Fallback if no gate inputs
        if len(gate_parts) == 0:
            if 't_embed' in features:
                gate_parts.append(features['t_embed'])
            else:
                gate_parts.append(torch.zeros(batch_size, 8, device=device))

        gate_input = torch.cat(gate_parts, dim=-1)

        # Compute gate weights
        gate_logits = self.gate_mlp(gate_input)  # [B, num_modalities]

        # Apply modality masks to gate (mask unavailable modalities)
        mask_tensor = None
        if modality_masks:
            mask_list = []
            for name in self.modality_names:
                if name in modality_masks:
                    mask_list.append(modality_masks[name])
                else:
                    mask_list.append(torch.ones(batch_size, device=device))
            mask_tensor = torch.stack(mask_list, dim=1)  # [B, num_modalities]

            # Set unavailable modalities to large negative value before softmax
            gate_logits = gate_logits.masked_fill(mask_tensor == 0, -1e9)

        # Apply activation
        if self.gf_cfg.GATE_ACTIVATION == 'softmax':
            gate_weights = F.softmax(gate_logits / self.gf_cfg.GATE_TEMPERATURE, dim=-1)
        else:  # sigmoid
            gate_weights = torch.sigmoid(gate_logits)
            gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Apply minimum weight floor (prevents complete modality collapse)
        if self._min_weight > 0 and mask_tensor is not None:
            n_available = mask_tensor.sum(dim=-1, keepdim=True).clamp(min=1)
            min_per_modality = self._min_weight / n_available
            # Only apply floor to available modalities
            floored_weights = torch.maximum(gate_weights * mask_tensor, min_per_modality * mask_tensor)
            # Renormalize
            gate_weights = floored_weights / floored_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Weighted combination
        fused = torch.zeros(batch_size, self.cfg.FUSION_HIDDEN_DIM, device=device)
        for i, name in enumerate(self.modality_names):
            weight = gate_weights[:, i].unsqueeze(-1)  # [B, 1]
            fused = fused + weight * projected[name]

        result = self.output_norm(fused)

        if return_diagnostics:
            # Build per-modality weight dict for easier interpretation
            weight_dict = {
                name: gate_weights[:, i].mean().item()
                for i, name in enumerate(self.modality_names)
            }
            diagnostics = {
                'weights': gate_weights,  # [B, num_modalities]
                'weight_means': weight_dict,  # Dict of mean weights
                'modality_names': self.modality_names,
                'gate_logits': gate_logits,  # Raw logits before softmax
            }
            return result, diagnostics

        return result, {}


# ==================== Main Model ====================

class DynamicSurvivalModel(nn.Module):
    """
 Multi-modal survival model for dynamic-t analysis.

 Features:
 - Lab/Drug encoders with TSLO, density, any_flag features
 - Fusion type controlled by cfg.FUSION_TYPE ('concat', 'gated', 'crossmodal')
 - Modality-aware fusion with masked pooling
 """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Encoders
        self.image_encoder = ImageEncoder(cfg) if cfg.USE_IMAGE else None
        self.lab_encoder = LabEncoder(cfg) if cfg.USE_LABS else None
        self.drug_encoder = DrugEncoder(cfg) if cfg.USE_DRUGS else None
        self.demo_encoder = DemographicsEncoder(cfg) if cfg.USE_DEMOGRAPHICS else None
        self.mutation_encoder = None
        if getattr(cfg, 'USE_MUTATION', False):
            n_mut = getattr(cfg, 'N_MUT_GENES', 5000)
            self.mutation_encoder = MutationEncoder(cfg, n_mut_genes=n_mut)

        # T-embedding
        self.t_embedding = TEmbedding(cfg) if cfg.USE_T_EMBEDDING else None

        # Calculate input dimensions for fusion
        input_dims = {}
        if cfg.USE_IMAGE:
            input_dims['image'] = cfg.IMAGE_OUT_DIM
        if cfg.USE_LABS:
            input_dims['labs'] = cfg.LAB_TRANSFORMER_HIDDEN_DIM
        if cfg.USE_DRUGS:
            input_dims['drugs'] = cfg.DRUG_EMBED_DIM
        if cfg.USE_DEMOGRAPHICS:
            input_dims['demographics'] = cfg.DEMOGRAPHIC_HIDDEN_DIM
        if getattr(cfg, 'USE_MUTATION', False):
            input_dims['mutation'] = getattr(cfg, 'MUTATION_OUT_DIM', 64)
        if cfg.USE_T_EMBEDDING:
            input_dims['t_embed'] = cfg.T_EMBED_DIM

        # Select fusion type based on cfg.FUSION_TYPE
        fusion_type = getattr(cfg, 'FUSION_TYPE', 'concat').lower()
        if fusion_type == 'gated':
            self.fusion = GatedFusion(cfg, input_dims)
            self._use_gated_fusion = True
            print("  Using GatedFusion ")
        elif fusion_type == 'crossmodal':
            self.fusion = CrossModalFusion(cfg, input_dims)
            self._use_gated_fusion = False
            print("  Using CrossModalFusion (attention-based)")
        else:  # 'concat' (default)
            self.fusion = ConcatFusion(cfg, input_dims)
            self._use_gated_fusion = False
            print("  Using ConcatFusion (concat + projection)")

        # Output head (supports Cox or Discrete)
        hidden_dim = cfg.FUSION_HIDDEN_DIM
        self.output_head = _create_output_head(cfg, hidden_dim)
        self._head_type = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower()

        # Auxiliary 1-year binary classification head (multi-task)
        self.aux_1y_head = None
        if (self._head_type == 'discrete' and
            getattr(cfg.DISCRETE_HAZARD, 'AUX_1Y_HEAD', False)):
            self.aux_1y_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Dropout(getattr(cfg, 'FUSION_DROPOUT', 0.3)),
                nn.Linear(hidden_dim // 4, 1)
            )
            print("  + Auxiliary 1y binary head enabled")

        # Auxiliary image-specific survival head (direct CNN supervision)
        self.image_aux_head = None
        if (cfg.USE_IMAGE and
            getattr(cfg, 'AUX_IMAGE_LOSS_ENABLED', False)):
            aux_hidden = getattr(cfg, 'AUX_IMAGE_HIDDEN_DIM', 32)
            aux_dropout = getattr(cfg, 'AUX_IMAGE_DROPOUT', 0.3)
            self.image_aux_head = ImageAuxiliaryHead(
                input_dim=cfg.IMAGE_OUT_DIM,
                hidden_dim=aux_hidden,
                dropout=aux_dropout,
            )
            print(f"  + Auxiliary image survival head enabled "
                  f"(dim={cfg.IMAGE_OUT_DIM}→{aux_hidden}→1, "
                  f"weight={getattr(cfg, 'AUX_IMAGE_LOSS_WEIGHT', 0.3)})")

        # Auxiliary tabular survival head (for OGM-GE modality comparison)
        self.tabular_aux_head = None
        if getattr(cfg, 'AUX_TABULAR_LOSS_ENABLED', False):
            tab_input_dim = 0
            if cfg.USE_LABS:
                tab_input_dim += cfg.LAB_TRANSFORMER_HIDDEN_DIM
            if cfg.USE_DRUGS:
                tab_input_dim += cfg.DRUG_EMBED_DIM
            if getattr(cfg, 'USE_MUTATION', False):
                tab_input_dim += getattr(cfg, 'MUTATION_OUT_DIM', 64)
            if tab_input_dim > 0:
                tab_hidden = getattr(cfg, 'AUX_TABULAR_HIDDEN_DIM', 32)
                self.tabular_aux_head = TabularAuxiliaryHead(
                    input_dim=tab_input_dim, hidden_dim=tab_hidden,
                    dropout=getattr(cfg, 'AUX_IMAGE_DROPOUT', 0.3),
                )
                print(f"  + Auxiliary tabular survival head enabled "
                      f"(dim={tab_input_dim}→{tab_hidden}→1)")

        # Initialize backbone freeze state
        if cfg.FREEZE_IMAGE_BACKBONE and self.image_encoder is not None:
            self.image_encoder.set_backbone_trainable(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.image_encoder is not None:
            self.image_encoder.train(mode)
        return self

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass with features."""

        # ==================== FIX (): Mask Validation ====================
        # Validate critical masks to prevent silent bugs where masks don't work as expected
        batch_size = batch['lab_values'].shape[0] if 'lab_values' in batch else batch['image'].shape[0]
        num_time_bins = self.cfg.NUM_TIME_BINS

        # Validate time_mask shape and dtype
        if 'time_mask' in batch:
            time_mask = batch['time_mask']
            assert time_mask.shape[0] == batch_size, \
                f"time_mask batch dim mismatch: {time_mask.shape[0]} vs {batch_size}"
            assert time_mask.shape[1] == num_time_bins, \
                f"time_mask time dim mismatch: {time_mask.shape[1]} vs {num_time_bins}"

        # Validate lab_mask shape if present
        if 'lab_mask' in batch:
            lab_mask = batch['lab_mask']
            assert lab_mask.shape[0] == batch_size, \
                f"lab_mask batch dim mismatch: {lab_mask.shape[0]} vs {batch_size}"
            assert lab_mask.shape[1] == num_time_bins, \
                f"lab_mask time dim mismatch: {lab_mask.shape[1]} vs {num_time_bins}"

        # Validate window_mask shape if present
        if 'window_mask' in batch and batch['window_mask'] is not None:
            window_mask_check = batch['window_mask']
            assert window_mask_check.shape[0] == batch_size, \
                f"window_mask batch dim mismatch: {window_mask_check.shape[0]} vs {batch_size}"
            assert window_mask_check.shape[1] == num_time_bins, \
                f"window_mask time dim mismatch: {window_mask_check.shape[1]} vs {num_time_bins}"
        # ==================== End Mask Validation ====================

        features = {}
        modality_masks = {}
        gate_inputs = {}  # For gated fusion

        # Get window_mask for density/TSLO summaries
        window_mask = batch.get('window_mask', None)

        # Image
        image_embedding = None  # track for auxiliary loss
        if self.image_encoder is not None:
            img_feat = self.image_encoder(
                batch['image'],
                batch['image_mask']
            )
            features['image'] = img_feat
            modality_masks['image'] = batch['image_mask']
            image_embedding = img_feat  # [B, IMAGE_OUT_DIM], already masked

        # Labs
        if self.lab_encoder is not None:
            # Prefer a true observation mask (not just window/time_mask)
            if 'lab_attn_mask' in batch and batch['lab_attn_mask'] is not None:
                lab_attn_mask = batch['lab_attn_mask']
            elif 'lab_any' in batch and batch['lab_any'] is not None:
                lab_attn_mask = (batch['lab_any'] > 0)
            elif 'lab_mask' in batch and batch['lab_mask'] is not None:
                # lab_mask: [B,T,L] -> any observed lab per time bin
                lab_attn_mask = (batch['lab_mask'].sum(dim=-1) > 0)
            else:
                lab_attn_mask = batch['time_mask'].bool()

            lab_tslo = batch.get('lab_tslo', None)
            lab_density = batch.get('lab_density', None)
            lab_any = batch.get('lab_any', None)

            lab_feat = self.lab_encoder(
                batch['lab_values'],
                batch['lab_mask'],
                lab_attn_mask,
                lab_tslo=lab_tslo,
                lab_density=lab_density,
                lab_any=lab_any,
                window_mask=window_mask
            )
            features['labs'] = lab_feat

            # Availability should reflect tokens inside the prediction window
            if window_mask is not None:
                wm = window_mask.bool() if window_mask.dtype != torch.bool else window_mask
                lab_token_mask = lab_attn_mask.bool() & wm
            else:
                lab_token_mask = lab_attn_mask.bool()
            lab_available = lab_token_mask.any(dim=1).float()
            modality_masks['labs'] = lab_available

            # Compute density/TSLO summaries for gated fusion
            if self._use_gated_fusion and window_mask is not None:
                if lab_density is not None:
                    gate_inputs['lab_density_summary'] = self.lab_encoder.get_density_summary(
                        lab_density, window_mask
                    )
                if lab_tslo is not None:
                    # Average TSLO across time and features
                    mask = window_mask.float().unsqueeze(-1)  # [B, T, 1]
                    masked_tslo = lab_tslo * mask
                    sum_tslo = masked_tslo.sum(dim=(1, 2))  # [B]
                    sum_mask = mask.sum(dim=1).squeeze(-1) * lab_tslo.shape[-1]  # [B]
                    gate_inputs['lab_tslo_summary'] = sum_tslo / sum_mask.clamp(min=1)

        # Drugs
        if self.drug_encoder is not None:
            if 'drug_attn_mask' in batch and batch['drug_attn_mask'] is not None:
                drug_attn_mask = batch['drug_attn_mask']
            elif 'drug_any' in batch and batch['drug_any'] is not None:
                drug_attn_mask = (batch['drug_any'] > 0)
            elif 'drug_usage' in batch and batch['drug_usage'] is not None:
                drug_attn_mask = (batch['drug_usage'].sum(dim=-1) > 0)
            else:
                drug_attn_mask = batch['time_mask'].bool()

            drug_tslo = batch.get('drug_tslo', None)
            drug_density = batch.get('drug_density', None)
            drug_any = batch.get('drug_any', None)

            drug_feat = self.drug_encoder(
                batch['drug_usage'],
                drug_attn_mask,
                drug_tslo=drug_tslo,
                drug_density=drug_density,
                drug_any=drug_any,
                window_mask=window_mask
            )
            features['drugs'] = drug_feat

            if window_mask is not None:
                wm = window_mask.bool() if window_mask.dtype != torch.bool else window_mask
                drug_token_mask = drug_attn_mask.bool() & wm
            else:
                drug_token_mask = drug_attn_mask.bool()
            drug_available = drug_token_mask.any(dim=1).float()
            modality_masks['drugs'] = drug_available

            # Compute density/TSLO summaries for gated fusion
            if self._use_gated_fusion and window_mask is not None:
                if drug_density is not None:
                    gate_inputs['drug_density_summary'] = self.drug_encoder.get_density_summary(
                        drug_density, window_mask
                    )
                if drug_tslo is not None:
                    mask = window_mask.float()
                    masked_tslo = drug_tslo * mask
                    sum_tslo = masked_tslo.sum(dim=1)
                    sum_mask = mask.sum(dim=1).clamp(min=1)
                    gate_inputs['drug_tslo_summary'] = sum_tslo / sum_mask

        # Demographics
        if self.demo_encoder is not None:
            demo_feat = self.demo_encoder(batch['demographics'])
            features['demographics'] = demo_feat
            modality_masks['demographics'] = torch.ones(
                batch['demographics'].shape[0], device=batch['demographics'].device
            )

        # Mutation
        if self.mutation_encoder is not None and 'mutation' in batch and batch['mutation'].numel() > 0:
            mut_mask = batch.get('mutation_mask', torch.ones(batch['mutation'].shape[0], device=batch['mutation'].device))
            mut_feat = self.mutation_encoder(batch['mutation'], mut_mask)
            features['mutation'] = mut_feat
            modality_masks['mutation'] = mut_mask

        # T-embedding
        if self.t_embedding is not None and 't_month' in batch:
            t_feat = self.t_embedding(batch['t_month'])
            features['t_embed'] = t_feat
            modality_masks['t_embed'] = torch.ones(
                batch['t_month'].shape[0], device=batch['t_month'].device
            )

            # Add t_embed to gate inputs
            if self._use_gated_fusion:
                gate_inputs['t_embed'] = t_feat

        # Compute modality embedding norms for diagnostics
        modality_norms = {}
        for name, feat in features.items():
            if feat is not None:
                modality_norms[name] = feat.norm(dim=-1).mean().item()

        # Fusion
        if self._use_gated_fusion:
            fused, fusion_info = self.fusion(
                features, modality_masks, gate_inputs=gate_inputs,
                return_diagnostics=True
            )
        else:
            fused, fusion_info = self.fusion(
                features, modality_masks,
                return_diagnostics=True
            )

        # Survival head output
        head_out = self.output_head(fused)

        # Build unified output contract
        if self._head_type == 'discrete':
            # head_out shape: (B, K) hazard logits per bin
            hazard_logits = head_out
            K = self.cfg.DISCRETE_HAZARD.get_num_bins()
            assert hazard_logits.dim() == 2, (
                f"Discrete head hazard_logits must be [B, K], got shape {hazard_logits.shape}"
            )
            assert hazard_logits.shape[1] == K, (
                f"Discrete head K mismatch: model outputs {hazard_logits.shape[1]} "
                f"but config expects K={K}"
            )
            hazard_probs = torch.sigmoid(hazard_logits)
            surv_curve = torch.cumprod(1.0 - hazard_probs, dim=-1)

            # rank_score: overall risk for C-index / stratification ranking
            rank_score = (1.0 - surv_curve[:, -1]).unsqueeze(-1)
            bin_size = float(self.cfg.DISCRETE_HAZARD.BIN_SIZE_DAYS)
            risk_1y = compute_risk_at_horizon(365.0, hazard_probs, surv_curve, K, bin_size)
            risk_2y = compute_risk_at_horizon(730.0, hazard_probs, surv_curve, K, bin_size)

            output = {
                'head_type': 'discrete',
                'risk_score': rank_score,
                'rank_score': rank_score,        # explicit ranking score
                'risk_1y': risk_1y,              # horizon-specific
                'risk_2y': risk_2y,              # horizon-specific
                'surv_curve': surv_curve,
                'hazard_logits': hazard_logits,

                'cox_hazard': rank_score,
                'log_hazard': rank_score,
                'surv_prob': surv_curve,  # alias
                'fused_features': fused,
                'modality_norms': modality_norms,
            }

            # Auxiliary 1y head
            if self.aux_1y_head is not None:
                output['aux_1y_logit'] = self.aux_1y_head(fused)  # [B, 1]
        else:
            # Cox: head_out shape (B, 1) = log-hazard
            hazard = head_out
            output = {
                'head_type': 'cox',
                'risk_score': hazard,
                'cox_hazard': hazard,
                'log_hazard': hazard,
                'fused_features': fused,
                'modality_norms': modality_norms,
            }
        # This prevents downstream code from KeyError on missing 'fusion_weights'
        output['fusion_weights'] = fusion_info.get('weights', None) if fusion_info else None
        output['fusion_attention'] = fusion_info.get('attention', None) if fusion_info else None

        # Auxiliary image-specific head (direct CNN supervision)
        output['image_embedding'] = image_embedding  # [B, IMAGE_OUT_DIM] or None
        if self.image_aux_head is not None and image_embedding is not None:
            output['aux_image_risk'] = self.image_aux_head(image_embedding)  # [B, 1]

        # Auxiliary tabular head
        if self.tabular_aux_head is not None:
            tab_parts = []
            if 'labs' in features:
                tab_parts.append(features['labs'])
            if 'drugs' in features:
                tab_parts.append(features['drugs'])
            if 'mutation' in features:
                tab_parts.append(features['mutation'])
            if tab_parts:
                tab_cat = torch.cat(tab_parts, dim=-1)
                output['aux_tabular_risk'] = self.tabular_aux_head(tab_cat)
                output['tabular_embedding'] = tab_cat.detach()

        return output

    def set_image_backbone_trainable(self, trainable: bool):
        if self.image_encoder is not None:
            self.image_encoder.set_backbone_trainable(trainable)

    def unfreeze_image_stage(self, stage: int, keep_bn_frozen: bool = True):
        """Progressive unfreeze of image encoder by stage."""
        if self.image_encoder is not None and hasattr(self.image_encoder, 'unfreeze_stage'):
            self.image_encoder.unfreeze_stage(stage, keep_bn_frozen=keep_bn_frozen)

    def get_parameter_groups(self, base_lr: float) -> List[Dict]:
        param_groups = []

        if self.image_encoder is not None:
            backbone_mult = getattr(self.cfg, 'IMAGE_BACKBONE_LR_MULT', 0.1)
            param_groups.extend(
                self.image_encoder.get_parameter_groups(base_lr, backbone_mult)
            )

        other_params = []
        for name, module in [
            ('lab_encoder', self.lab_encoder),
            ('drug_encoder', self.drug_encoder),
            ('demo_encoder', self.demo_encoder),
            ('mutation_encoder', self.mutation_encoder),
            ('t_embedding', self.t_embedding),
            ('fusion', self.fusion),
            ('output_head', self.output_head),
            ('image_aux_head', self.image_aux_head),
            ('tabular_aux_head', self.tabular_aux_head),
        ]:
            if module is not None:
                other_params.extend(list(module.parameters()))

        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'name': 'other'
            })

        return param_groups

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

# =============================================================================
# Enhanced Model Components
# =============================================================================


# ==================== Continuous Time Embedding ====================

class ContinuousTimeEmbedding(nn.Module):
    """
 Continuous time embedding using sinusoidal encoding + learnable projection.

 This replaces discrete position embedding to better handle irregular sampling.
 Encodes both absolute time (bin index) and relative time (TSLO).
 """

    def __init__(self, embed_dim: int, max_time: int = 18):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_time = max_time

        # Sinusoidal encoding dimension
        sin_dim = embed_dim // 2

        # Learnable projection from sinusoidal to embedding
        self.time_proj = nn.Sequential(
            nn.Linear(sin_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # Pre-compute sinusoidal frequencies
        self.register_buffer(
            'frequencies',
            torch.exp(torch.arange(0, sin_dim, dtype=torch.float32) *
                     (-math.log(10000.0) / sin_dim))
        )

    def forward(self, time_values: torch.Tensor) -> torch.Tensor:
        """
 Args:
 time_values: [B, T] or [B, T, L] - time values (can be bin indices or TSLO)
 Returns:
 embeddings: same shape + embed_dim
 """
        original_shape = time_values.shape
        time_flat = time_values.reshape(-1, 1)  # [N, 1]

        # Sinusoidal encoding
        angles = time_flat * self.frequencies.unsqueeze(0)  # [N, sin_dim]
        sin_enc = torch.sin(angles)
        cos_enc = torch.cos(angles)
        time_enc = torch.cat([sin_enc, cos_enc], dim=-1)  # [N, sin_dim * 2]

        # Project to embedding dimension
        embeddings = self.time_proj(time_enc)  # [N, embed_dim]

        # Reshape back
        new_shape = original_shape + (self.embed_dim,)
        return embeddings.view(*new_shape)


# ==================== Temporal Attention with Decay ====================

class TemporalAttention(nn.Module):
    """
 Multi-head attention with temporal decay bias.

 Recent observations receive higher attention weights through a learnable
 temporal decay function. This is crucial for clinical time series where
 recent measurements are more relevant for prediction.
 """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_temporal_bias: bool = True,
        decay_init: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_temporal_bias = use_temporal_bias

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

        # Learnable temporal decay parameter (per head)
        if use_temporal_bias:
            self.decay_rate = nn.Parameter(torch.ones(num_heads) * decay_init)

    def forward(
        self,
        x: torch.Tensor,
        time_indices: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
 Args:
 x: [B, T, D] - input features
 time_indices: [B, T] - time bin indices (for temporal bias)
 key_padding_mask: [B, T] - True for positions to mask
 Returns:
 output: [B, T, D]
 attn_weights: [B, num_heads, T, T]
 """
        B, T, D = x.shape

        # Project Q, K, V
        Q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, H, T, T]

        # Add temporal decay bias
        if self.use_temporal_bias and time_indices is not None:
            # Compute time difference matrix
            t_i = time_indices.unsqueeze(-1).float()  # [B, T, 1]
            t_j = time_indices.unsqueeze(-2).float()  # [B, 1, T]
            time_diff = torch.abs(t_i - t_j)  # [B, T, T]

            # Apply decay: closer in time = higher attention
            # decay_bias = -decay_rate * time_diff
            decay_bias = -self.decay_rate.view(1, -1, 1, 1) * time_diff.unsqueeze(1)
            attn_scores = attn_scores + decay_bias

        # Apply padding mask
        if key_padding_mask is not None:
            # key_padding_mask: [B, T], True = masked
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))

        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        output = torch.matmul(attn_weights, V)  # [B, H, T, head_dim]
        output = output.transpose(1, 2).contiguous().view(B, T, D)
        output = self.out_proj(output)

        return output, attn_weights


# ==================== Dual-Stream Lab Encoder ====================

class DualStreamLabEncoder(nn.Module):
    """
 Dual-stream lab encoder that separates value learning from missingness.

 Architecture:
 - Value Stream: Learns from actual lab values and their trends
 - Missingness Stream: Learns from observation patterns (TSLO, density, any_flag)
 - Gated Fusion: Combines streams with learnable gate (can suppress missingness)

 This design prevents the model from relying primarily on missingness patterns,
 which is a common failure mode when values and missingness are mixed.
 """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        md = cfg.MISSING_DATA

        num_labs = cfg.NUM_LAB_TYPES
        embed_dim = cfg.LAB_EMBED_DIM
        hidden_dim = cfg.LAB_TRANSFORMER_HIDDEN_DIM
        dropout = cfg.LAB_TRANSFORMER_DROPOUT
        num_time_bins = cfg.NUM_TIME_BINS

        num_heads = getattr(cfg, 'LAB_NUM_HEADS', 4)
        num_layers = getattr(cfg, 'LAB_NUM_LAYERS', 2)
        ff_dim = getattr(cfg, 'LAB_FF_DIM', hidden_dim)

        # ==================== Value Stream ====================
        # Input: lab_values + lab_mask (for masking invalid values)
        value_input_dim = num_labs * 2  # values + mask

        self.value_embed = nn.Sequential(
            nn.Linear(value_input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Continuous time embedding for value stream
        self.value_time_embed = ContinuousTimeEmbedding(embed_dim, max_time=num_time_bins)

        # Temporal attention layers for value stream
        self.value_layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': TemporalAttention(embed_dim, num_heads, dropout, use_temporal_bias=True),
                'ffn': nn.Sequential(
                    nn.Linear(embed_dim, ff_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(ff_dim, embed_dim),
                    nn.Dropout(dropout)
                ),
                'norm1': nn.LayerNorm(embed_dim),
                'norm2': nn.LayerNorm(embed_dim)
            })
            for _ in range(num_layers)
        ])

        # ==================== Missingness Stream ====================
        # Input: TSLO + density + any_flag (observation patterns)
        miss_input_dim = 0
        self.use_tslo = md.USE_LAB_TSLO
        self.use_density = md.USE_LAB_DENSITY
        self.use_any_flag = md.USE_LAB_ANY_FLAG

        if self.use_tslo:
            miss_input_dim += num_labs  # per-lab TSLO
        if self.use_density:
            miss_input_dim += 1
        if self.use_any_flag:
            miss_input_dim += 1

        # Fallback if no missingness features
        if miss_input_dim == 0:
            miss_input_dim = 1  # Just use a placeholder
            self._no_miss_features = True
        else:
            self._no_miss_features = False

        self.miss_embed = nn.Sequential(
            nn.Linear(miss_input_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 1.5)  # Higher dropout for missingness
        )

        # Simpler architecture for missingness (prevent overfitting)
        self.miss_layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': nn.MultiheadAttention(embed_dim // 2, num_heads // 2, dropout=dropout, batch_first=True),
                'ffn': nn.Sequential(
                    nn.Linear(embed_dim // 2, ff_dim // 2),
                    nn.GELU(),
                    nn.Dropout(dropout * 1.5),
                    nn.Linear(ff_dim // 2, embed_dim // 2)
                ),
                'norm1': nn.LayerNorm(embed_dim // 2),
                'norm2': nn.LayerNorm(embed_dim // 2)
            })
            for _ in range(max(1, num_layers // 2))  # Fewer layers
        ])

        # ==================== Stream Fusion ====================
        # Gated fusion: learned projection + bounded missingness influence
        self.miss_proj = nn.Linear(embed_dim // 2, embed_dim)

        self.fusion_gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 2),  # 2 weights: value, missingness
        )

        self.miss_weight_min = 0.05
        self.miss_weight_max = 0.4

        # Output projection (takes gated-fused embed_dim)
        self.output = nn.Linear(embed_dim, hidden_dim)

        # Position embedding (fallback for when time indices not available)
        self.pos_embed = nn.Parameter(torch.randn(1, num_time_bins, embed_dim) * 0.02)
        self.pos_embed_miss = nn.Parameter(torch.randn(1, num_time_bins, embed_dim // 2) * 0.02)

    def forward(
        self,
        values: torch.Tensor,           # [B, T, L]
        mask: torch.Tensor,             # [B, T, L]
        lab_attn_mask: torch.Tensor,    # [B, T]
        lab_tslo: Optional[torch.Tensor] = None,    # [B, T, L]
        lab_density: Optional[torch.Tensor] = None, # [B, T]
        lab_any: Optional[torch.Tensor] = None,     # [B, T]
        window_mask: Optional[torch.Tensor] = None, # [B, T]
        time_indices: Optional[torch.Tensor] = None # [B, T] - bin indices
    ) -> torch.Tensor:
        """
 Forward pass with dual-stream processing.

 The value stream focuses on actual measurements.
 The missingness stream captures observation patterns.
 A gated fusion combines them with bounded missingness influence.
 """
        B, T, L = values.shape
        device = values.device

        # ==================== Attention Mask Setup ====================
        if lab_attn_mask.dtype != torch.bool:
            lab_attn_mask = lab_attn_mask.bool()

        use_window = getattr(self.cfg, 'LAB_USE_WINDOW_IN_ATTENTION', True)
        if use_window and window_mask is not None:
            wm = window_mask.bool() if window_mask.dtype != torch.bool else window_mask
            token_mask = lab_attn_mask & wm
        else:
            token_mask = lab_attn_mask

        attn_padding_mask = ~token_mask  # True = masked

        # Handle all-masked case
        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        # Generate time indices if not provided
        if time_indices is None:
            time_indices = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

        # ==================== Value Stream ====================
        value_input = torch.cat([values, mask], dim=-1)  # [B, T, L*2]
        x_val = self.value_embed(value_input)  # [B, T, embed_dim]

        # Add continuous time embedding
        time_embed = self.value_time_embed(time_indices.float())  # [B, T, embed_dim]
        x_val = x_val + time_embed + self.pos_embed[:, :T, :]

        # Process through temporal attention layers
        for layer in self.value_layers:
            # Temporal attention with decay
            attn_out, _ = layer['attn'](
                layer['norm1'](x_val),
                time_indices=time_indices,
                key_padding_mask=attn_padding_mask
            )
            x_val = x_val + attn_out

            # FFN
            x_val = x_val + layer['ffn'](layer['norm2'](x_val))

        # ==================== Missingness Stream ====================
        miss_parts = []
        if self.use_tslo and lab_tslo is not None:
            miss_parts.append(lab_tslo)
        if self.use_density and lab_density is not None:
            miss_parts.append(lab_density.unsqueeze(-1))
        if self.use_any_flag and lab_any is not None:
            miss_parts.append(lab_any.unsqueeze(-1))

        if miss_parts:
            miss_input = torch.cat(miss_parts, dim=-1)
        else:
            miss_input = torch.zeros(B, T, 1, device=device)

        x_miss = self.miss_embed(miss_input)  # [B, T, embed_dim//2]
        x_miss = x_miss + self.pos_embed_miss[:, :T, :]

        # Process through attention layers (simpler)
        for layer in self.miss_layers:
            attn_out, _ = layer['attn'](
                layer['norm1'](x_miss),
                layer['norm1'](x_miss),
                layer['norm1'](x_miss),
                key_padding_mask=attn_padding_mask,
                need_weights=False
            )
            x_miss = x_miss + attn_out
            x_miss = x_miss + layer['ffn'](layer['norm2'](x_miss))

        # ==================== Gated Fusion ====================
        x_miss_proj = self.miss_proj(x_miss)  # [B, T, embed_dim]

        # Gate input: both streams projected to same dim
        concat_for_gate = torch.cat([x_val, x_miss_proj], dim=-1)  # [B, T, embed_dim*2]
        gate_logits = self.fusion_gate(concat_for_gate)  # [B, T, 2]
        gate_weights = F.softmax(gate_logits, dim=-1)

        # Clamp missingness weight to prevent dominance
        miss_weight = gate_weights[:, :, 1:2]  # [B, T, 1]
        miss_weight = torch.clamp(miss_weight, self.miss_weight_min, self.miss_weight_max)
        val_weight = 1.0 - miss_weight

        fused = val_weight * x_val + miss_weight * x_miss_proj  # [B, T, embed_dim]

        # ==================== Pooling ====================
        if window_mask is not None:
            pool_mask = window_mask.float().unsqueeze(-1)
        else:
            pool_mask = token_mask.float().unsqueeze(-1)

        fused_masked = fused * pool_mask
        sum_features = fused_masked.sum(dim=1)
        sum_mask = pool_mask.sum(dim=1).clamp(min=1)
        pooled = sum_features / sum_mask

        return self.output(pooled)

    def get_density_summary(self, lab_density: torch.Tensor, window_mask: torch.Tensor) -> torch.Tensor:
        """Get average density for gated fusion."""
        if lab_density is None:
            return torch.zeros(window_mask.shape[0], device=window_mask.device)

        mask = window_mask.float()
        masked_density = lab_density * mask
        return masked_density.sum(dim=1) / mask.sum(dim=1).clamp(min=1)


# ==================== Enhanced Drug Encoder ====================

class EnhancedDrugEncoder(nn.Module):
    """
 Drug encoder with set-based attention and temporal modeling.

 Improvements:
 - Set attention within each time bin (treats drugs as a set)
 - Temporal attention across time bins
 - Continuous time embedding for irregular treatment patterns
 """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        md = cfg.MISSING_DATA

        num_drugs = cfg.NUM_DRUG_TYPES
        embed_dim = cfg.DRUG_EMBED_DIM
        num_time_bins = cfg.NUM_TIME_BINS
        dropout = cfg.DRUG_ENCODER_DROPOUT

        num_heads = cfg.DRUG_NUM_HEADS
        num_layers = cfg.DRUG_NUM_LAYERS
        ff_dim = cfg.DRUG_FF_DIM

        # Drug embedding (per drug type)
        self.drug_embed = nn.Embedding(num_drugs + 1, embed_dim // 2)  # +1 for padding

        # Usage embedding (binary: used or not)
        self.usage_embed = nn.Linear(num_drugs, embed_dim // 2)

        # Combine drug identity and usage
        self.combine = nn.Linear(embed_dim, embed_dim)

        # TSLO/density features
        self.use_tslo = md.USE_DRUG_TSLO
        self.use_density = md.USE_DRUG_DENSITY
        self.use_any_flag = md.USE_DRUG_ANY_FLAG

        extra_dim = 0
        if self.use_tslo:
            extra_dim += 1
        if self.use_density:
            extra_dim += 1
        if self.use_any_flag:
            extra_dim += 1

        if extra_dim > 0:
            self.extra_proj = nn.Linear(extra_dim, embed_dim // 4)
            total_dim = embed_dim + embed_dim // 4
        else:
            self.extra_proj = None
            total_dim = embed_dim

        self.input_proj = nn.Linear(total_dim, embed_dim)

        # Continuous time embedding
        self.time_embed = ContinuousTimeEmbedding(embed_dim, max_time=num_time_bins)

        # Position embedding (fallback)
        self.pos_embed = nn.Parameter(torch.randn(1, num_time_bins, embed_dim) * 0.02)

        # Temporal attention layers
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': TemporalAttention(embed_dim, num_heads, dropout, use_temporal_bias=True),
                'ffn': nn.Sequential(
                    nn.Linear(embed_dim, ff_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(ff_dim, embed_dim),
                    nn.Dropout(dropout)
                ),
                'norm1': nn.LayerNorm(embed_dim),
                'norm2': nn.LayerNorm(embed_dim)
            })
            for _ in range(num_layers)
        ])

        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        drug_usage: torch.Tensor,           # [B, T, D]
        drug_attn_mask: torch.Tensor,       # [B, T]
        drug_tslo: Optional[torch.Tensor] = None,    # [B, T]
        drug_density: Optional[torch.Tensor] = None, # [B, T]
        drug_any: Optional[torch.Tensor] = None,     # [B, T]
        window_mask: Optional[torch.Tensor] = None,  # [B, T]
        time_indices: Optional[torch.Tensor] = None  # [B, T]
    ) -> torch.Tensor:
        B, T, D = drug_usage.shape
        device = drug_usage.device

        # Attention mask setup
        if drug_attn_mask.dtype != torch.bool:
            drug_attn_mask = drug_attn_mask.bool()

        use_window = getattr(self.cfg, 'DRUG_USE_WINDOW_IN_ATTENTION', True)
        if use_window and window_mask is not None:
            wm = window_mask.bool() if window_mask.dtype != torch.bool else window_mask
            token_mask = drug_attn_mask & wm
        else:
            token_mask = drug_attn_mask

        attn_padding_mask = ~token_mask

        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        if time_indices is None:
            time_indices = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

        # Embed drug usage
        x = self.usage_embed(drug_usage)  # [B, T, embed_dim//2]

        # Add drug identity encoding (which drugs are used)
        drug_ids = torch.arange(D, device=device).unsqueeze(0).unsqueeze(0).expand(B, T, -1)
        drug_id_embed = self.drug_embed(drug_ids)  # [B, T, D, embed_dim//2]
        drug_id_weighted = (drug_id_embed * drug_usage.unsqueeze(-1)).sum(dim=2)  # [B, T, embed_dim//2]
        drug_id_weighted = drug_id_weighted / drug_usage.sum(dim=-1, keepdim=True).clamp(min=1)

        x = torch.cat([x, drug_id_weighted], dim=-1)  # [B, T, embed_dim]
        x = self.combine(x)

        # Add extra features
        if self.extra_proj is not None:
            extra_parts = []
            if self.use_tslo and drug_tslo is not None:
                extra_parts.append(drug_tslo.unsqueeze(-1))
            if self.use_density and drug_density is not None:
                extra_parts.append(drug_density.unsqueeze(-1))
            if self.use_any_flag and drug_any is not None:
                extra_parts.append(drug_any.unsqueeze(-1))

            if extra_parts:
                extra = torch.cat(extra_parts, dim=-1)
                extra_embed = self.extra_proj(extra)
                x = torch.cat([x, extra_embed], dim=-1)

        x = self.input_proj(x) if hasattr(self, 'input_proj') else x

        # Add time embedding
        time_embed = self.time_embed(time_indices.float())
        x = x + time_embed + self.pos_embed[:, :T, :]

        # Process through layers
        for layer in self.layers:
            attn_out, _ = layer['attn'](
                layer['norm1'](x),
                time_indices=time_indices,
                key_padding_mask=attn_padding_mask
            )
            x = x + attn_out
            x = x + layer['ffn'](layer['norm2'](x))

        # Pooling
        if window_mask is not None:
            pool_mask = window_mask.float().unsqueeze(-1)
        else:
            pool_mask = token_mask.float().unsqueeze(-1)

        x_masked = x * pool_mask
        sum_features = x_masked.sum(dim=1)
        sum_mask = pool_mask.sum(dim=1).clamp(min=1)
        pooled = sum_features / sum_mask

        return self.output(pooled)

    def get_density_summary(self, drug_density: torch.Tensor, window_mask: torch.Tensor) -> torch.Tensor:
        if drug_density is None:
            return torch.zeros(window_mask.shape[0], device=window_mask.device)

        mask = window_mask.float()
        masked_density = drug_density * mask
        return masked_density.sum(dim=1) / mask.sum(dim=1).clamp(min=1)


# ==================== Drug-Lab Cross Attention (Optional) ====================

class DrugLabCrossAttention(nn.Module):
    """
 Optional: Cross-attention from drugs to labs.

 This allows the model to interpret lab values in the context of drug treatments.
 For example, creatinine levels might be interpreted differently when the patient
 is on nephrotoxic drugs.
 """

    def __init__(self, lab_dim: int, drug_dim: int, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.lab_proj = nn.Linear(lab_dim, hidden_dim)
        self.drug_proj = nn.Linear(drug_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, lab_dim)

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        lab_features: torch.Tensor,   # [B, lab_dim]
        drug_features: torch.Tensor,  # [B, drug_dim]
        drug_available: torch.Tensor  # [B] - mask for whether drugs are available
    ) -> torch.Tensor:
        """
 Modulate lab features based on drug context.
 """
        # Project to common space
        lab_proj = self.lab_proj(lab_features).unsqueeze(1)  # [B, 1, hidden_dim]
        drug_proj = self.drug_proj(drug_features).unsqueeze(1)  # [B, 1, hidden_dim]

        # Cross attention: lab queries, drug keys/values
        attn_out, _ = self.cross_attn(
            lab_proj,
            drug_proj,
            drug_proj,
            need_weights=False
        )

        # Residual with gating based on drug availability
        attn_out = self.norm(attn_out).squeeze(1)  # [B, hidden_dim]
        gate = drug_available.unsqueeze(-1)  # [B, 1]

        modulated = self.output_proj(attn_out) * gate
        return lab_features + self.dropout(modulated)


# ==================== Factory Function ====================


class EnhancedDynamicSurvivalModel(nn.Module):
    """
 Example of how to integrate enhanced encoders into the full model.

 This maintains the same interface as DynamicSurvivalModel but uses
 the enhanced lab and drug encoders.
 """

    def __init__(self, cfg: Config, use_enhanced_encoders: bool = True):
        super().__init__()
        self.cfg = cfg
        self.use_enhanced = use_enhanced_encoders

        # All referenced classes (ImageEncoder, DemographicsEncoder, TEmbedding,
        # CrossModalFusion, GatedFusion, LabEncoder, DrugEncoder) are defined
        # in this same file -- reference them directly (no import needed).

        # Image encoder (unchanged)
        if cfg.USE_IMAGE:
            self.image_encoder = ImageEncoder(cfg)
        else:
            self.image_encoder = None

        # Enhanced or original lab encoder
        if cfg.USE_LABS:
            if use_enhanced_encoders:
                self.lab_encoder = DualStreamLabEncoder(cfg)
            else:
                self.lab_encoder = LabEncoder(cfg)  # defined in this file
        else:
            self.lab_encoder = None

        # Enhanced or original drug encoder
        if cfg.USE_DRUGS:
            if use_enhanced_encoders:
                self.drug_encoder = EnhancedDrugEncoder(cfg)
            else:
                self.drug_encoder = DrugEncoder(cfg)  # defined in this file
        else:
            self.drug_encoder = None

        # Demographics encoder (unchanged)
        if cfg.USE_DEMOGRAPHICS:
            self.demo_encoder = DemographicsEncoder(cfg)
        else:
            self.demo_encoder = None

        self.mutation_encoder = None
        if getattr(cfg, 'USE_MUTATION', False):
            n_mut = getattr(cfg, 'N_MUT_GENES', 5000)
            self.mutation_encoder = MutationEncoder(cfg, n_mut_genes=n_mut)

        # T embedding (unchanged)
        if cfg.DYNAMIC_T_INPUT and cfg.USE_T_EMBEDDING:
            self.t_embedding = TEmbedding(cfg)
        else:
            self.t_embedding = None

        # Optional drug-lab cross attention
        self.use_drug_lab_cross = getattr(cfg, 'USE_DRUG_LAB_CROSS_ATTENTION', False)
        if self.use_drug_lab_cross and cfg.USE_LABS and cfg.USE_DRUGS:
            self.drug_lab_cross = DrugLabCrossAttention(
                lab_dim=cfg.LAB_TRANSFORMER_HIDDEN_DIM,
                drug_dim=cfg.DRUG_EMBED_DIM,
                hidden_dim=cfg.FUSION_HIDDEN_DIM // 2,
                num_heads=4
            )
        else:
            self.drug_lab_cross = None

        # Build fusion input dimensions
        input_dims = {}
        if self.image_encoder is not None:
            input_dims['image'] = cfg.IMAGE_OUT_DIM
        if self.lab_encoder is not None:
            input_dims['labs'] = cfg.LAB_TRANSFORMER_HIDDEN_DIM
        if self.drug_encoder is not None:
            input_dims['drugs'] = cfg.DRUG_EMBED_DIM
        if self.demo_encoder is not None:
            input_dims['demographics'] = cfg.DEMOGRAPHIC_HIDDEN_DIM
        if self.mutation_encoder is not None:
            input_dims['mutation'] = getattr(cfg, 'MUTATION_OUT_DIM', 64)
        if self.t_embedding is not None:
            input_dims['t_embed'] = cfg.T_EMBED_DIM
        self.use_lab_trends = getattr(cfg, 'USE_LAB_TREND_FEATURES', False)
        if self.use_lab_trends and cfg.USE_LABS:
            trend_input_dim = cfg.NUM_LAB_TYPES * 5  # 5 features per lab
            trend_hidden = getattr(cfg, 'LAB_TREND_DIM', 32)
            self.trend_mlp = nn.Sequential(
                nn.Linear(trend_input_dim, trend_hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(trend_hidden, trend_hidden),
            )
            input_dims['lab_trend'] = trend_hidden
        else:
            self.trend_mlp = None

        # Fusion — select by cfg.FUSION_TYPE
        fusion_type = getattr(cfg, 'FUSION_TYPE', 'concat').lower()
        self._use_gated_fusion = (fusion_type == 'gated')
        if fusion_type == 'gated':
            self.fusion = GatedFusion(cfg, input_dims)
        elif fusion_type == 'crossmodal':
            self.fusion = CrossModalFusion(cfg, input_dims)
        else:  # 'concat'
            self.fusion = ConcatFusion(cfg, input_dims)

        # Output head (supports Cox or Discrete)
        self.output_head = _create_output_head(cfg, cfg.FUSION_HIDDEN_DIM)
        self._head_type = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower()

        # Auxiliary image-specific survival head (direct CNN supervision)
        self.image_aux_head = None
        if (cfg.USE_IMAGE and
            getattr(cfg, 'AUX_IMAGE_LOSS_ENABLED', False)):
            aux_hidden = getattr(cfg, 'AUX_IMAGE_HIDDEN_DIM', 32)
            aux_dropout = getattr(cfg, 'AUX_IMAGE_DROPOUT', 0.3)
            self.image_aux_head = ImageAuxiliaryHead(
                input_dim=cfg.IMAGE_OUT_DIM,
                hidden_dim=aux_hidden,
                dropout=aux_dropout,
            )
            print(f"  + Auxiliary image survival head enabled "
                  f"(dim={cfg.IMAGE_OUT_DIM}→{aux_hidden}→1)")

        # Auxiliary tabular survival head
        self.tabular_aux_head = None
        if getattr(cfg, 'AUX_TABULAR_LOSS_ENABLED', False):
            tab_input_dim = 0
            if cfg.USE_LABS:
                tab_input_dim += cfg.LAB_TRANSFORMER_HIDDEN_DIM
            if cfg.USE_DRUGS:
                tab_input_dim += cfg.DRUG_EMBED_DIM
            if tab_input_dim > 0:
                tab_hidden = getattr(cfg, 'AUX_TABULAR_HIDDEN_DIM', 32)
                self.tabular_aux_head = TabularAuxiliaryHead(
                    input_dim=tab_input_dim, hidden_dim=tab_hidden,
                    dropout=getattr(cfg, 'AUX_IMAGE_DROPOUT', 0.3),
                )
                print(f"  + Auxiliary tabular survival head enabled "
                      f"(dim={tab_input_dim}→{tab_hidden}→1)")

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
 Forward pass - maintains same interface as original model.

 Key: Supports any t within observation window through window_mask.
 """
        features = {}
        modality_masks = {}
        gate_inputs = {}

        # Compute window mask
        if 't_month' in batch:
            t_month = batch['t_month']
            if t_month.dim() == 0:
                t_month = t_month.unsqueeze(0)
            t_val = t_month[0].item()
            B = batch['image'].shape[0] if 'image' in batch else batch['lab_values'].shape[0]
            T = self.cfg.NUM_TIME_BINS
            device = t_month.device
            window_mask = (torch.arange(T, device=device).unsqueeze(0).expand(B, -1) < t_val)
        else:
            window_mask = batch.get('window_mask', None)

        # Time indices for temporal attention
        if window_mask is not None:
            B, T = window_mask.shape
            time_indices = torch.arange(T, device=window_mask.device).unsqueeze(0).expand(B, -1)
        else:
            time_indices = None

        # Image encoder
        image_embedding = None  # track for auxiliary loss
        if self.image_encoder is not None:
            img_feat = self.image_encoder(batch['image'], batch['image_mask'])
            features['image'] = img_feat
            modality_masks['image'] = batch['image_mask']
            image_embedding = img_feat

        # Lab encoder
        if self.lab_encoder is not None:
            # Determine attention mask
            if 'lab_attn_mask' in batch and batch['lab_attn_mask'] is not None:
                lab_attn_mask = batch['lab_attn_mask']
            elif 'lab_any' in batch and batch['lab_any'] is not None:
                lab_attn_mask = (batch['lab_any'] > 0)
            elif 'lab_mask' in batch and batch['lab_mask'] is not None:
                lab_attn_mask = (batch['lab_mask'].sum(dim=-1) > 0)
            else:
                lab_attn_mask = batch['time_mask'].bool()

            if self.use_enhanced:
                lab_feat = self.lab_encoder(
                    batch['lab_values'],
                    batch['lab_mask'],
                    lab_attn_mask,
                    lab_tslo=batch.get('lab_tslo'),
                    lab_density=batch.get('lab_density'),
                    lab_any=batch.get('lab_any'),
                    window_mask=window_mask,
                    time_indices=time_indices
                )
            else:
                lab_feat = self.lab_encoder(
                    batch['lab_values'],
                    batch['lab_mask'],
                    lab_attn_mask,
                    lab_tslo=batch.get('lab_tslo'),
                    lab_density=batch.get('lab_density'),
                    lab_any=batch.get('lab_any'),
                    window_mask=window_mask
                )

            features['labs'] = lab_feat

            # Compute availability
            if window_mask is not None:
                wm = window_mask.bool() if window_mask.dtype != torch.bool else window_mask
                lab_token_mask = lab_attn_mask.bool() & wm
            else:
                lab_token_mask = lab_attn_mask.bool()
            modality_masks['labs'] = lab_token_mask.any(dim=1).float()

        # Drug encoder
        if self.drug_encoder is not None:
            if 'drug_attn_mask' in batch and batch['drug_attn_mask'] is not None:
                drug_attn_mask = batch['drug_attn_mask']
            elif 'drug_any' in batch and batch['drug_any'] is not None:
                drug_attn_mask = (batch['drug_any'] > 0)
            elif 'drug_usage' in batch:
                drug_attn_mask = (batch['drug_usage'].sum(dim=-1) > 0)
            else:
                drug_attn_mask = batch['time_mask'].bool()

            if self.use_enhanced:
                drug_feat = self.drug_encoder(
                    batch['drug_usage'],
                    drug_attn_mask,
                    drug_tslo=batch.get('drug_tslo'),
                    drug_density=batch.get('drug_density'),
                    drug_any=batch.get('drug_any'),
                    window_mask=window_mask,
                    time_indices=time_indices
                )
            else:
                drug_feat = self.drug_encoder(
                    batch['drug_usage'],
                    drug_attn_mask,
                    drug_tslo=batch.get('drug_tslo'),
                    drug_density=batch.get('drug_density'),
                    drug_any=batch.get('drug_any'),
                    window_mask=window_mask
                )

            features['drugs'] = drug_feat

            if window_mask is not None:
                wm = window_mask.bool() if window_mask.dtype != torch.bool else window_mask
                drug_token_mask = drug_attn_mask.bool() & wm
            else:
                drug_token_mask = drug_attn_mask.bool()
            modality_masks['drugs'] = drug_token_mask.any(dim=1).float()

        # Drug-Lab cross attention (optional)
        if self.drug_lab_cross is not None and 'labs' in features and 'drugs' in features:
            features['labs'] = self.drug_lab_cross(
                features['labs'],
                features['drugs'],
                modality_masks['drugs']
            )

        # Demographics
        if self.demo_encoder is not None:
            demo_feat = self.demo_encoder(batch['demographics'])
            features['demographics'] = demo_feat
            modality_masks['demographics'] = torch.ones(
                batch['demographics'].shape[0], device=batch['demographics'].device
            )

        if self.mutation_encoder is not None and 'mutation' in batch and batch['mutation'].numel() > 0:
            mut_mask = batch.get('mutation_mask', torch.ones(batch['mutation'].shape[0], device=batch['mutation'].device))
            mut_feat = self.mutation_encoder(batch['mutation'], mut_mask)
            features['mutation'] = mut_feat
            modality_masks['mutation'] = mut_mask

        # T embedding
        if self.t_embedding is not None and 't_month' in batch:
            t_feat = self.t_embedding(batch['t_month'])
            features['t_embed'] = t_feat
            modality_masks['t_embed'] = torch.ones(
                batch['t_month'].shape[0], device=batch['t_month'].device
            )
            if self._use_gated_fusion:
                gate_inputs['t_embed'] = t_feat
        if self.trend_mlp is not None and 'lab_trend' in batch:
            trend_feat = self.trend_mlp(batch['lab_trend'])
            features['lab_trend'] = trend_feat
            modality_masks['lab_trend'] = torch.ones(
                trend_feat.shape[0], device=trend_feat.device
            )

        # Fusion
        if self._use_gated_fusion:
            fused, fusion_info = self.fusion(
                features, modality_masks, gate_inputs=gate_inputs,
                return_diagnostics=True
            )
        else:
            fused, fusion_info = self.fusion(
                features, modality_masks,
                return_diagnostics=True
            )

        # Survival head output
        head_out = self.output_head(fused)

        # Build unified output contract
        if self._head_type == 'discrete':
            hazard_logits = head_out
            K = self.cfg.DISCRETE_HAZARD.get_num_bins()
            assert hazard_logits.dim() == 2, (
                f"Discrete head hazard_logits must be [B, K], got shape {hazard_logits.shape}"
            )
            assert hazard_logits.shape[1] == K, (
                f"Discrete head K mismatch: model outputs {hazard_logits.shape[1]} "
                f"but config expects K={K}"
            )
            hazard_probs = torch.sigmoid(hazard_logits)
            surv_curve = torch.cumprod(1.0 - hazard_probs, dim=-1)
            rank_score = (1.0 - surv_curve[:, -1]).unsqueeze(-1)
            bin_size = float(self.cfg.DISCRETE_HAZARD.BIN_SIZE_DAYS)
            risk_1y = compute_risk_at_horizon(365.0, hazard_probs, surv_curve, K, bin_size)
            risk_2y = compute_risk_at_horizon(730.0, hazard_probs, surv_curve, K, bin_size)

            # Discrete head: Cox-specific fields set to NaN to prevent misuse.
            # Use rank_score for ranking, risk_1y/risk_2y for calibrated probabilities.
            _nan = torch.full_like(rank_score, float('nan'))
            output = {
                'head_type': 'discrete',
                'risk_score': rank_score,
                'rank_score': rank_score,
                'risk_1y': risk_1y,
                'risk_2y': risk_2y,
                'surv_curve': surv_curve,
                'hazard_logits': hazard_logits,
                'cox_hazard': _nan,
                'log_hazard': _nan,
                'surv_prob': surv_curve,
                'fused_features': fused,
                'fusion_weights': fusion_info.get('weights', None) if fusion_info else None,
                'fusion_attention': fusion_info.get('attention', None) if fusion_info else None,
                'image_embedding': image_embedding,
            }
            if self.image_aux_head is not None and image_embedding is not None:
                output['aux_image_risk'] = self.image_aux_head(image_embedding)
            if self.tabular_aux_head is not None:
                tab_parts = []
                if 'labs' in features:
                    tab_parts.append(features['labs'])
                if 'drugs' in features:
                    tab_parts.append(features['drugs'])
                if tab_parts:
                    tab_cat = torch.cat(tab_parts, dim=-1)
                    output['aux_tabular_risk'] = self.tabular_aux_head(tab_cat)
                    output['tabular_embedding'] = tab_cat.detach()
            return output
        else:
            hazard = head_out
            output = {
                'head_type': 'cox',
                'risk_score': hazard,
                'cox_hazard': hazard,
                'log_hazard': hazard,
                'fused_features': fused,
                'fusion_weights': fusion_info.get('weights', None) if fusion_info else None,
                'fusion_attention': fusion_info.get('attention', None) if fusion_info else None,
                'image_embedding': image_embedding,
            }
            if self.image_aux_head is not None and image_embedding is not None:
                output['aux_image_risk'] = self.image_aux_head(image_embedding)
            if self.tabular_aux_head is not None:
                tab_parts = []
                if 'labs' in features:
                    tab_parts.append(features['labs'])
                if 'drugs' in features:
                    tab_parts.append(features['drugs'])
                if tab_parts:
                    tab_cat = torch.cat(tab_parts, dim=-1)
                    output['aux_tabular_risk'] = self.tabular_aux_head(tab_cat)
                    output['tabular_embedding'] = tab_cat.detach()
            return output

    def set_image_backbone_trainable(self, trainable: bool):
        if self.image_encoder is not None:
            self.image_encoder.set_backbone_trainable(trainable)

    def unfreeze_image_stage(self, stage: int, keep_bn_frozen: bool = True):
        """Progressive unfreeze of image encoder by stage."""
        if self.image_encoder is not None and hasattr(self.image_encoder, 'unfreeze_stage'):
            self.image_encoder.unfreeze_stage(stage, keep_bn_frozen=keep_bn_frozen)

    def get_parameter_groups(self, base_lr: float) -> List[Dict]:
        param_groups = []

        if self.image_encoder is not None:
            backbone_mult = getattr(self.cfg, 'IMAGE_BACKBONE_LR_MULT', 0.1)
            param_groups.extend(
                self.image_encoder.get_parameter_groups(base_lr, backbone_mult)
            )

        other_params = []
        for name, module in [
            ('lab_encoder', self.lab_encoder),
            ('drug_encoder', self.drug_encoder),
            ('demo_encoder', self.demo_encoder),
            ('mutation_encoder', self.mutation_encoder),
            ('t_embedding', self.t_embedding),
            ('trend_mlp', self.trend_mlp),
            ('fusion', self.fusion),
            ('output_head', self.output_head),
            ('drug_lab_cross', self.drug_lab_cross),
            ('image_aux_head', self.image_aux_head),
            ('tabular_aux_head', self.tabular_aux_head),
        ]:
            if module is not None:
                other_params.extend(list(module.parameters()))

        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'name': 'other'
            })

        return param_groups

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
