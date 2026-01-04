# -*- coding: utf-8 -*-
"""
Multi-Modal Survival Model

Output: dict with cox_hazard, binary_logit, binary_prob, fused_features
Note: risk_score is computed externally via RiskScoreCalculator
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ==================== Positional Encoding ====================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 256, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div)
        else:
            pe[:, 1::2] = torch.cos(position * div[:-1])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


# ==================== Lab Time Series Encoder ====================

class LabTimeSeriesEncoder(nn.Module):
    """
    Transformer encoder for time-series lab values
    
    Features:
    - dtype-matched mask values to prevent float16 overflow
    - Numerical stability checks
    - Gradient clipping
    """
    def __init__(self, cfg: Optional[Config] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        
        self.num_labs = self.cfg.NUM_LAB_TYPES
        self.max_T = self.cfg.MAX_LAB_TIMEPOINTS
        self.hidden = self.cfg.LAB_TRANSFORMER_HIDDEN_DIM
        self.dropout = self.cfg.LAB_TRANSFORMER_DROPOUT
        self.n_head = self.cfg.LAB_TRANSFORMER_NUM_HEADS
        self.n_layer = self.cfg.LAB_TRANSFORMER_NUM_LAYERS
        
        # Lab type embedding
        self.lab_embed = nn.Embedding(self.num_labs, self.cfg.LAB_EMBED_DIM)
        
        # Value projection
        self.value_proj = nn.Linear(self.cfg.LAB_VALUE_DIM, self.cfg.LAB_EMBED_DIM)
        
        # Time projection
        in_dim = self.num_labs * self.cfg.LAB_EMBED_DIM * 2
        
        self.time_proj = nn.Sequential(
            nn.Linear(in_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        
        self.pos = PositionalEncoding(self.hidden, max_len=self.max_T + 8)
        
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden,
            nhead=self.n_head,
            dim_feedforward=self.hidden * 4,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=self.n_layer)
        
        # Attention pooling
        self.attn_pool = nn.Linear(self.hidden, 1, bias=False)
        
        self.out = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )

    @property
    def out_dim(self) -> int:
        return self.hidden

    def forward(self, lab_values: torch.Tensor, lab_mask: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lab_values: [B, T, L]
            lab_mask: [B, T, L]
            seq_mask: [B, T]
        Returns:
            [B, H]
        """
        B, T, L = lab_values.shape
        device = lab_values.device
        
        # Check for NaN/Inf in input
        if not torch.isfinite(lab_values).all():
            lab_values = torch.nan_to_num(lab_values, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Lab type embeddings
        lab_ids = torch.arange(L, device=device)
        lab_embeds = self.lab_embed(lab_ids)  # [L, E]
        
        # Value embeddings
        values_expanded = lab_values.unsqueeze(-1)  # [B, T, L, 1]
        value_embeds = self.value_proj(values_expanded)  # [B, T, L, E]
        
        # Broadcast lab embeddings
        lab_embeds_expanded = lab_embeds.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)
        
        # Combine
        combined = torch.cat([lab_embeds_expanded, value_embeds], dim=-1)
        
        # Mask out missing values
        mask_expanded = lab_mask.unsqueeze(-1).float()
        combined = combined * mask_expanded
        
        # Flatten
        combined_flat = combined.view(B, T, -1)
        
        # Time projection
        x = self.time_proj(combined_flat)
        
        # Check after projection
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        x = self.pos(x)
        
        # Transformer encoding
        pad = (seq_mask == 0)  # [B, T]
        has_any_data = seq_mask.sum(dim=1) > 0  # [B]
        
        if has_any_data.any():
            if has_any_data.all():
                z = self.encoder(x, src_key_padding_mask=pad)
                
                if not torch.isfinite(z).all():
                    z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Attention pooling with dtype-matched mask values
                mask = (~pad).unsqueeze(-1)  # [B, T, 1]
                score = self.attn_pool(z)  # [B, T, 1]
                
                # Create mask value with matching dtype/device
                if score.dtype == torch.float16:
                    mask_value = torch.tensor(-1e3, dtype=score.dtype, device=score.device)
                else:
                    mask_value = torch.tensor(-1e9, dtype=score.dtype, device=score.device)
                
                score = score.masked_fill(~mask, mask_value)
                score = torch.clamp(score, min=-50, max=50)
                
                alpha = torch.softmax(score, dim=1)  # [B, T, 1]
                
                if not torch.isfinite(alpha).all():
                    alpha = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp(min=1)
                
                z = (z * alpha).sum(dim=1)  # [B, H]
            else:
                z = torch.zeros(B, self.hidden, device=device, dtype=x.dtype)
                
                valid_indices = torch.where(has_any_data)[0]
                x_valid = x[valid_indices]
                pad_valid = pad[valid_indices]
                
                z_valid = self.encoder(x_valid, src_key_padding_mask=pad_valid)
                
                if not torch.isfinite(z_valid).all():
                    z_valid = torch.nan_to_num(z_valid, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Attention pooling for valid samples
                mask_valid = (~pad_valid).unsqueeze(-1)
                score_valid = self.attn_pool(z_valid)
                
                if score_valid.dtype == torch.float16:
                    mask_value = torch.tensor(-1e3, dtype=score_valid.dtype, device=score_valid.device)
                else:
                    mask_value = torch.tensor(-1e9, dtype=score_valid.dtype, device=score_valid.device)
                
                score_valid = score_valid.masked_fill(~mask_valid, mask_value)
                score_valid = torch.clamp(score_valid, min=-50, max=50)
                
                alpha_valid = torch.softmax(score_valid, dim=1)
                
                if not torch.isfinite(alpha_valid).all():
                    alpha_valid = mask_valid.float() / mask_valid.float().sum(dim=1, keepdim=True).clamp(min=1)
                
                z_valid_pooled = (z_valid * alpha_valid).sum(dim=1)
                
                z[valid_indices] = z_valid_pooled
        else:
            z = torch.zeros(B, self.hidden, device=device, dtype=x.dtype)
        
        # Final output
        z = self.out(z)
        if not torch.isfinite(z).all():
            z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        
        return z


# ==================== Image Encoder ====================

class ImageEncoder(nn.Module):
    """Image encoder with Global Average Pooling"""
    def __init__(self, cfg: Optional[Config] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        
        in_c = self.cfg.IMAGE_INPUT_CHANNELS
        hidden_dims = self.cfg.CNN_HIDDEN_DIMS
        dropout = self.cfg.CNN_DROPOUT
        
        layers = []
        for h_dim in hidden_dims:
            layers.extend([
                nn.Conv2d(in_c, h_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout)
            ])
            in_c = h_dim
        
        self.conv_net = nn.Sequential(*layers)
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[-1], self.cfg.FUSION_HIDDEN_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

    @property
    def out_dim(self) -> int:
        return self.cfg.FUSION_HIDDEN_DIM

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Forward with input validation"""
        if not torch.isfinite(image).all():
            image = torch.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        
        x = self.conv_net(image)
        
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        x = self.gap(x)
        x = self.projection(x)
        
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        return x


# ==================== Clinical Encoder ====================

class ClinicalEncoder(nn.Module):
    def __init__(self, cfg: Optional[Config] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        
        in_dim = self.cfg.STATIC_CLINICAL_INPUT_DIM
        hidden_dim = self.cfg.STATIC_CLINICAL_HIDDEN_DIM
        dropout = self.cfg.STATIC_CLINICAL_DROPOUT
        
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.cfg.FUSION_HIDDEN_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

    @property
    def out_dim(self) -> int:
        return self.cfg.FUSION_HIDDEN_DIM

    def forward(self, clinical_features: torch.Tensor) -> torch.Tensor:
        """Forward with input validation"""
        if not torch.isfinite(clinical_features).all():
            clinical_features = torch.nan_to_num(clinical_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        x = self.encoder(clinical_features)
        
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        return x


# ==================== Multi-Modal Fusion ====================

class MultiModalFusion(nn.Module):
    """Multi-modal fusion with gated attention weighting"""
    def __init__(self, in_dims: List[int], cfg: Optional[Config] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        
        assert len(in_dims) > 0
        self.d_fuse = self.cfg.FUSION_HIDDEN_DIM
        self.n_heads = self.cfg.FUSION_NUM_HEADS
        self.dropout = self.cfg.FUSION_DROPOUT

        self.projs = nn.ModuleList([nn.Linear(d, self.d_fuse) for d in in_dims])
        
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_fuse,
            nhead=self.n_heads,
            dim_feedforward=self.d_fuse * 4,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        
        # Gated weighting
        self.alpha_proj = nn.Linear(self.d_fuse, 1, bias=False)
        
        self.post = nn.Sequential(
            nn.LayerNorm(self.d_fuse),
            nn.Linear(self.d_fuse, self.d_fuse),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )

    @property
    def out_dim(self) -> int:
        return self.d_fuse

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """Forward with numerical stability checks"""
        # Projection
        tokens = []
        for proj, f in zip(self.projs, feats):
            if not torch.isfinite(f).all():
                f = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
            tokens.append(proj(f))
        
        x = torch.stack(tokens, dim=1)  # [B, M, D]
        
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        x = self.encoder(x)
        
        if not torch.isfinite(x).all():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Gated attention weighting
        w = self.alpha_proj(torch.tanh(x))  # [B, M, 1]
        w = torch.clamp(w, min=-50, max=50)
        
        alpha = torch.softmax(w, dim=1)  # [B, M, 1]
        
        if not torch.isfinite(alpha).all():
            M = alpha.size(1)
            alpha = torch.ones_like(alpha) / M
        
        fused = (x * alpha).sum(dim=1)  # [B, D]
        
        output = self.post(fused)
        
        if not torch.isfinite(output).all():
            output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
        
        return output


# ==================== Prediction Heads ====================

class PredictionHeads(nn.Module):
    """
    Prediction heads for Cox hazard and binary classification.
    
    Outputs:
    - cox_h: Raw log-hazard (for Cox loss)
    - logit: Binary classification logit (for BCE loss)
    
    Note: risk_score computed externally via RiskScoreCalculator
    """
    def __init__(self, d_in: int, cfg: Optional[Config] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        
        drop = self.cfg.FUSION_DROPOUT
        self.cox = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_in, self.cfg.OUTPUT_DIM),
        )
        self.bin = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_in, 1),
        )

    def forward(self, z: torch.Tensor):
        """
        Forward pass for prediction heads.
        
        Args:
            z: Fused feature tensor [B, D]
            
        Returns:
            cox_h: Raw log-hazard for Cox loss computation
            logit: Binary classification logit
        """
        cox_h = self.cox(z)
        logit = self.bin(z)
        
        # Check outputs for numerical issues
        if not torch.isfinite(cox_h).all():
            cox_h = torch.nan_to_num(cox_h, nan=0.0, posinf=0.0, neginf=0.0)
        
        if not torch.isfinite(logit).all():
            logit = torch.nan_to_num(logit, nan=0.0, posinf=0.0, neginf=0.0)
        
        return cox_h, logit


# ==================== Main Model ====================

class MultiModalCoxModel(nn.Module):
    """
    Multi-modal survival model
    
    Features:
    - Reads modality toggles from cfg instance
    - Output is always dict with fixed keys
    """
    def __init__(self, cfg: Optional[Config] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Config()
        
        self.use_labs = self.cfg.USE_LABS
        self.use_image = self.cfg.USE_IMAGE
        self.use_clinical = self.cfg.USE_CLINICAL
        
        # Ablation: whether to pad missing modalities with zeros
        self.pad_missing_modalities = getattr(self.cfg, 'ABLATION_PAD_MISSING_MODALITIES', False)

        # Always create all encoders if padding is enabled
        if self.pad_missing_modalities:
            self.lab_enc = LabTimeSeriesEncoder(cfg=self.cfg)
            self.img_enc = ImageEncoder(cfg=self.cfg)
            self.cli_enc = ClinicalEncoder(cfg=self.cfg)
            in_dims = [self.lab_enc.out_dim, self.img_enc.out_dim, self.cli_enc.out_dim]
        else:
            in_dims = []
            if self.use_labs:
                self.lab_enc = LabTimeSeriesEncoder(cfg=self.cfg)
                in_dims.append(self.lab_enc.out_dim)
            
            if self.use_image:
                self.img_enc = ImageEncoder(cfg=self.cfg)
                in_dims.append(self.img_enc.out_dim)
            
            if self.use_clinical:
                self.cli_enc = ClinicalEncoder(cfg=self.cfg)
                in_dims.append(self.cli_enc.out_dim)

            if len(in_dims) == 0:
                raise ValueError("No modality enabled")

        self.fuse = MultiModalFusion(in_dims, cfg=self.cfg)
        self.heads = PredictionHeads(self.fuse.out_dim, cfg=self.cfg)
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with smaller values to prevent overflow"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass returns unified dict output
        
        Output keys:
            - cox_hazard: Raw log-hazard for Cox loss
            - binary_logit: Raw logit for BCE loss
            - binary_prob: Sigmoid(logit) for probability
            - fused_features: Fused embedding for downstream use
            
        NOTE: risk_score is computed externally via RiskScoreCalculator
        """
        device = next(self.parameters()).device
        batch_size = batch["os_days"].size(0)
        
        if self.pad_missing_modalities:
            feats = []
            
            # Lab features
            if self.use_labs:
                lab_values = batch["lab_values"].to(device)
                lab_mask = batch["lab_mask"].to(device)
                lab_seqmask = batch["lab_seq_mask"].to(device)
                lab_feat = self.lab_enc(lab_values, lab_mask, lab_seqmask)
            else:
                lab_feat = torch.zeros(batch_size, self.lab_enc.out_dim, device=device)
            feats.append(lab_feat)
            
            # Image features
            if self.use_image:
                img = batch["image"].to(device)
                img_feat = self.img_enc(img)
            else:
                img_feat = torch.zeros(batch_size, self.img_enc.out_dim, device=device)
            feats.append(img_feat)
            
            # Clinical features
            if self.use_clinical:
                cli = batch["clinical_features"].to(device)
                cli_feat = self.cli_enc(cli)
            else:
                cli_feat = torch.zeros(batch_size, self.cli_enc.out_dim, device=device)
            feats.append(cli_feat)
        else:
            feats = []

            if self.use_labs:
                lab_values = batch["lab_values"].to(device)
                lab_mask = batch["lab_mask"].to(device)
                lab_seqmask = batch["lab_seq_mask"].to(device)
                lab_feat = self.lab_enc(lab_values, lab_mask, lab_seqmask)
                feats.append(lab_feat)

            if self.use_image:
                img = batch["image"].to(device)
                img_feat = self.img_enc(img)
                feats.append(img_feat)

            if self.use_clinical:
                cli = batch["clinical_features"].to(device)
                cli_feat = self.cli_enc(cli)
                feats.append(cli_feat)

        # Fusion & prediction
        z = self.fuse(feats)
        cox_h, logit = self.heads(z)
        prob = torch.sigmoid(logit)

        return {
            "cox_hazard": cox_h,
            "binary_logit": logit,
            "binary_prob": prob,
            "fused_features": z
        }


def create_model(cfg: Config) -> MultiModalCoxModel:
    """Create model with configuration"""
    model = MultiModalCoxModel(cfg=cfg)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\n" + "=" * 80)
    print("MODEL ARCHITECTURE")
    print("=" * 80)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Configuration: {cfg.get_modality_config_string()}")
    print(f"Labs encoder: {model.use_labs}")
    if model.use_labs:
        print(f"  - Lab types: {cfg.NUM_LAB_TYPES}")
        print(f"  - Max timepoints: {cfg.MAX_LAB_TIMEPOINTS}")
    print(f"Image encoder: {model.use_image}")
    print(f"Clinical encoder: {model.use_clinical}")
    print(f"Fusion: Gated attention")
    print(f"Output: Raw log-hazard (use RiskScoreCalculator for calibrated risk)")
    print("=" * 80 + "\n")
    
    return model
