# -*- coding: utf-8 -*-
"""
Explainability Module for Dynamic-t Survival Analysis

- Integrated Gradients for image attribution
- DeepInsight reverse mapping to gene importance
- Time-aware lab/drug attribution
- Risk-stratified drug treatment patterns
- Publication-quality gene importance figures
"""

import os
import re
import pickle
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from pyDeepInsight import ImageTransformer
    _HAS_PYDEEPINSIGHT = True
except Exception:
    ImageTransformer = None
    _HAS_PYDEEPINSIGHT = False


class IntegratedGradientsImage:
    """
 Compute Integrated Gradients for image input.

 IG captures which pixels contribute most to the model's hazard prediction
 by integrating gradients along the path from baseline (zeros) to input.
 """

    def __init__(self, model: nn.Module, device: str = 'cuda', n_steps: int = 50,
                 explain_target: str = 'log_hazard'):
        self.model = model.to(device)
        self.device = device
        self.n_steps = n_steps
        self.explain_target = explain_target  # 'log_hazard', 'risk_1y', 'risk_2y'

    def compute_ig(self, batch: Dict, channel: int = None) -> np.ndarray:
        """
 Compute Integrated Gradients for image input.

 Args:
 batch: Input batch dictionary
 channel: If specified, compute IG for specific channel only
 0 = expression, 1 = mutation

 Returns:
 [B, C, H, W] or [B, H, W] attribution map
 """
        self.model.eval()

        image = batch['image'].to(self.device)
        baseline = torch.zeros_like(image)

        scaled_inputs = []
        for alpha in np.linspace(0, 1, self.n_steps):
            scaled = baseline + alpha * (image - baseline)
            scaled_inputs.append(scaled)

        gradients = []
        for scaled_input in scaled_inputs:
            scaled_input = scaled_input.clone().requires_grad_(True)
            batch_copy = {k: v.clone() if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
            batch_copy['image'] = scaled_input
            batch_copy = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch_copy.items()}

            output = self.model(batch_copy)
            # For Cox: use log_hazard (direction-clear: higher = more risk)
            # For discrete: use risk_1y or risk_2y (horizon-specific, signed)
            if output.get('head_type') == 'discrete' and self.explain_target in ('risk_1y', 'risk_2y'):
                target = output[self.explain_target]
            else:
                target = output['log_hazard']

            self.model.zero_grad()
            target.sum().backward(retain_graph=True)

            grad = scaled_input.grad.detach().cpu().numpy()
            gradients.append(grad)

        gradients = np.array(gradients)
        avg_gradients = np.mean(gradients, axis=0)

        image_np = image.detach().cpu().numpy()
        ig = (image_np - 0) * avg_gradients

        if channel is not None:
            return ig[:, channel, :, :]
        return ig

    def compute_channel_attribution(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
 Compute attribution maps for expression (ch0) and mutation (ch1) channels.

 Returns:
 (expr_attr, mut_attr): Each is [H, W] mean attribution across all samples
 """
        expr_igs = []
        mut_igs = []

        for batch in loader:
            ig = self.compute_ig(batch)
            expr_igs.append(np.abs(ig[:, 0]).mean(axis=0))
            if ig.shape[1] > 1:
                mut_igs.append(np.abs(ig[:, 1]).mean(axis=0))

        expr_attr = np.mean(expr_igs, axis=0) if expr_igs else None
        mut_attr = np.mean(mut_igs, axis=0) if mut_igs else None

        return expr_attr, mut_attr

    def compute_signed_attribution(self, loader: DataLoader, channel: int = 0) -> np.ndarray:
        """Compute signed attribution (preserves direction: positive=risk, negative=protective)."""
        signed_igs = []

        for batch in loader:
            ig = self.compute_ig(batch, channel=channel)
            signed_igs.append(ig.mean(axis=0))

        return np.mean(signed_igs, axis=0)


class DeepInsightGeneMapper:
    """ Map pixel attributions back to genes using DeepInsight coordinates.

    Sources (in priority order):
    - cfg.IMAGE_TRANSFORMER_PATH (pickled pyDeepInsight ImageTransformer)
    - cfg.GENE_NAMES_PATH (CSV listing the original feature/gene order)
    - coords CSV containing columns [gene, x, y]
    """

    def __init__(
        self,
        cfg=None,
        coords_path: str = None,
        gene_names_path: str = None,
        transformer_path: str = None,
        image_size: int = 224,
        coord_format: str = None,
    ):
        self.cfg = cfg
        self.image_size = image_size
        self.coord_format = coord_format

        self.coords: pd.DataFrame | None = None
        self._raw_coords = None
        self._raw_gene_names = None
        self._coords_hw = None  # (H,W) for which coords df was built

        # Prefer transformer+gene_names when available
        if cfg is not None:
            transformer_path = transformer_path or getattr(cfg, 'IMAGE_TRANSFORMER_PATH', None)
            gene_names_path = gene_names_path or getattr(cfg, 'GENE_NAMES_PATH', None)
            if self.coord_format is None:
                self.coord_format = getattr(cfg, 'COORD_FORMAT', None)

        if transformer_path and gene_names_path:
            try:
                self._raw_gene_names = self._load_gene_names(gene_names_path)
                self._raw_coords = self._load_transformer_coords(transformer_path)
                # Do not build df yet; build on first map_to_genes using real H,W
            except Exception as e:
                print(f"[WARN] Failed to load mapping from transformer+gene_names: {e}")
                self._raw_coords, self._raw_gene_names = None, None

        # Fallback: coords csv (current explain.py behavior)
        if (self._raw_coords is None or self._raw_gene_names is None) and coords_path:
            self._load_coords_csv(coords_path)

    @staticmethod
    def _load_gene_names(gene_names_path: str) -> list[str]:
        if not os.path.exists(gene_names_path):
            raise FileNotFoundError(f"GENE_NAMES_PATH not found: {gene_names_path}")
        genes_df = pd.read_csv(gene_names_path)
        if 'genes' in genes_df.columns:
            return genes_df['genes'].astype(str).tolist()
        return genes_df.iloc[:, 0].astype(str).tolist()

    @staticmethod
    def _load_transformer_coords(transformer_path: str) -> np.ndarray:
        if not os.path.exists(transformer_path):
            raise FileNotFoundError(f"IMAGE_TRANSFORMER_PATH not found: {transformer_path}")

        if not _HAS_PYDEEPINSIGHT:
            raise ImportError("pyDeepInsight is not available (required to unpickle ImageTransformer)")

      
        if ImageTransformer is not None and not hasattr(ImageTransformer, 'coordinate_optimal_assignment'):
            ImageTransformer.coordinate_optimal_assignment = lambda self, *a, **k: None

        with open(transformer_path, 'rb') as f:
            transformer = pickle.load(f)

        if hasattr(transformer, 'coords') and callable(transformer.coords):
            coords = transformer.coords()
        elif hasattr(transformer, '_coords'):
            coords = transformer._coords
        else:
            raise AttributeError('ImageTransformer does not expose coords (expected .coords() or ._coords)')

        coords = np.asarray(coords)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Unexpected coords shape: {coords.shape}")
        return coords

    def _load_coords_csv(self, coords_path: str) -> None:
        if not os.path.exists(coords_path):
            print(f"[WARN] Gene coords file not found: {coords_path}")
            self.coords = None
            return

        df = pd.read_csv(coords_path)
        col_map = {
            'gene_name': 'gene', 'symbol': 'gene', 'hugo': 'gene',
            'pixel_x': 'x', 'pixel_y': 'y', 'col': 'x', 'row': 'y'
        }
        df.rename(columns={c: col_map.get(c, c) for c in df.columns}, inplace=True)

        if 'gene' not in df.columns or 'x' not in df.columns or 'y' not in df.columns:
            print("[WARN] coords CSV missing required columns (need gene,x,y)")
            self.coords = None
            return

        df['gene'] = df['gene'].astype(str)
        df['x'] = np.round(df['x'].astype(float)).astype(int)
        df['y'] = np.round(df['y'].astype(float)).astype(int)
        self.coords = df[['gene', 'x', 'y']].copy()
        self._coords_hw = None

    @staticmethod
    def _validate_coords_orientation(coords: np.ndarray, H: int, W: int) -> str:
        """Auto-detect coords format: 'xy' or 'rc'."""
        xy_inbound = np.sum((coords[:, 0] >= 0) & (coords[:, 0] < W) &
                            (coords[:, 1] >= 0) & (coords[:, 1] < H))
        rc_inbound = np.sum((coords[:, 0] >= 0) & (coords[:, 0] < H) &
                            (coords[:, 1] >= 0) & (coords[:, 1] < W))

        total = max(int(coords.shape[0]), 1)
        xy_ratio = xy_inbound / total
        rc_ratio = rc_inbound / total

        print(f"  Coords auto-detect: (x,y)={xy_ratio:.1%}, (row,col)={rc_ratio:.1%}")
        if abs(xy_ratio - rc_ratio) < 0.05:
            print(" [WARN] Ratios too close; set cfg.COORD_FORMAT to override ('xy' or 'rc').")

        return 'xy' if xy_ratio > rc_ratio else 'rc'

    def _ensure_coords_df(self, H: int, W: int) -> None:
        """Build coords DataFrame from raw transformer coords + gene names, for current H,W."""
        if self.coords is not None and self._coords_hw == (H, W):
            return

        if self._raw_coords is None or self._raw_gene_names is None:
            return

        coords = self._raw_coords
        genes = self._raw_gene_names
        if coords.shape[0] != len(genes):
            min_len = min(coords.shape[0], len(genes))
            coords = coords[:min_len]
            genes = genes[:min_len]

        fmt = self.coord_format
        if fmt not in ('xy', 'rc'):
            fmt = self._validate_coords_orientation(coords, H=H, W=W)

        if fmt == 'xy':
            xs = coords[:, 0]
            ys = coords[:, 1]
        else:
            ys = coords[:, 0]
            xs = coords[:, 1]

        df = pd.DataFrame({'gene': pd.Series(genes, dtype=str), 'x': xs, 'y': ys})
        df['x'] = np.round(df['x'].astype(float)).astype(int)
        df['y'] = np.round(df['y'].astype(float)).astype(int)
        df = df[(df['x'] >= 0) & (df['x'] < W) & (df['y'] >= 0) & (df['y'] < H)].copy()
        self.coords = df.reset_index(drop=True)
        self._coords_hw = (H, W)

    def map_to_genes(self, pixel_attribution: np.ndarray,
                     radius: int = 2, aggregation: str = 'mean') -> pd.DataFrame:
        """Map pixel attribution to gene importance."""
        if pixel_attribution is None:
            return pd.DataFrame(columns=['gene', 'importance', 'x', 'y', 'abs_importance'])

        H, W = pixel_attribution.shape
        self._ensure_coords_df(H, W)

        if self.coords is None or len(self.coords) == 0:
            return pd.DataFrame(columns=['gene', 'importance', 'x', 'y', 'abs_importance'])

        xs = self.coords['x'].to_numpy(dtype=int)
        ys = self.coords['y'].to_numpy(dtype=int)
        genes = self.coords['gene'].astype(str).to_numpy()

        gene_importance = []

        for gene, x, y in zip(genes, xs, ys):
            if x < 0 or x >= W or y < 0 or y >= H:
                continue

            x_min, x_max = max(0, x - radius), min(W, x + radius + 1)
            y_min, y_max = max(0, y - radius), min(H, y + radius + 1)
            region = pixel_attribution[y_min:y_max, x_min:x_max]
            if region.size == 0:
                continue

            if aggregation == 'mean':
                importance = float(region.mean())
            elif aggregation == 'max':
                abs_region = np.abs(region)
                max_idx = np.unravel_index(abs_region.argmax(), abs_region.shape)
                importance = float(region[max_idx])
            else:
                importance = float(region.sum())

            gene_importance.append({
                'gene': gene, 'importance': importance,
                'x': int(x), 'y': int(y), 'abs_importance': abs(importance)
            })

        df = pd.DataFrame(gene_importance)
        if len(df) > 0:
            df = df.sort_values('abs_importance', ascending=False)
        return df

    def get_top_genes(self, pixel_attribution: np.ndarray,
                      top_k: int = 50, direction: str = 'both') -> pd.DataFrame:
        gene_df = self.map_to_genes(pixel_attribution)

        if direction == 'risk':
            gene_df = gene_df[gene_df['importance'] > 0]
        elif direction == 'protective':
            gene_df = gene_df[gene_df['importance'] < 0]

        return gene_df.head(top_k)

    @property
    def gene_names(self) -> list:
        """Return list of gene names."""
        if self.coords is None and self._raw_gene_names is not None and self._raw_coords is not None:
            self._ensure_coords_df(self.image_size, self.image_size)
        if self.coords is not None and 'gene' in self.coords.columns:
            return self.coords['gene'].astype(str).tolist()
        if self._raw_gene_names is not None:
            return list(self._raw_gene_names)
        return []

    @property
    def coords_array(self) -> np.ndarray:
        """Return (N, 2) ndarray of [x, y] coordinates."""
        if self.coords is None and self._raw_gene_names is not None and self._raw_coords is not None:
            self._ensure_coords_df(self.image_size, self.image_size)
        if self.coords is not None and 'x' in self.coords.columns:
            return self.coords[['x', 'y']].values.astype(float)
        if self._raw_coords is not None:
            return self._raw_coords
        return np.empty((0, 2))


class TimeAwareGradientAttribution:
    """
 Gradient-based attribution preserving time dimension.

 Improvements :
 - Returns SIGNED attribution (no abs) to preserve risk/protective direction
 - Only aggregates gradients at OBSERVED positions (uses lab_mask filtering)
 - Separately computes attribution for values vs missingness features (TSLO, density, mask)
 - Provides both per-sample and aggregated statistics
 """

    def __init__(self, model: nn.Module, device: str = 'cuda',
                 explain_target: str = 'log_hazard'):
        self.model = model.to(device)
        self.device = device
        self.explain_target = explain_target

    def compute_lab_attribution(self, loader: DataLoader, aggregate_time: bool = False,
                                return_signed: bool = True,
                                mask_filter: bool = True) -> np.ndarray:
        """
 Compute gradient-based attribution for lab values.

 Args:
 loader: DataLoader with batches
 aggregate_time: If True, average across time dimension
 return_signed: If True, return signed gradients (preserves direction)
 If False, return abs gradients (magnitude only)
 mask_filter: If True, only aggregate at observed positions (lab_mask > 0)

 Returns:
 Attribution array [T, L] or [L] if aggregate_time=True
 """
        self.model.eval()
        all_grads = []
        all_masks = []

        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            lab_values = batch['lab_values'].clone().requires_grad_(True)
            batch['lab_values'] = lab_values

            output = self.model(batch)
            if output.get('head_type') == 'discrete' and self.explain_target in ('risk_1y', 'risk_2y'):
                target = output[self.explain_target]
            else:
                target = output['log_hazard']

            self.model.zero_grad()
            target.sum().backward()

            grads = lab_values.grad.cpu().numpy()
            all_grads.append(grads)

            # Collect masks for filtering
            if mask_filter and 'lab_mask' in batch:
                all_masks.append(batch['lab_mask'].detach().cpu().numpy())

        all_grads = np.concatenate(all_grads, axis=0)  # [N, T, L]

        if mask_filter and all_masks:
            all_masks = np.concatenate(all_masks, axis=0)  # [N, T, L]
            # Only count observed positions
            masked_grads = all_grads * all_masks
            sum_grads = masked_grads.sum(axis=0)  # [T, L]
            sum_mask = all_masks.sum(axis=0).clip(min=1)  # [T, L]
            attribution = sum_grads / sum_mask
        else:
            attribution = all_grads.mean(axis=0)  # [T, L]

        if not return_signed:
            attribution = np.abs(attribution)

        if aggregate_time:
            return attribution.mean(axis=0)
        return attribution

    def compute_lab_attribution_detailed(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        """
 Compute detailed attribution for lab values AND missingness features.

 Returns dict with keys:
 - 'values_signed': Signed gradients for lab values [T, L]
 - 'values_abs': Absolute gradients for lab values [T, L]
 - 'mask_signed': Signed gradients for lab_mask (if computed) [T, L]
 - 'tslo_signed': Signed gradients for TSLO features (if present) [T, L]
 - 'density_signed': Signed gradients for density features (if present) [T]
 - 'observation_counts': Number of observations per [T, L] position
 """
        self.model.eval()

        results = {
            'values_signed': [],
            'values_abs': [],
            'mask_signed': [],
            'tslo_signed': [],
            'density_signed': [],
            'observation_counts': []
        }

        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Store original mask before modification
            original_lab_mask = None
            if 'lab_mask' in batch:
                original_lab_mask = batch['lab_mask'].detach().clone()

            # Enable gradients for all relevant inputs
            lab_values = batch['lab_values'].clone().requires_grad_(True)
            batch['lab_values'] = lab_values

            lab_mask = None
            if 'lab_mask' in batch:
                lab_mask = batch['lab_mask'].clone().float().requires_grad_(True)
                batch['lab_mask'] = lab_mask

            lab_tslo = None
            if 'lab_tslo' in batch and batch['lab_tslo'] is not None:
                lab_tslo = batch['lab_tslo'].clone().requires_grad_(True)
                batch['lab_tslo'] = lab_tslo

            lab_density = None
            if 'lab_density' in batch and batch['lab_density'] is not None:
                lab_density = batch['lab_density'].clone().requires_grad_(True)
                batch['lab_density'] = lab_density

            output = self.model(batch)
            if output.get('head_type') == 'discrete' and self.explain_target in ('risk_1y', 'risk_2y'):
                target = output[self.explain_target]
            else:
                target = output['log_hazard']

            self.model.zero_grad()
            target.sum().backward()

            # Collect gradients
            results['values_signed'].append(lab_values.grad.cpu().numpy())
            results['values_abs'].append(np.abs(lab_values.grad.cpu().numpy()))

            if lab_mask is not None and lab_mask.grad is not None:
                results['mask_signed'].append(lab_mask.grad.cpu().numpy())

            if lab_tslo is not None and lab_tslo.grad is not None:
                results['tslo_signed'].append(lab_tslo.grad.cpu().numpy())

            if lab_density is not None and lab_density.grad is not None:
                results['density_signed'].append(lab_density.grad.cpu().numpy())

            # Track observation counts using original mask
            if original_lab_mask is not None:
                results['observation_counts'].append(
                    (original_lab_mask > 0).float().cpu().numpy()
                )

        # Aggregate results
        final_results = {}

        for key in ['values_signed', 'values_abs', 'mask_signed', 'tslo_signed']:
            if results[key]:
                all_grads = np.concatenate(results[key], axis=0)
                final_results[key] = all_grads.mean(axis=0)

        if results['density_signed']:
            all_density_grads = np.concatenate(results['density_signed'], axis=0)
            final_results['density_signed'] = all_density_grads.mean(axis=0)

        if results['observation_counts']:
            counts = np.concatenate(results['observation_counts'], axis=0)
            final_results['observation_counts'] = counts.sum(axis=0)

        return final_results

    def compute_drug_attribution(self, loader: DataLoader,
                                 return_signed: bool = True) -> np.ndarray:
        """
 Compute drug treatment effect via per-time-bin counterfactual.

 For each (drug d, time bin t), compare hazard WITH vs WITHOUT the drug
 for patients who actually received it. This isolates the treatment effect
 and avoids indication bias (gradient-based method shows association,
 not causation — treated patients are sicker, so gradient is positive).

 Returns:
     (T, D) array where negative = protective (drug reduces hazard).
 """
        self.model.eval()

        # First pass: collect all batches and drug usage
        all_batches = []
        for batch in loader:
            batch_dev = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}
            all_batches.append(batch_dev)

        if not all_batches:
            return np.zeros((1, 1))

        # Get dimensions from first batch
        sample_drug = all_batches[0]['drug_usage']
        B0, T, D = sample_drug.shape

        effects = np.zeros((T, D))
        counts = np.zeros((T, D))

        with torch.no_grad():
            for batch_dev in all_batches:
                drug_usage = batch_dev['drug_usage']
                B = drug_usage.shape[0]

                # Baseline hazard
                out_orig = self.model(batch_dev)
                h_orig = out_orig.get('log_hazard', out_orig.get('risk_score'))
                h_orig = h_orig.squeeze(-1).cpu().numpy()  # (B,)

                for d in range(D):
                    for t in range(T):
                        # Find patients who had drug d at time t
                        treated_mask = drug_usage[:, t, d].cpu().numpy() > 0.5
                        n_treated = treated_mask.sum()
                        if n_treated == 0:
                            continue

                        # Remove drug d at time t only
                        original_val = batch_dev['drug_usage'][:, t, d].clone()
                        batch_dev['drug_usage'][:, t, d] = 0.0

                        out_mod = self.model(batch_dev)
                        h_mod = out_mod.get('log_hazard', out_mod.get('risk_score'))
                        h_mod = h_mod.squeeze(-1).cpu().numpy()

                        # Restore
                        batch_dev['drug_usage'][:, t, d] = original_val

                        # Effect = hazard(without drug) - hazard(with drug)
                        # Positive = removing drug INCREASES hazard = drug is protective
                        # Negative = removing drug DECREASES hazard = drug risk-associated
                        delta = (h_mod[treated_mask] - h_orig[treated_mask])
                        effects[t, d] += delta.sum()
                        counts[t, d] += n_treated

        # Average
        mask = counts > 0
        effects[mask] /= counts[mask]
        effects[~mask] = 0.0

        return effects


def drug_counterfactual(model: nn.Module, batch: Dict, drug_idx: int,
                        device: str = 'cuda') -> Dict[str, float]:
    """Compute counterfactual: what if patient never took drug_idx?
    
    Returns treatment_association = h(with drug) - h(without drug).
    Positive = drug associated with higher hazard (expected from indication bias).
    Negative = drug associated with lower hazard (protective signal).
    """
    model.eval()
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}

    with torch.no_grad():
        original_hazard = model(batch)['log_hazard'].cpu().numpy().flatten()

        modified_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
        modified_batch['drug_usage'][:, :, drug_idx] = 0

        modified_hazard = model(modified_batch)['log_hazard'].cpu().numpy().flatten()

    # Convention: h(with drug) - h(without drug)
    # Positive = drug associated with higher hazard (indication bias)
    # Negative = drug associated with lower hazard (protective)
    treatment_assoc = float((original_hazard - modified_hazard).mean())

    return {
        'original_hazard': float(original_hazard.mean()),
        'counterfactual_hazard': float(modified_hazard.mean()),
        'hazard_change': treatment_assoc,  # h(with) - h(without)
    }


def plot_gene_importance_4panel(
    gene_df: pd.DataFrame,
    pixel_attribution: np.ndarray,
    gene_mapper: DeepInsightGeneMapper,
    output_path: str,
    gsea_results: Optional[pd.DataFrame] = None,
    top_k: int = 50,
    figsize: Tuple[int, int] = (16, 14)
):
    """Publication-quality 4-panel gene importance figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    risk_color = '#E63946'
    protect_color = '#2A9D8F'

    # === Panel A: Top genes bar chart ===
    ax = axes[0, 0]
    top_genes = gene_df.head(top_k).copy().iloc[::-1]
    colors = [risk_color if x > 0 else protect_color for x in top_genes['importance']]
    ax.barh(range(len(top_genes)), top_genes['importance'], color=colors, edgecolor='none')
    ax.set_yticks(range(len(top_genes)))
    ax.set_yticklabels(top_genes['gene'], fontsize=8)
    ax.axvline(0, color='black', linewidth=0.5, linestyle='--')
    ax.set_xlabel('Signed Importance (IG)', fontsize=11)
    ax.set_title('A', fontsize=14, fontweight='bold', loc='left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # === Panel B: Distribution ===
    ax = axes[0, 1]
    all_importance = gene_df['importance'].values
    ax.hist(all_importance, bins=50, color='#457B9D', alpha=0.7, edgecolor='none')
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax.axvline(np.mean(all_importance), color=risk_color, linestyle='-', linewidth=1.5,
               label=f'Mean: {np.mean(all_importance):.2e}')
    ax.axvline(np.median(all_importance), color=protect_color, linestyle='-', linewidth=1.5,
               label=f'Median: {np.median(all_importance):.2e}')
    n_pos = (all_importance > 0).sum()
    n_neg = (all_importance < 0).sum()
    ax.text(0.95, 0.95, f'Positive: {n_pos} ({100*n_pos/len(all_importance):.1f}%)\n'
                        f'Negative: {n_neg} ({100*n_neg/len(all_importance):.1f}%)',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_xlabel('Gene Importance', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('B', fontsize=14, fontweight='bold', loc='left')
    ax.legend(fontsize=8, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # === Panel C: DeepInsight spatial map (viridis + repulsion-based labels) ===
    ax = axes[1, 0]

    # Use coords_array property (returns ndarray) and gene_names property
    coords = gene_mapper.coords_array  # (n_genes, 2) — x, y
    gene_names_list = gene_mapper.gene_names
    if len(coords) == 0 or len(gene_names_list) == 0:
        ax.text(0.5, 0.5, 'Gene coordinate mapping not available',
                ha='center', va='center', transform=ax.transAxes, fontsize=11)
        ax.axis('off')
    else:
        H = int(coords[:, 1].max()) + 2
        W = int(coords[:, 0].max()) + 2

        heat = np.zeros((H, W), dtype=float)
        ig_dict = gene_df.set_index('gene')['abs_importance'].to_dict() if 'abs_importance' in gene_df.columns \
                  else gene_df.set_index('gene')['importance'].abs().to_dict()
        for i, g in enumerate(gene_names_list):
            x, y = int(coords[i, 0]), int(coords[i, 1])
            if 0 <= y < H and 0 <= x < W:
                heat[y, x] = float(ig_dict.get(g, 0.0))
        heat_smooth = gaussian_filter(heat, sigma=2)

        im = ax.imshow(heat_smooth, cmap='viridis', interpolation='nearest', origin='upper')
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('IG magnitude', fontsize=9)

        # --- Annotate top ±8 genes with iterative repulsion placement ---
        top_risk = gene_df[gene_df['importance'] > 0].head(8)
        top_protect = gene_df[gene_df['importance'] < 0].head(8)
        name_to_idx = {g: i for i, g in enumerate(gene_names_list)}

        # Collect all gene annotation targets first
        ann_list = []  # [(gx, gy, gname, color, marker)]
        for df_sub, color, marker in [(top_risk, '#D32F2F', '^'),
                                       (top_protect, '#1976D2', 'v')]:
            for _, row in df_sub.iterrows():
                gname = str(row['gene'])
                if gname not in name_to_idx:
                    continue
                idx = name_to_idx[gname]
                gx, gy = float(coords[idx, 0]), float(coords[idx, 1])
                ann_list.append((gx, gy, gname, color, marker))

        # Initialize label positions near their scatter points with small radial offsets
        n_ann = len(ann_list)
        label_w = 14.0  # approximate label half-width in data coords
        label_h = 6.0   # approximate label half-height in data coords
        label_pos = []   # (lx, ly) for each label
        for i, (gx, gy, gname, _, _) in enumerate(ann_list):
            # Default offset: radiate outward from center
            cx, cy = W / 2, H / 2
            dx = gx - cx
            dy = gy - cy
            norm = max((dx**2 + dy**2)**0.5, 1e-6)
            # Place label 22 data units outward from the gene point
            r = 22.0
            lx = gx + dx / norm * r
            ly = gy + dy / norm * r
            # Clamp inside plot bounds
            lx = max(label_w + 2, min(lx, W - label_w - 2))
            ly = max(label_h + 2, min(ly, H - label_h - 2))
            label_pos.append([lx, ly])

        # Iterative repulsion to avoid label-label overlaps
        for iteration in range(120):
            moved = False
            for i in range(n_ann):
                fx, fy = 0.0, 0.0
                gx_i, gy_i = ann_list[i][0], ann_list[i][1]
                lx_i, ly_i = label_pos[i]
                # Repulsion from other labels
                for j in range(n_ann):
                    if i == j:
                        continue
                    dx = lx_i - label_pos[j][0]
                    dy = ly_i - label_pos[j][1]
                    dist = max((dx**2 + dy**2)**0.5, 0.5)
                    # Check overlap (box collision)
                    overlap_x = max(0, 2 * label_w - abs(dx))
                    overlap_y = max(0, 2 * label_h - abs(dy))
                    if overlap_x > 0 and overlap_y > 0:
                        force = 1.5 * (overlap_x + overlap_y) / dist
                        fx += dx / dist * force
                        fy += dy / dist * force
                # Weak spring back to scatter point (keep close)
                spring = 0.03
                fx += (gx_i - lx_i) * spring
                fy += (gy_i - ly_i) * spring
                # Apply force
                if abs(fx) > 0.3 or abs(fy) > 0.3:
                    label_pos[i][0] += max(-6, min(6, fx * 0.5))
                    label_pos[i][1] += max(-6, min(6, fy * 0.5))
                    # Clamp
                    label_pos[i][0] = max(label_w + 2, min(label_pos[i][0], W - label_w - 2))
                    label_pos[i][1] = max(label_h + 2, min(label_pos[i][1], H - label_h - 2))
                    moved = True
            if not moved:
                break

        # Draw scatter markers and labels
        for i, (gx, gy, gname, color, marker) in enumerate(ann_list):
            ax.scatter(gx, gy, s=45, color=color, marker=marker,
                      edgecolors='white', linewidths=0.8, zorder=5)
            lx, ly = label_pos[i]
            ax.annotate(
                gname, xy=(gx, gy), xytext=(lx, ly),
                textcoords='data', fontsize=6, color='black',
                ha='center', va='center', zorder=6,
                bbox=dict(facecolor='white', alpha=0.88, edgecolor='gray',
                          linewidth=0.3, pad=1.0, boxstyle='round,pad=0.15'),
                arrowprops=dict(arrowstyle='-', color='gray', lw=0.4, alpha=0.5,
                                shrinkA=0, shrinkB=3, connectionstyle='arc3,rad=0.0'),
            )

        ax.set_xlim(-5, W + 5)
        ax.set_ylim(H + 5, -5)
        ax.set_xlabel('X (pixel)', fontsize=11)
        ax.set_ylabel('Y (pixel)', fontsize=11)
        legend_c = [
            Line2D([0], [0], marker='^', color='w', markerfacecolor='#D32F2F',
                   markeredgecolor='white', markersize=9, label='Risk (IG > 0)'),
            Line2D([0], [0], marker='v', color='w', markerfacecolor='#1976D2',
                   markeredgecolor='white', markersize=9, label='Protective (IG < 0)')
        ]
        ax.legend(handles=legend_c, loc='upper right', fontsize=8, framealpha=0.9)

    ax.set_title('C', fontsize=14, fontweight='bold', loc='left')

    # === Panel D: Pathway enrichment (Hallmark GSEA, full names) ===
    ax = axes[1, 1]
    _has_nes = False
    if gsea_results is not None and len(gsea_results) > 0:
        gsea_plot = gsea_results.copy()
        nes_col = None
        for candidate in ['nes', 'NES', 'es', 'ES']:
            if candidate in gsea_plot.columns:
                nes_col = candidate
                break
        if nes_col is not None and nes_col != 'nes':
            gsea_plot['nes'] = gsea_plot[nes_col]
        _has_nes = nes_col is not None and gsea_plot['nes'].notna().any()

    if _has_nes:
        gsea_plot = gsea_plot.reindex(gsea_plot['nes'].abs().sort_values(ascending=False).index).head(20)

        neg_df = gsea_plot[gsea_plot['nes'] < 0].sort_values('nes', ascending=True)
        pos_df = gsea_plot[gsea_plot['nes'] > 0].sort_values('nes', ascending=False)
        gsea_plot = pd.concat([pos_df, neg_df])

        colors = [risk_color if x > 0 else protect_color for x in gsea_plot['nes']]

        def clean_pathway(name):
            name = str(name).replace('_', ' ')
            for prefix in ['HALLMARK ', 'KEGG ', 'REACTOME ', 'GO ', 'PID ']:
                name = name.replace(prefix, '')
            name = re.sub(r'\s*R-HSA-\d+$', '', name, flags=re.IGNORECASE)
            return name.title()

        if 'Term' in gsea_plot.columns:
            pathway_names = [clean_pathway(t) for t in gsea_plot['Term']]
        else:
            pathway_names = [clean_pathway(t) for t in gsea_plot.index]

        y_pos = range(len(gsea_plot))
        ax.barh(y_pos, gsea_plot['nes'].values, color=colors, edgecolor='none', height=0.7)

        for i, n in enumerate(gsea_plot['nes'].values):
            if n >= 0:
                ax.text(n + 0.03, i, f'{n:.2f}', va='center', ha='left',
                        fontsize=6, color='#444444')
            else:
                ax.text(n + 0.05, i, f'{n:.2f}', va='center', ha='left',
                        fontsize=6, color='#333333')

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(pathway_names, fontsize=7.5)
        ax.axvline(0, color='black', linewidth=0.5)
        ax.set_xlabel('Normalized Enrichment Score (NES)', fontsize=10)
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, 'GSEA not available', ha='center', va='center',
               transform=ax.transAxes, fontsize=11)
        ax.axis('off')

    ax.set_title('D', fontsize=14, fontweight='bold', loc='left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def lab_counterfactual_20_80(model, loader, cfg, device: str = 'cuda') -> Dict[str, float]:
    """
    Baseline counterfactual: for each lab, set FIRST OBSERVED time bin to 
    20th/80th percentile, keeping later time bins unchanged.
    
    This avoids the pitfall of setting ALL time bins to a constant, which 
    destroys temporal trajectory information that the model relies on.
    
    Effect = mean_hazard(baseline=80th) - mean_hazard(baseline=20th).
    Positive => risk factor, Negative => protective.
    """
    import torch

    model.eval()

    # First pass: collect observed lab values and find first-observed time index
    all_lab_values = []   # list of (N, L) arrays
    all_lab_masks = []
    all_batches = []
    for batch in loader:
        batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
        all_batches.append(batch_dev)
        # lab_values shape: (B, T, L) or (B, L)
        lab_vals = batch_dev.get('lab_values', batch_dev.get('labs', None))
        lab_mask = batch_dev.get('lab_mask', None)
        if lab_vals is not None:
            lv = lab_vals.detach().cpu().numpy()
            if lv.ndim == 3:
                # (B, T, L) -> flatten to (B*T, L)
                lv = lv.reshape(-1, lv.shape[-1])
                if lab_mask is not None:
                    lm = lab_mask.detach().cpu().numpy().reshape(-1, lab_mask.shape[-1])
                else:
                    lm = np.ones_like(lv)
            else:
                lm = lab_mask.detach().cpu().numpy() if lab_mask is not None else np.ones_like(lv)
            all_lab_values.append(lv)
            all_lab_masks.append(lm)

    if not all_lab_values:
        return {}

    all_vals = np.concatenate(all_lab_values, axis=0)   # (N_total, L)
    all_masks = np.concatenate(all_lab_masks, axis=0)

    n_labs = all_vals.shape[-1]
    lab_names = cfg.LAB_NAMES if hasattr(cfg, 'LAB_NAMES') else [f'Lab_{i}' for i in range(n_labs)]

    # Compute 20th and 80th percentile for each lab (using observed values only)
    p20 = np.zeros(n_labs)
    p80 = np.zeros(n_labs)
    for i in range(n_labs):
        observed = all_vals[:, i][all_masks[:, i] > 0.5]
        if len(observed) > 0:
            p20[i] = np.percentile(observed, 20)
            p80[i] = np.percentile(observed, 80)
        else:
            p20[i] = 0.0
            p80[i] = 0.0

    # Helper: find first observed time bin for each patient×lab
    def _find_first_observed(mask_tensor, lab_idx):
        """Returns per-sample index of first time bin where lab is observed.
        Returns -1 if never observed. mask_tensor shape: (B, T, L)."""
        if mask_tensor.ndim == 2:
            # Static: no time dimension, treat as single time step
            return torch.zeros(mask_tensor.shape[0], dtype=torch.long, device=mask_tensor.device)
        lab_mask_col = mask_tensor[:, :, lab_idx]  # (B, T)
        # For each sample, find first t where mask > 0
        # If never observed, return -1
        observed = lab_mask_col > 0.5
        # Use argmax on bool tensor — returns first True index, or 0 if all False
        first_t = observed.float().argmax(dim=1)  # (B,)
        never_observed = ~observed.any(dim=1)
        first_t[never_observed] = -1
        return first_t

    # For each lab: set BASELINE (first observed) to p20/p80 → measure hazard
    effects = {}
    with torch.no_grad():
        for lab_idx in range(n_labs):
            hazards_20 = []
            hazards_80 = []
            for batch_dev in all_batches:
                lab_key = 'lab_values' if 'lab_values' in batch_dev else 'labs'
                mask_key = 'lab_mask'
                original_labs = batch_dev[lab_key].clone()
                original_mask = batch_dev[mask_key].clone() if mask_key in batch_dev else None
                original_tslo = batch_dev['lab_tslo'].clone() if 'lab_tslo' in batch_dev else None

                lab_tensor = batch_dev[lab_key]
                mask_tensor = batch_dev[mask_key] if mask_key in batch_dev else None
                B = lab_tensor.shape[0]
                is_temporal = lab_tensor.ndim == 3

                if is_temporal:
                    first_t = _find_first_observed(mask_tensor, lab_idx)
                else:
                    first_t = torch.zeros(B, dtype=torch.long, device=lab_tensor.device)

                def _set_baseline(value):
                    """Set only the first-observed time bin to counterfactual value."""
                    for b in range(B):
                        t_idx = first_t[b].item()
                        if t_idx < 0:
                            # Never observed → set t=0 and mark as observed
                            t_idx = 0
                        if is_temporal:
                            batch_dev[lab_key][b, t_idx, lab_idx] = value
                            if mask_tensor is not None:
                                batch_dev[mask_key][b, t_idx, lab_idx] = 1.0
                            if 'lab_tslo' in batch_dev:
                                batch_dev['lab_tslo'][b, t_idx, lab_idx] = 0.0
                        else:
                            batch_dev[lab_key][b, lab_idx] = value
                            if mask_tensor is not None:
                                batch_dev[mask_key][b, lab_idx] = 1.0

                def _restore():
                    batch_dev[lab_key][:] = original_labs
                    if original_mask is not None and mask_key in batch_dev:
                        batch_dev[mask_key][:] = original_mask
                    if original_tslo is not None and 'lab_tslo' in batch_dev:
                        batch_dev['lab_tslo'][:] = original_tslo

                # 20th percentile
                _set_baseline(p20[lab_idx])
                out_20 = model(batch_dev)
                h20 = out_20.get('log_hazard', out_20.get('risk_score', None))
                if h20 is None:
                    raise KeyError(f"No 'log_hazard'/'risk_score' in output. Keys: {list(out_20.keys())}")
                hazards_20.append(h20.squeeze(-1).cpu().numpy())

                # 80th percentile
                _restore()  # restore before setting p80
                _set_baseline(p80[lab_idx])
                out_80 = model(batch_dev)
                h80 = out_80.get('log_hazard', out_80.get('risk_score', None))
                hazards_80.append(h80.squeeze(-1).cpu().numpy())

                _restore()

            mean_h20 = np.concatenate(hazards_20).mean()
            mean_h80 = np.concatenate(hazards_80).mean()
            effects[lab_names[lab_idx]] = float(mean_h80 - mean_h20)

    return effects




def plot_lab_temporal_attribution(lab_attribution_signed: np.ndarray,
                                  lab_names: list,
                                  output_path: str,
                                  figsize: Tuple[int, int] = (14, 6)):
    """Lab temporal attribution: signed heatmap (time × lab). Single panel."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    T, L = lab_attribution_signed.shape
    short_names = []
    for name in lab_names[:L]:
        if len(name) > 25:
            name = name.replace('Serum Free Immunoglobulin Light Chain, ', 'FLC ')
        short_names.append(name)

    fig, ax = plt.subplots(figsize=figsize)

    vmax = np.percentile(np.abs(lab_attribution_signed), 95)
    if vmax < 1e-8:
        vmax = 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    data = lab_attribution_signed.T  # (L, T)
    mean_effects = data.mean(axis=1)  # (L,)

    risk_idx = np.where(mean_effects > 0)[0]
    prot_idx = np.where(mean_effects <= 0)[0]
    risk_sorted = risk_idx[np.argsort(-np.abs(mean_effects[risk_idx]))]
    prot_sorted = prot_idx[np.argsort(np.abs(mean_effects[prot_idx]))]
    sort_idx = np.concatenate([risk_sorted, prot_sorted])

    data_sorted = data[sort_idx]
    names_sorted = [short_names[i] for i in sort_idx]

    im = ax.imshow(data_sorted, aspect='auto', cmap='RdBu_r', norm=norm,
                    interpolation='nearest')
    ax.set_xlabel('Time Bin (months)', fontsize=11)
    ax.set_yticks(range(L))
    ax.set_yticklabels(names_sorted, fontsize=10)
    ax.set_xticks(range(T))
    ax.set_xticklabels(range(1, T + 1), fontsize=9)

    for i in range(data_sorted.shape[0]):
        for j in range(data_sorted.shape[1]):
            val = data_sorted[i, j]
            if abs(val) > vmax * 0.5:
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       fontsize=6, color='white' if abs(val) > vmax * 0.7 else 'black')

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label('Signed gradient', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_image_attribution_grid_grouped(model, loader, device, gene_mapper,
                                        output_path: str, n_samples: int = 32,
                                        explain_target: str = 'log_hazard',
                                        top_k_genes: int = 5):
    """DeepInsight attribution: 3 panels — Low-risk, High-risk, Difference.

    A/B show group-averaged IG heatmaps (no gene labels).
    C shows High − Low difference with top genes annotated as
    Increased / Decreased in High-Risk.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter
    import matplotlib.gridspec as gridspec

    ig_computer = IntegratedGradientsImage(model, device, n_steps=30,
                                            explain_target=explain_target)

    all_igs = []
    all_risk1y = []

    model.eval()
    for batch in loader:
        ig = ig_computer.compute_ig(batch, channel=0)
        all_igs.append(ig)

        batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
        with torch.no_grad():
            output = model(batch_dev)
            r1y = output.get('risk_1y', None)
            if r1y is not None:
                all_risk1y.append(r1y.cpu().numpy().flatten())
            elif output.get('survival_1y', None) is not None:
                s1y = output['survival_1y'].cpu().numpy().flatten()
                all_risk1y.append(1.0 - s1y)
            else:
                rs = output.get('risk_score', output.get('log_hazard'))
                all_risk1y.append(rs.cpu().numpy().flatten())

        if sum(x.shape[0] for x in all_igs) >= n_samples:
            break

    all_igs = np.concatenate(all_igs, axis=0)[:n_samples]
    all_risk1y = np.concatenate(all_risk1y)[:n_samples]

    # Stratify by median
    median_risk = np.median(all_risk1y)
    low_mask = all_risk1y <= median_risk
    high_mask = all_risk1y > median_risk

    low_avg = all_igs[low_mask].mean(axis=0)
    high_avg = all_igs[high_mask].mean(axis=0)
    diff_map = high_avg - low_avg

    low_smooth = gaussian_filter(low_avg, sigma=1.5)
    high_smooth = gaussian_filter(high_avg, sigma=1.5)
    diff_smooth = gaussian_filter(diff_map, sigma=1.5)

    # ---- Layout: 3 panels + 2 colorbars ----
    fig = plt.figure(figsize=(24, 7))
    gs = gridspec.GridSpec(1, 6, width_ratios=[1, 0.04, 1, 0.04, 1, 0.04],
                           wspace=0.08)
    ax_low  = fig.add_subplot(gs[0])
    ax_cb1  = fig.add_subplot(gs[1])
    ax_high = fig.add_subplot(gs[2])
    ax_cb2  = fig.add_subplot(gs[3])
    ax_diff = fig.add_subplot(gs[4])
    ax_cb3  = fig.add_subplot(gs[5])

    # Shared scale for A & B
    cmap_ab = LinearSegmentedColormap.from_list(
        'ig', ['#2A9D8F', '#FFFFFF', '#E63946'], N=256)
    vmax_ab = max(np.percentile(np.abs(low_smooth), 98),
                  np.percentile(np.abs(high_smooth), 98))
    if vmax_ab < 1e-8:
        vmax_ab = 1.0

    # Panel A
    im_a = ax_low.imshow(low_smooth, cmap=cmap_ab, vmin=-vmax_ab, vmax=vmax_ab)
    ax_low.set_title('A. Low-Risk Group', fontsize=11, fontweight='bold', loc='left')
    ax_low.axis('off')
    fig.colorbar(im_a, cax=ax_cb1)

    # Panel B
    im_b = ax_high.imshow(high_smooth, cmap=cmap_ab, vmin=-vmax_ab, vmax=vmax_ab)
    ax_high.set_title('B. High-Risk Group', fontsize=11, fontweight='bold', loc='left')
    ax_high.axis('off')
    cb2 = fig.colorbar(im_b, cax=ax_cb2)
    cb2.set_label('Mean IG', fontsize=9)

    # Panel C: difference (High − Low)
    diff_vmax = np.percentile(np.abs(diff_smooth), 98)
    if diff_vmax < 1e-8:
        diff_vmax = 1.0
    norm_diff = TwoSlopeNorm(vmin=-diff_vmax, vcenter=0, vmax=diff_vmax)
    im_c = ax_diff.imshow(diff_smooth, cmap='RdBu_r', norm=norm_diff)
    ax_diff.set_title('C. Difference (High − Low)', fontsize=11,
                       fontweight='bold', loc='left')
    ax_diff.axis('off')
    cb3 = fig.colorbar(im_c, cax=ax_cb3)
    cb3.set_label('Δ Mean IG', fontsize=9)

    # ---- Annotate genes on Panel C only ----
    coords = gene_mapper.coords_array
    gene_names_list = gene_mapper.gene_names
    has_genes = len(coords) > 0 and len(gene_names_list) > 0

    if has_genes:
        H, W = diff_smooth.shape
        gene_mapper._ensure_coords_df(H, W)
        gene_df = gene_mapper.map_to_genes(diff_smooth, radius=2, aggregation='mean')

        if len(gene_df) > 0:
            color_inc = '#D32F2F'   # red — increased in high-risk
            color_dec = '#1976D2'   # blue — decreased in high-risk

            inc_genes = gene_df[gene_df['importance'] > 0].head(top_k_genes)
            dec_genes = gene_df[gene_df['importance'] < 0].head(top_k_genes)
            selected = pd.concat([inc_genes, dec_genes])

            # Build annotation list
            ann = []
            for _, row in selected.iterrows():
                gx, gy = float(row['x']), float(row['y'])
                imp = row['importance']
                color = color_inc if imp > 0 else color_dec
                marker = '^' if imp > 0 else 'v'
                ann.append((gx, gy, str(row['gene']), color, marker))

            n_ann = len(ann)
            if n_ann > 0:
                # ---- Repulsion-based label placement ----
                label_hw = 20.0   # half-width of label bbox in data coords
                label_hh = 9.0    # half-height
                cx, cy = W / 2, H / 2
                label_pos = []
                for gx, gy, _, _, _ in ann:
                    dx = gx - cx
                    dy = gy - cy
                    norm = max((dx**2 + dy**2)**0.5, 1e-6)
                    r = 35.0
                    lx = gx + dx / norm * r
                    ly = gy + dy / norm * r
                    lx = max(label_hw + 3, min(lx, W - label_hw - 3))
                    ly = max(label_hh + 3, min(ly, H - label_hh - 3))
                    label_pos.append([lx, ly])

                # Also treat scatter points as fixed obstacles
                scatter_hw = 6.0
                scatter_hh = 6.0

                for _iter in range(200):
                    moved = False
                    for i in range(n_ann):
                        fx, fy = 0.0, 0.0
                        gx_i, gy_i = ann[i][0], ann[i][1]
                        lx_i, ly_i = label_pos[i]

                        # Repel from other labels
                        for j in range(n_ann):
                            if i == j:
                                continue
                            ddx = lx_i - label_pos[j][0]
                            ddy = ly_i - label_pos[j][1]
                            dist = max((ddx**2 + ddy**2)**0.5, 0.5)
                            ox = max(0, 2 * label_hw - abs(ddx))
                            oy = max(0, 2 * label_hh - abs(ddy))
                            if ox > 0 and oy > 0:
                                force = 2.0 * (ox + oy) / dist
                                fx += ddx / dist * force
                                fy += ddy / dist * force

                        # Repel from ALL scatter points (not just own)
                        for j in range(n_ann):
                            sx, sy = ann[j][0], ann[j][1]
                            ddx = lx_i - sx
                            ddy = ly_i - sy
                            dist = max((ddx**2 + ddy**2)**0.5, 0.5)
                            ox = max(0, label_hw + scatter_hw - abs(ddx))
                            oy = max(0, label_hh + scatter_hh - abs(ddy))
                            if ox > 0 and oy > 0:
                                force = 1.8 * (ox + oy) / dist
                                fx += ddx / dist * force
                                fy += ddy / dist * force

                        # Weak spring back to gene point
                        fx += (gx_i - lx_i) * 0.015
                        fy += (gy_i - ly_i) * 0.015

                        if abs(fx) > 0.2 or abs(fy) > 0.2:
                            label_pos[i][0] += max(-5, min(5, fx * 0.4))
                            label_pos[i][1] += max(-5, min(5, fy * 0.4))
                            label_pos[i][0] = max(label_hw + 3,
                                                   min(label_pos[i][0], W - label_hw - 3))
                            label_pos[i][1] = max(label_hh + 3,
                                                   min(label_pos[i][1], H - label_hh - 3))
                            moved = True
                    if not moved:
                        break

                # Draw
                for i, (gx, gy, gname, color, marker) in enumerate(ann):
                    ax_diff.scatter(gx, gy, s=55, color=color, marker=marker,
                                   edgecolors='white', linewidths=1.0, zorder=5)
                    lx, ly = label_pos[i]
                    ax_diff.annotate(
                        gname, xy=(gx, gy), xytext=(lx, ly),
                        textcoords='data', fontsize=7.5, color='black',
                        ha='center', va='center', zorder=6,
                        bbox=dict(facecolor='white', alpha=0.92, edgecolor='gray',
                                  linewidth=0.4, pad=1.2, boxstyle='round,pad=0.2'),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=0.5,
                                        shrinkA=0, shrinkB=5),
                    )

            # Legend on Panel C
            legend_elements = [
                Line2D([0], [0], marker='^', color='w', markerfacecolor=color_inc,
                       markeredgecolor='white', markersize=9,
                       label='Increased in High-Risk'),
                Line2D([0], [0], marker='v', color='w', markerfacecolor=color_dec,
                       markeredgecolor='white', markersize=9,
                       label='Decreased in High-Risk'),
            ]
            ax_diff.legend(handles=legend_elements, loc='lower right', fontsize=8,
                           framealpha=0.9, edgecolor='gray')

    fig.suptitle('Gene-Level Attribution: High-Risk vs Low-Risk',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_drug_treatment_patterns(pattern_data: Dict, drug_names: list,
                                  output_path: str,
                                  figsize: Tuple[int, int] = (28, 6)):
    """Risk-stratified drug usage patterns. 3 panels: Low-risk, High-risk, Δ.

    Panel C uses wider columns and smaller text to avoid overlap.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    import matplotlib.gridspec as gridspec

    low = pattern_data['low_risk']
    high = pattern_data['high_risk']
    diff = pattern_data['diff_high_low']
    T, D = low.shape

    short_names = drug_names[:D]

    # Give Panel C 30 % more width to prevent label overlap
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.50)
    ax_low = fig.add_subplot(gs[0])
    ax_high = fig.add_subplot(gs[1])
    ax_diff = fig.add_subplot(gs[2])

    usage_vmax = max(low.max(), high.max(), 0.01)

    # Tick stride: show every 2nd month when T >= 12 to reduce crowding
    tick_stride = 2 if T >= 12 else max(1, T // 9)

    # Helper: draw usage heatmap
    def _draw_usage(ax, data, title):
        im = ax.imshow(data.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=usage_vmax,
                        interpolation='nearest')
        ax.set_title(title, fontsize=11, fontweight='bold', loc='left')
        ax.set_yticks(range(D))
        ax.set_yticklabels(short_names, fontsize=10)
        ax.set_xticks(range(0, T, tick_stride))
        ax.set_xticklabels([str(i + 1) for i in range(0, T, tick_stride)], fontsize=8)
        ax.set_xlabel('Month', fontsize=10)
        for i in range(D):
            for j in range(T):
                val = data[j, i]
                if val > 0.1:
                    ax.text(j, i, f'{val:.0%}', ha='center', va='center',
                           fontsize=6, color='white' if val > usage_vmax * 0.5 else 'black')
        return im

    im_low = _draw_usage(ax_low,  low,
        f"A. Low-risk (event={pattern_data['event_rate_low']:.0%})")
    im_high = _draw_usage(ax_high, high,
        f"B. High-risk (event={pattern_data['event_rate_high']:.0%})")

    # Shared colorbar between A and B
    fig.colorbar(im_high, ax=[ax_low, ax_high], fraction=0.02, pad=0.03,
                 label='Usage rate', shrink=0.85)

    # Panel C: difference — wider cells, smaller labels
    diff_vmax = np.percentile(np.abs(diff), 95)
    if diff_vmax < 0.01:
        diff_vmax = 0.1
    norm_diff = TwoSlopeNorm(vmin=-diff_vmax, vcenter=0, vmax=diff_vmax)

    im_diff = ax_diff.imshow(diff.T, aspect='auto', cmap='RdBu_r', norm=norm_diff,
                              interpolation='nearest')
    ax_diff.set_title('C. Δ Usage (High − Low)', fontsize=11, fontweight='bold', loc='left')
    ax_diff.set_yticks(range(D))
    ax_diff.set_yticklabels(short_names, fontsize=10)
    ax_diff.set_xticks(range(0, T, tick_stride))
    ax_diff.set_xticklabels([str(i + 1) for i in range(0, T, tick_stride)], fontsize=8)
    ax_diff.set_xlabel('Month', fontsize=10)

    # Only annotate every other cell if T > 12 to prevent overlap
    label_stride = 2 if T > 12 else 1
    for i in range(D):
        for j in range(0, T, label_stride):
            val = diff[j, i]
            if abs(val) > diff_vmax * 0.3:
                ax_diff.text(j, i, f'{val:+.0%}', ha='center', va='center',
                            fontsize=5.5, color='white' if abs(val) > diff_vmax * 0.6 else 'black')

    fig.colorbar(im_diff, ax=ax_diff, fraction=0.03, pad=0.03,
                 label='Δ Usage (High − Low)', shrink=0.85)

    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def run_explainability_analysis(cfg, device: str = 'cuda', n_samples: int = 200,
                                split: str = 'train') -> Dict[str, Any]:
    """Run complete explainability analysis with image IG and gene mapping.

    Args:
        cfg: Config object
        device: Compute device
        n_samples: Number of samples for IG attribution
        split: 'train' or 'val'. Train gives more samples for stable attributions.
               No data leakage concern since explain is inference-only (no parameter updates).
    """
    from .model import create_model
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats, worker_init_fn

    print("\n" + "=" * 80)
    print("EXPLAINABILITY ANALYSIS")
    print("=" * 80)

    results = {}
    explain_dir = cfg.EXPLAIN_DIR
    os.makedirs(explain_dir, exist_ok=True)
    plot_dir = os.path.join(explain_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    # use model factory
    model = create_model(cfg)
    checkpoint = torch.load(cfg.get_best_model_path(), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    lab_stats, age_scaler = load_normalization_stats(cfg)
    dataset = DynamicSurvivalDataset(
        cfg, split=split, fixed_t_month=cfg.MAX_T_MONTHS,
        lab_stats=lab_stats, age_scaler=age_scaler
    )

    indices = list(range(min(n_samples, len(dataset))))
    subset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=cfg.BATCH_SIZE, shuffle=False,
                       num_workers=0, worker_init_fn=worker_init_fn)

    print(f"Analyzing {len(indices)} samples (split={split}) at t={cfg.MAX_T_MONTHS}m")

    # 1. Image Integrated Gradients
    print("\n1. Computing Image Integrated Gradients...")
    # Determine explain target based on head type
    if cfg.is_discrete_head():
        explain_target = getattr(cfg, 'EXPLAIN_TARGET', 'risk_1y')
        if explain_target == 'log_hazard':
            explain_target = 'risk_1y'  # Force horizon-specific for discrete
        print(f"  Discrete head: explaining target='{explain_target}'")
    else:
        explain_target = 'log_hazard'
        print(f"  Cox head: explaining target='log_hazard'")

    ig_computer = IntegratedGradientsImage(model, device, n_steps=50, explain_target=explain_target)
    expr_attr, mut_attr = ig_computer.compute_channel_attribution(loader)

    if expr_attr is not None:
        np.save(os.path.join(explain_dir, 'expr_ig_attribution.npy'), expr_attr)
        results['expr_attribution'] = expr_attr
        print(f"   Expression channel: shape={expr_attr.shape}")

    if mut_attr is not None:
        np.save(os.path.join(explain_dir, 'mut_ig_attribution.npy'), mut_attr)
        results['mut_attribution'] = mut_attr
        print(f"   Mutation channel: shape={mut_attr.shape}")

    signed_expr = ig_computer.compute_signed_attribution(loader, channel=0)
    np.save(os.path.join(explain_dir, 'expr_ig_signed.npy'), signed_expr)
    # 2. Gene Mapping
    print("\n2. Mapping to genes via DeepInsight (ImageTransformer + gene list)...")
    gene_coords_path = getattr(cfg, 'GENE_COORDS_PATH',
                               os.path.join(cfg.DATA_DIR, 'gene_coordinates.csv'))

    # Prefer transformer+gene_names mapping
    # Fallback to coords CSV if those are unavailable.
    gene_mapper = DeepInsightGeneMapper(
        cfg=cfg,
        coords_path=gene_coords_path,
        image_size=int(getattr(cfg, 'IMAGE_SIZE', 224))
    )

    pool_size = int(getattr(cfg, 'GENE_POOL_SIZE', 3))
    radius = max(0, pool_size // 2)
    aggregation = str(getattr(cfg, 'GENE_POOL_AGG', 'mean'))

    gene_df = gene_mapper.map_to_genes(signed_expr, radius=radius, aggregation=aggregation)

    if len(gene_df) > 0:
        gene_df.to_csv(os.path.join(explain_dir, 'gene_importance.csv'), index=False)

        # Signed score file (for pathway direction: risk vs protective)
        signed_df = gene_df[['gene', 'importance', 'x', 'y']].copy()
        signed_df.rename(columns={'importance': 'signed_score'}, inplace=True)
        signed_df.to_csv(os.path.join(explain_dir, 'gene_importance_signed.csv'), index=False)

        # Abs score file (for stable importance ranking)
        abs_df = gene_df[['gene', 'abs_importance', 'x', 'y']].copy()
        abs_df.rename(columns={'abs_importance': 'abs_score'}, inplace=True)
        abs_df.to_csv(os.path.join(explain_dir, 'gene_importance_abs.csv'), index=False)

        results['gene_importance'] = gene_df

        top_risk = gene_df[gene_df['importance'] > 0].head(10)
        top_protect = gene_df[gene_df['importance'] < 0].head(10)

        print(f"   Total genes mapped: {len(gene_df)}")
        print(f"   Top risk genes: {top_risk['gene'].tolist()[:5]}")
        print(f"   Top protective genes: {top_protect['gene'].tolist()[:5]}")
    else:
        print(" Gene mapping unavailable, skipping gene mapping")

    # 3. Lab attribution ( Enhanced with signed gradients and mask filtering)
    print("\n3. Computing lab attribution (time-aware, enhanced)...")
    lab_attr = TimeAwareGradientAttribution(model, device, explain_target=explain_target)

    # 3a. Compute signed attribution with mask filtering (new default)
    lab_attribution_signed = lab_attr.compute_lab_attribution(
        loader, return_signed=True, mask_filter=True
    )
    np.save(os.path.join(explain_dir, 'lab_attribution_signed.npy'), lab_attribution_signed)
    results['lab_attribution_signed'] = lab_attribution_signed
    print(f"   Signed attribution shape: {lab_attribution_signed.shape}")

    # 3b. Also compute detailed attribution including missingness features
    print(" Computing detailed attribution (values, mask, TSLO, density)...")
    detailed_attr = lab_attr.compute_lab_attribution_detailed(loader)

    for key, arr in detailed_attr.items():
        if arr is not None and isinstance(arr, np.ndarray):
            np.save(os.path.join(explain_dir, f'lab_attribution_{key}.npy'), arr)
            print(f"     {key}: shape={arr.shape}")
    results['lab_attribution_detailed'] = detailed_attr

    # Also save absolute-value version
    lab_attribution = np.abs(lab_attribution_signed)
    np.save(os.path.join(explain_dir, 'lab_attribution_heatmap.npy'), lab_attribution)
    results['lab_attribution'] = lab_attribution

    # 3d. PRIMARY: Gradient-based lab direction (time-aggregated signed gradient)
    print("   Computing gradient-based lab directions (primary)...")
    grad_effects = {}
    for i, name in enumerate(cfg.LAB_NAMES):
        if i < lab_attribution_signed.shape[1]:
            grad_effects[name] = float(lab_attribution_signed[:, i].mean())
        else:
            grad_effects[name] = 0.0

    grad_effects_df = pd.DataFrame([
        {'lab': name, 'grad_effect': grad_effects.get(name, 0),
         'abs_effect': abs(grad_effects.get(name, 0)),
         'direction': 'risk' if grad_effects.get(name, 0) > 0 else 'protective'}
        for name in cfg.LAB_NAMES
    ]).sort_values('abs_effect', ascending=False)
    grad_effects_df.to_csv(os.path.join(explain_dir, 'lab_gradient_direction.csv'), index=False)
    results['lab_gradient_direction'] = grad_effects_df

    print(f"\n   [Gradient] Top Risk Labs: {grad_effects_df[grad_effects_df['direction']=='risk'].head(3)['lab'].tolist()}")
    print(f"   [Gradient] Top Protective Labs: {grad_effects_df[grad_effects_df['direction']=='protective'].head(3)['lab'].tolist()}")

    # 3e. SUPPLEMENTARY: Baseline counterfactual (CSV only, no bar plot)
    # Note: counterfactual directions may be misleading for temporal models due to
    # trajectory destruction and FLC/M-protein collinearity. Use gradient (3d) as primary.
    print("   Computing baseline counterfactual lab effects (supplementary, CSV only)...")
    lab_effects = lab_counterfactual_20_80(model, loader, cfg, device=device)

    lab_effects_df = pd.DataFrame([
        {'lab': name, 'effect': lab_effects.get(name, 0),
         'abs_effect': abs(lab_effects.get(name, 0)),
         'direction': 'risk' if lab_effects.get(name, 0) > 0 else 'protective'}
        for name in cfg.LAB_NAMES
    ]).sort_values('abs_effect', ascending=False)
    lab_effects_df.to_csv(os.path.join(explain_dir, 'lab_effects_counterfactual.csv'), index=False)
    results['lab_effects'] = lab_effects_df

    print(f"   [Counterfactual] Top Risk: {lab_effects_df[lab_effects_df['direction']=='risk'].head(3)['lab'].tolist()}")
    print(f"   [Counterfactual] Top Protective: {lab_effects_df[lab_effects_df['direction']=='protective'].head(3)['lab'].tolist()}")

    # 4. Drug Treatment Pattern Analysis
    # Drug explain via counterfactual is invalid due to indication bias
    # (sicker patients receive more treatment → drug_usage correlates with high hazard).
    # Instead, we show DESCRIPTIVE treatment patterns: what drug usage looks like
    # in high-risk vs low-risk patients as classified by the model.
    print("\n4. Drug treatment pattern analysis (risk-stratified)...")

    # Collect predicted risk and drug usage for all patients
    all_risks = []
    all_drug_usage = []  # (N, T, D)
    all_events = []
    all_times = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}
            out = model(batch_dev)
            risk = out.get('log_hazard', out.get('risk_score'))
            all_risks.append(risk.squeeze(-1).cpu().numpy())
            all_drug_usage.append(batch_dev['drug_usage'].cpu().numpy())
            all_events.append(batch_dev['os_status'].cpu().numpy())
            all_times.append(batch_dev['os_days'].cpu().numpy())

    all_risks = np.concatenate(all_risks)        # (N,)
    all_drug_usage = np.concatenate(all_drug_usage)  # (N, T, D)
    all_events = np.concatenate(all_events)        # (N,)
    all_times = np.concatenate(all_times)          # (N,)
    T, D = all_drug_usage.shape[1], all_drug_usage.shape[2]

    # Split into risk halves (median split, matching KM stratification)
    median_risk = np.median(all_risks)
    low_mask = all_risks <= median_risk
    high_mask = all_risks > median_risk

    drug_pattern_data = {
        'low_risk': all_drug_usage[low_mask].mean(axis=0),    # (T, D)
        'high_risk': all_drug_usage[high_mask].mean(axis=0),
        'diff_high_low': all_drug_usage[high_mask].mean(axis=0) - all_drug_usage[low_mask].mean(axis=0),
        'n_low': int(low_mask.sum()),
        'n_high': int(high_mask.sum()),
        'event_rate_low': float(all_events[low_mask].mean()),
        'event_rate_high': float(all_events[high_mask].mean()),
    }

    # Save data
    np.save(os.path.join(explain_dir, 'drug_pattern_by_risk.npy'), drug_pattern_data)
    results['drug_pattern'] = drug_pattern_data

    print(f"   Low-risk:  n={drug_pattern_data['n_low']}, event_rate={drug_pattern_data['event_rate_low']:.1%}")
    print(f"   High-risk: n={drug_pattern_data['n_high']}, event_rate={drug_pattern_data['event_rate_high']:.1%}")

    # Plot
    plot_drug_treatment_patterns(
        drug_pattern_data, cfg.DRUG_TYPES,
        os.path.join(plot_dir, 'drug_treatment_patterns.png')
    )

    # Save drug attribution arrays
    # Use the diff (high-low) as a proxy "importance" measure
    drug_attribution_signed = drug_pattern_data['diff_high_low']  # (T, D)
    np.save(os.path.join(explain_dir, 'drug_attribution_signed.npy'), drug_attribution_signed)
    drug_attribution = np.abs(drug_attribution_signed)
    np.save(os.path.join(explain_dir, 'drug_attribution_heatmap.npy'), drug_attribution)
    results['drug_attribution'] = drug_attribution
    results['drug_attribution_signed'] = drug_attribution_signed

    # 5. Supplementary: global counterfactual (CSV only, no plot)
    # Kept for numerical reference but NOT used as primary drug explanation
    print("\n5. Computing global drug counterfactuals (supplementary CSV)...")
    cf_results = []
    _all_batches_cache = []
    for batch in loader:
        batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
        _all_batches_cache.append(batch_dev)

    with torch.no_grad():
        for drug_idx, drug_name in enumerate(cfg.DRUG_TYPES):
            all_h_orig = []
            all_h_mod = []
            for batch_dev in _all_batches_cache:
                out_orig = model(batch_dev)
                h_orig = out_orig.get('log_hazard', out_orig.get('risk_score'))
                all_h_orig.append(h_orig.squeeze(-1).cpu().numpy())
                orig_drug = batch_dev['drug_usage'][:, :, drug_idx].clone()
                batch_dev['drug_usage'][:, :, drug_idx] = 0.0
                out_mod = model(batch_dev)
                h_mod = out_mod.get('log_hazard', out_mod.get('risk_score'))
                all_h_mod.append(h_mod.squeeze(-1).cpu().numpy())
                batch_dev['drug_usage'][:, :, drug_idx] = orig_drug
            h_orig_all = np.concatenate(all_h_orig)
            h_mod_all = np.concatenate(all_h_mod)
            delta = float((h_mod_all - h_orig_all).mean())
            cf_results.append({'drug': drug_name, 'hazard_change': delta})
            print(f"   {drug_name}: Δ(remove) = {delta:+.4f}")

    cf_df = pd.DataFrame(cf_results)
    cf_df.to_csv(os.path.join(explain_dir, 'drug_counterfactual.csv'), index=False)
    results['drug_counterfactual'] = cf_df

    # ===========================================================================
    # Standard Figure Set (5 paper-ready figures)
    # ===========================================================================
    print("\n6. Generating 5 standard explainability figures...")

    if len(gene_df) > 0 and signed_expr is not None:
        try:
            plot_gene_importance_4panel(
                gene_df, signed_expr, gene_mapper,
                output_path=os.path.join(plot_dir, 'gene_importance_4panel.png'),
                gsea_results=None,
            )
        except Exception as e:
            print(f"   [WARN] gene_importance_4panel failed: {e}")

    try:
        plot_image_attribution_grid_grouped(
            model, loader, device, gene_mapper,
            os.path.join(plot_dir, 'image_attribution_grid_grouped.png'),
            n_samples=min(32, len(indices)),
            explain_target=explain_target
        )
    except Exception as e:
        print(f"   [WARN] Image attribution grid (grouped) failed: {e}")

    # Figure 4: Lab temporal attribution (by time bin)
    if 'lab_attribution_signed' in results:
        try:
            plot_lab_temporal_attribution(
                results['lab_attribution_signed'],
                cfg.LAB_NAMES,
                os.path.join(plot_dir, 'lab_temporal_attribution.png')
            )
        except Exception as e:
            print(f"   [WARN] Lab temporal plot failed: {e}")

    # Drug treatment pattern plot (already generated in step 4)

    # For discrete head: also explain risk_2y
    if cfg.is_discrete_head() and explain_target == 'risk_1y':
        print("\n7. Additional 2-year horizon explanation for discrete head...")
        try:
            ig_2y = IntegratedGradientsImage(model, device, n_steps=30, explain_target='risk_2y')
            signed_expr_2y = ig_2y.compute_signed_attribution(loader, channel=0)
            np.save(os.path.join(explain_dir, 'expr_ig_signed_2y.npy'), signed_expr_2y)

            gene_df_2y = gene_mapper.map_to_genes(signed_expr_2y, radius=radius, aggregation=aggregation)
            if len(gene_df_2y) > 0:
                gene_df_2y.to_csv(os.path.join(explain_dir, 'gene_importance_2y.csv'), index=False)
                results['gene_importance_2y'] = gene_df_2y
                print(f"   2y genes: {len(gene_df_2y)} mapped")
        except Exception as e:
            print(f"   [WARN] 2y explanation failed: {e}")

    print(f"\nResults saved to: {explain_dir}")

    return results


def replot_gene_importance_4panel(cfg, explain_dir=None, gsea_path=None, output_path=None):
    """
    Standalone 4-panel replot — call AFTER both explainability AND pathway analysis.

    Fixes execution-order bug where Panel D always showed "Pathway analysis not available"
    because the 4-panel was generated inside run_explainability_analysis (before pathway).

    Usage:
        from mmrf.explain import replot_gene_importance_4panel
        replot_gene_importance_4panel(cfg)
    """
    import pandas as pd

    if explain_dir is None:
        explain_dir = cfg.EXPLAIN_DIR

    plot_dir = os.path.join(explain_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    gene_csv = os.path.join(explain_dir, 'gene_importance.csv')
    signed_npy = os.path.join(explain_dir, 'expr_ig_signed.npy')

    if not os.path.exists(gene_csv):
        print(f"[WARN] No gene_importance.csv found in {explain_dir}")
        return

    gene_df = pd.read_csv(gene_csv)
    signed_expr = np.load(signed_npy) if os.path.exists(signed_npy) else None

    # Load GSEA results from the correct sheet
    if gsea_path is None:
        gsea_path = os.path.join(cfg.RESULTS_DIR, 'pathway_analysis', 'full', 'pathway_results_full.xlsx')

    gsea_results = None
    if os.path.exists(gsea_path):
        try:
            xls = pd.ExcelFile(gsea_path, engine='openpyxl')
            gsea_sheet = None
            for sn in xls.sheet_names:
                if sn.startswith('GSEA_') and 'Hallmark' in sn:
                    gsea_sheet = sn
                    break
            if gsea_sheet is None:
                for sn in xls.sheet_names:
                    if sn.startswith('GSEA_'):
                        gsea_sheet = sn
                        break
            if gsea_sheet is not None:
                gsea_results = pd.read_excel(gsea_path, sheet_name=gsea_sheet, engine='openpyxl')
                # Ensure pathway names are in index for Panel D
                if 'Term' in gsea_results.columns:
                    gsea_results.index = gsea_results['Term'].astype(str)
                print(f"[OK] Loaded pathway results from sheet '{gsea_sheet}': {len(gsea_results)} pathways")
            else:
                print(f"[WARN] No GSEA_* sheet found in {gsea_path}")
        except Exception as e:
            print(f"[WARN] Failed to load GSEA: {e}")
    else:
        print(f"[INFO] No pathway results at {gsea_path} — Panel D will show 'not available'")

    if output_path is None:
        output_path = os.path.join(plot_dir, 'gene_importance_4panel.png')

    try:
        gene_mapper = DeepInsightGeneMapper(cfg)

        plot_gene_importance_4panel(
            gene_df, signed_expr, gene_mapper,
            output_path=output_path,
            gsea_results=gsea_results,
        )
        print(f"[OK] 4-panel replotted → {output_path}")
    except Exception as e:
        print(f"[ERROR] 4-panel replot failed: {e}")
        import traceback; traceback.print_exc()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_t', type=int, default=18)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_samples', type=int, default=100)
    args = parser.parse_args()

    from .config import Config
    cfg = Config(landmark_months=args.max_t, dynamic_mode=True)
    results = run_explainability_analysis(cfg, args.device, args.n_samples)
