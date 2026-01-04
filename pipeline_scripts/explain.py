# -*- coding: utf-8 -*-
"""
Explainability Module - ONE-HOT DRUG ENCODING VERSION

Key changes for one-hot drug encoding:
1. clinical_features is now [age, gender, drug_0, drug_1, drug_2, drug_3, drug_4] = 7 dims
2. Drug counterfactual creates one-hot vectors instead of scalar drug codes
3. Compatible with new dataset.py and config.py with STATIC_CLINICAL_INPUT_DIM = 7

Key features:
1. Drug counterfactual: Enumeration with one-hot encoding (proper categorical handling)
2. Gene attribution: Local pooling (k×k) + aggregated output
3. IG baseline: train_mean mode with unbiased loader
4. Visualization: Uses visualization.py functions with fallbacks
"""

import os
import pickle
from typing import List, Dict, Tuple, Optional
from itertools import combinations
import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import Config
from dataset import create_dataloaders, create_eval_loader
from model import create_model

try:
    from pyDeepInsight import ImageTransformer
    _HAS_PYDEEPINSIGHT = True
except Exception:
    ImageTransformer = None
    _HAS_PYDEEPINSIGHT = False


def _load_best_model(cfg: Config, device: torch.device) -> torch.nn.Module:
    """Load best model checkpoint."""
    model = create_model(cfg).to(device)
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Best model checkpoint not found: {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _load_gene_mapping(cfg: Config) -> Tuple[np.ndarray, List[str]]:
    """Load DeepInsight feature coordinates and gene names."""
    if not os.path.exists(cfg.GENE_NAMES_PATH):
        raise FileNotFoundError(f"GENE_NAMES_PATH not found: {cfg.GENE_NAMES_PATH}")
    genes_df = pd.read_csv(cfg.GENE_NAMES_PATH)
    if "genes" in genes_df.columns:
        gene_names = genes_df["genes"].astype(str).tolist()
    else:
        gene_names = genes_df.iloc[:, 0].astype(str).tolist()
    
    if not _HAS_PYDEEPINSIGHT:
        raise ImportError("pyDeepInsight is not available")
    if not os.path.exists(cfg.IMAGE_TRANSFORMER_PATH):
        raise FileNotFoundError(f"IMAGE_TRANSFORMER_PATH not found")
    
    if not hasattr(ImageTransformer, "coordinate_optimal_assignment"):
        ImageTransformer.coordinate_optimal_assignment = lambda self, *a, **k: None
    
    with open(cfg.IMAGE_TRANSFORMER_PATH, "rb") as f:
        transformer = pickle.load(f)
    
    if hasattr(transformer, "coords") and callable(transformer.coords):
        coords = transformer.coords()
    elif hasattr(transformer, "_coords"):
        coords = transformer._coords
    else:
        raise AttributeError("ImageTransformer does not expose coords")
    
    coords = np.asarray(coords)
    if coords.shape[0] != len(gene_names):
        min_len = min(coords.shape[0], len(gene_names))
        coords = coords[:min_len]
        gene_names = gene_names[:min_len]
    
    return coords, gene_names


def _compute_train_mean_image(train_eval_loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Compute mean image from training set (unbiased loader)."""
    print("  Computing training set mean image...")
    sum_img = None
    count = 0
    
    for batch in train_eval_loader:
        images = batch['image']
        if sum_img is None:
            sum_img = torch.zeros_like(images[0])
        sum_img += images.sum(dim=0).cpu()
        count += images.shape[0]
    
    return (sum_img / count).to(device)


def _validate_coords_orientation(coords: np.ndarray, H: int, W: int) -> str:
    """Auto-detect coords format: 'xy' or 'rc'."""
    xy_inbound = np.sum((coords[:, 0] >= 0) & (coords[:, 0] < W) & 
                        (coords[:, 1] >= 0) & (coords[:, 1] < H))
    rc_inbound = np.sum((coords[:, 0] >= 0) & (coords[:, 0] < H) & 
                        (coords[:, 1] >= 0) & (coords[:, 1] < W))
    
    total = coords.shape[0]
    xy_ratio = xy_inbound / total
    rc_ratio = rc_inbound / total
    
    print(f"  Coords auto-detect: (x,y)={xy_ratio:.1%}, (row,col)={rc_ratio:.1%}")
    
    if abs(xy_ratio - rc_ratio) < 0.05:
        print(f"  [WARN] Ratios too close, set cfg.COORD_FORMAT to override.")
    
    return "xy" if xy_ratio > rc_ratio else "rc"


def _local_pool_attribution(attr: np.ndarray, x: int, y: int, pool_size: int = 3) -> float:
    """Get attribution with local pooling around (x, y)."""
    H, W, C = attr.shape
    half = pool_size // 2
    
    y_start, y_end = max(0, y - half), min(H, y + half + 1)
    x_start, x_end = max(0, x - half), min(W, x + half + 1)
    
    local_region = attr[y_start:y_end, x_start:x_end, :]
    if local_region.size == 0:
        return 0.0
    
    return float(local_region.sum(axis=-1).mean())


# ============================================================================
# Image Attribution (IG)
# ============================================================================

def compute_image_attributions_ig(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    n_samples: Optional[int] = None,
    ig_steps: int = 50,
    baseline_mode: str = "train_mean",
    train_eval_loader: Optional[DataLoader] = None
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Compute image attributions using Integrated Gradients."""
    model.eval()
    
    baseline_img = None
    if baseline_mode == "train_mean" and train_eval_loader is not None:
        baseline_img = _compute_train_mean_image(train_eval_loader, device)
    
    all_attributions = []
    all_patient_ids = []
    all_clinical = []
    
    total = len(dataloader.dataset) if n_samples is None else n_samples
    print(f"Computing IG attributions (baseline={baseline_mode}) for up to {total} samples...")
    
    count = 0
    for batch in tqdm(dataloader, desc="IG"):
        if n_samples is not None and count >= n_samples:
            break
        
        batch_gpu = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) 
                     for k, v in batch.items()}
        
        images = batch_gpu['image']
        B = images.size(0)
        batch_pids = batch.get('patient_id', [f"sample_{count+i}" for i in range(B)])
        
        for i in range(B):
            if n_samples is not None and count >= n_samples:
                break
            
            img_single = images[i:i+1]
            
            if baseline_mode == "train_mean" and baseline_img is not None:
                base_single = baseline_img.unsqueeze(0)
            else:
                base_single = torch.zeros_like(img_single)
            
            batch_single = {k: (v[i:i+1] if isinstance(v, torch.Tensor) else v) 
                           for k, v in batch_gpu.items()}
            
            integrated_grads = torch.zeros_like(img_single)
            
            for alpha in torch.linspace(0, 1, ig_steps, device=device):
                interpolated = (base_single + alpha * (img_single - base_single)).detach()
                interpolated.requires_grad_(True)
                
                batch_interp = dict(batch_single)
                batch_interp['image'] = interpolated
                
                score = model(batch_interp)['cox_hazard'].sum()
                grads = torch.autograd.grad(score, interpolated, retain_graph=False)[0]
                integrated_grads += grads
                model.zero_grad(set_to_none=True)
            
            integrated_grads = (integrated_grads / ig_steps) * (img_single - base_single)
            
            attr = integrated_grads[0].detach().cpu().numpy()
            attr = np.transpose(attr, (1, 2, 0))
            
            all_attributions.append(attr)
            all_patient_ids.append(batch_pids[i] if isinstance(batch_pids, list) else str(batch_pids[i]))
            all_clinical.append(batch_single['clinical_features'][0].cpu().numpy())
            count += 1
    
    return np.array(all_attributions), all_patient_ids, np.array(all_clinical)


def compute_gene_importance_aggregated(
    image_attrs: np.ndarray,
    coords: np.ndarray,
    gene_names: List[str],
    cfg: Config,
    pool_size: int = 3
) -> pd.DataFrame:
    """Compute gene-level importance by aggregating across samples."""
    if len(image_attrs) == 0:
        return pd.DataFrame()
    
    H, W, C = image_attrs[0].shape
    n_samples = len(image_attrs)
    n_genes = len(gene_names)
    
    coord_format = getattr(cfg, 'COORD_FORMAT', 'auto')
    if coord_format == 'auto':
        coord_format = _validate_coords_orientation(coords, H, W)
    print(f"  Using coords format: {coord_format}")
    
    gene_attrs = np.zeros((n_samples, n_genes), dtype=np.float32)
    
    for sample_idx in range(n_samples):
        attr = image_attrs[sample_idx]
        
        for gene_idx in range(n_genes):
            c0, c1 = coords[gene_idx]
            
            if coord_format == "xy":
                x, y = int(c0), int(c1)
            else:
                y, x = int(c0), int(c1)
            
            gene_attrs[sample_idx, gene_idx] = _local_pool_attribution(attr, x, y, pool_size)
    
    records = []
    for gene_idx, gene_name in enumerate(gene_names):
        vals = gene_attrs[:, gene_idx]
        records.append({
            'gene_name': gene_name,
            'gene': gene_name,
            'mean_attr': float(np.mean(vals)),
            'mean_importance': float(np.mean(vals)),
            'std_attr': float(np.std(vals)),
            'abs_mean': float(np.abs(vals).mean()),
            'abs_mean_importance': float(np.abs(vals).mean()),
            'median_attr': float(np.median(vals)),
            'n_samples': n_samples,
        })
    
    df = pd.DataFrame(records)
    df = df.sort_values('abs_mean', ascending=False).reset_index(drop=True)
    
    return df


# ============================================================================
# Drug Counterfactual Analysis - ONE-HOT ENCODING VERSION
# ============================================================================

def _create_drug_onehot(drug_idx: int, n_classes: int) -> np.ndarray:
    """Create one-hot vector for drug class."""
    onehot = np.zeros(n_classes, dtype=np.float32)
    onehot[drug_idx] = 1.0
    return onehot


def _extract_drug_index_from_onehot(clinical_features: np.ndarray, n_drug_classes: int) -> int:
    """Extract drug index from one-hot encoded clinical features.
    
    clinical_features layout: [age, gender, drug_0, drug_1, ..., drug_{n-1}]
    """
    drug_onehot = clinical_features[2:2+n_drug_classes]
    return int(np.argmax(drug_onehot))


@torch.no_grad()
def compute_drug_counterfactual_effects(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    cfg: Config,
    n_patients: Optional[int] = None,
    ref_mode: str = "centered"
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[np.ndarray]]:
    """
    Compute drug effects using counterfactual enumeration with ONE-HOT encoding.
    
    For each patient, fixes image/lab/age/gender and enumerates all drug classes
    using proper one-hot vectors, computing hazard for each.
    
    Three modes:
    - "centered" (RECOMMENDED): Patient-wise mean centered, no reference needed
    - "reference": Relative to a specific drug class (default: first)
    - "pairwise": Returns K×K matrix of all pairwise comparisons
    
    Args:
        model: Trained model (expects clinical_features with one-hot drug)
        data_loader: Data loader
        device: torch device
        cfg: Config with DRUG_CLASS_LABELS and NUM_DRUG_CLASSES
        n_patients: Number of patients to analyze
        ref_mode: "centered", "reference", or "pairwise"
    
    Returns:
        patient_df: Per-patient hazards for each drug
        summary_df: Aggregated effects
        pairwise_matrix: K×K matrix (only if ref_mode="pairwise")
    """
    model.eval()
    
    n_drugs = len(cfg.DRUG_CLASS_LABELS)
    n_drug_classes = getattr(cfg, 'NUM_DRUG_CLASSES', n_drugs)
    
    print(f"  Drug classes: {cfg.DRUG_CLASS_LABELS}")
    print(f"  Analysis mode: {ref_mode}")
    print(f"  Using ONE-HOT encoding ({n_drug_classes} classes)")
    
    all_hazards = []
    all_patient_info = []
    
    count = 0
    total = len(data_loader.dataset) if n_patients is None else n_patients
    
    for batch in tqdm(data_loader, desc="Drug counterfactual"):
        if n_patients is not None and count >= n_patients:
            break
        
        batch_gpu = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) 
                     for k, v in batch.items()}
        
        B = batch_gpu['clinical_features'].shape[0]
        batch_pids = batch.get('patient_id', [f"sample_{count+i}" for i in range(B)])
        
        # Get drug_index from batch if available, otherwise extract from one-hot
        batch_drug_indices = batch.get('drug_index', None)
        
        for i in range(B):
            if n_patients is not None and count >= n_patients:
                break
            
            patient_batch = {k: v[i:i+1].clone() if isinstance(v, torch.Tensor) else v 
                            for k, v in batch_gpu.items()}
            
            original_cf = patient_batch['clinical_features'][0].cpu().numpy()
            original_age = original_cf[0]
            original_gender = original_cf[1]
            
            # Extract original drug index
            if batch_drug_indices is not None:
                original_drug = int(batch_drug_indices[i].item())
            else:
                original_drug = _extract_drug_index_from_onehot(original_cf, n_drug_classes)
            
            pid = batch_pids[i] if isinstance(batch_pids, list) else str(batch_pids[i])
            
            # Compute hazard for each drug class using ONE-HOT encoding
            patient_hazards = np.zeros(n_drugs)
            for drug_k in range(n_drugs):
                # Create one-hot vector for this drug
                drug_onehot = _create_drug_onehot(drug_k, n_drug_classes)
                
                # Build clinical features: [age, gender, drug_onehot]
                cf_modified = np.concatenate([
                    [original_age, original_gender],
                    drug_onehot
                ]).astype(np.float32)
                
                cf_tensor = torch.tensor(cf_modified, dtype=torch.float32, device=device).unsqueeze(0)
                
                test_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                             for k, v in patient_batch.items()}
                test_batch['clinical_features'] = cf_tensor
                
                hazard = model(test_batch)['cox_hazard'].item()
                patient_hazards[drug_k] = hazard
            
            all_hazards.append(patient_hazards)
            all_patient_info.append({
                'patient_id': pid,
                'original_drug': original_drug,
                'original_drug_name': cfg.DRUG_CLASS_LABELS[original_drug],
                'age': original_age,
                'gender': int(original_gender),
            })
            count += 1
    
    # Convert to numpy array: (N, K)
    hazards_cf = np.array(all_hazards)
    N, K = hazards_cf.shape
    print(f"  Computed hazards for {N} patients × {K} drug classes")
    
    # ========================================================================
    # Compute effects based on mode
    # ========================================================================
    
    pairwise_matrix = None
    
    if ref_mode == "centered":
        patient_means = hazards_cf.mean(axis=1, keepdims=True)
        delta_cf = hazards_cf - patient_means
        print(f"  Mode: Centered (patient-wise mean as baseline)")
        print(f"  Interpretation: Positive = higher than patient's average risk")
        
    elif ref_mode == "reference":
        ref_idx = 0
        ref_hazards = hazards_cf[:, [ref_idx]]
        delta_cf = hazards_cf - ref_hazards
        print(f"  Mode: Reference-based (vs {cfg.DRUG_CLASS_LABELS[ref_idx]})")
        
    elif ref_mode == "pairwise":
        patient_means = hazards_cf.mean(axis=1, keepdims=True)
        delta_cf = hazards_cf - patient_means
        
        pairwise_matrix = np.zeros((K, K))
        for a in range(K):
            for b in range(K):
                pairwise_matrix[a, b] = (hazards_cf[:, b] - hazards_cf[:, a]).mean()
        
        print(f"  Mode: Pairwise (K×K matrix computed)")
    
    else:
        raise ValueError(f"Unknown ref_mode: {ref_mode}")
    
    # ========================================================================
    # Create patient-level DataFrame
    # ========================================================================
    patient_records = []
    for i, info in enumerate(all_patient_info):
        record = info.copy()
        for k in range(K):
            drug_name = cfg.DRUG_CLASS_LABELS[k]
            record[f'hazard_{drug_name}'] = hazards_cf[i, k]
            record[f'delta_{drug_name}'] = delta_cf[i, k]
        patient_records.append(record)
    
    patient_df = pd.DataFrame(patient_records)
    
    # ========================================================================
    # Create summary DataFrame
    # ========================================================================
    def get_direction(delta, threshold=0.001):
        if abs(delta) < threshold:
            return "Neutral"
        return "↑ Risk" if delta > 0 else "↓ Protect"
    
    summary_records = []
    for k in range(K):
        drug_name = cfg.DRUG_CLASS_LABELS[k]
        deltas = delta_cf[:, k]
        
        mean_delta = float(np.mean(deltas))
        summary_records.append({
            'drug_name': drug_name,
            'drug_index': k,
            'mean_delta': mean_delta,
            'delta_hazard': mean_delta,
            'std_delta': float(np.std(deltas)),
            'median_delta': float(np.median(deltas)),
            'abs_importance': abs(mean_delta),
            'direction': get_direction(mean_delta),
            'n_samples': N,
            'ci_low': float(np.percentile(deltas, 2.5)),
            'ci_high': float(np.percentile(deltas, 97.5)),
        })
    
    summary_df = pd.DataFrame(summary_records)
    
    return patient_df, summary_df, pairwise_matrix


def plot_drug_pairwise_heatmap(
    pairwise_matrix: np.ndarray,
    drug_names: List[str],
    cfg: Config,
    tag: str = "full"
):
    """Plot K×K pairwise drug effect heatmap."""
    if pairwise_matrix is None:
        print("  No pairwise matrix to plot")
        return
    
    os.makedirs(cfg.EXPLAIN_DIR, exist_ok=True)
    
    K = len(drug_names)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    vmax = np.abs(pairwise_matrix).max()
    
    im = ax.imshow(pairwise_matrix, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Δ Hazard (row → col)', fontsize=12, fontweight='bold')
    
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(drug_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(drug_names, fontsize=9)
    
    ax.set_xlabel('To Drug', fontsize=12, fontweight='bold')
    ax.set_ylabel('From Drug', fontsize=12, fontweight='bold')
    ax.set_title('Drug Pairwise Effects: Δ Hazard when switching\n(Red = risk increase, Blue = risk decrease)',
                fontsize=13, fontweight='bold', pad=15)
    
    for i in range(K):
        for j in range(K):
            val = pairwise_matrix[i, j]
            if i == j:
                text = "—"
                color = 'gray'
            else:
                text = f'{val:+.3f}'
                color = 'white' if abs(val) > vmax * 0.5 else 'black'
            ax.text(j, i, text, ha='center', va='center', fontsize=8, 
                   color=color, fontweight='bold')
    
    plt.tight_layout()
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'drug_pairwise_heatmap_{tag}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


# ============================================================================
# Lab Importance
# ============================================================================

def compute_lab_percentiles(train_dataset, low_pct=20, high_pct=80) -> Tuple[np.ndarray, np.ndarray]:
    """Compute percentile values for each lab."""
    lab_values = train_dataset.lab_values
    lab_mask = train_dataset.lab_mask.astype(bool)
    L = lab_values.shape[2]
    
    lab_low = np.zeros(L, dtype=np.float32)
    lab_high = np.zeros(L, dtype=np.float32)
    
    for l in range(L):
        vals = lab_values[:, :, l][lab_mask[:, :, l]]
        if vals.size > 0:
            lab_low[l] = np.percentile(vals, low_pct)
            lab_high[l] = np.percentile(vals, high_pct)
    
    return lab_low, lab_high


@torch.no_grad()
def compute_counterfactual_lab_importance(
    model: torch.nn.Module,
    dataloader: DataLoader,
    train_dataset,
    device: torch.device,
    cfg: Config,
    n_samples: Optional[int] = None
) -> pd.DataFrame:
    """Counterfactual analysis: risk change from 20th to 80th percentile."""
    model.eval()
    
    lab_low, lab_high = compute_lab_percentiles(train_dataset)
    L = len(lab_low)
    
    lab_low_t = torch.from_numpy(lab_low).to(device)
    lab_high_t = torch.from_numpy(lab_high).to(device)
    
    delta_risks = {l: [] for l in range(L)}
    
    count = 0
    for batch in tqdm(dataloader, desc="Lab counterfactual"):
        if n_samples is not None and count >= n_samples:
            break
        
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) 
                 for k, v in batch.items()}
        
        B = batch['lab_values'].shape[0]
        
        for i in range(B):
            if n_samples is not None and count >= n_samples:
                break
            
            single = {k: v[i:i+1] for k, v in batch.items()}
            
            for l in range(L):
                single_low = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in single.items()}
                single_low['lab_values'][:, :, l] = lab_low_t[l]
                risk_low = model(single_low)['cox_hazard'].item()
                
                single_high = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in single.items()}
                single_high['lab_values'][:, :, l] = lab_high_t[l]
                risk_high = model(single_high)['cox_hazard'].item()
                
                delta_risks[l].append(risk_high - risk_low)
            
            count += 1
    
    def get_direction(delta, threshold=0.001):
        if abs(delta) < threshold:
            return "Neutral"
        return "↑ Risk" if delta > 0 else "↓ Protect"
    
    records = []
    for l, name in enumerate(cfg.LAB_NAMES):
        deltas = delta_risks[l]
        mean_delta = float(np.mean(deltas)) if deltas else 0.0
        records.append({
            'lab_name': name,
            'mean_delta': mean_delta,
            'delta_hazard': mean_delta,
            'std_delta': float(np.std(deltas)) if deltas else 0.0,
            'std': float(np.std(deltas)) if deltas else 0.0,
            'median': float(np.median(deltas)) if deltas else 0.0,
            'abs_importance': abs(mean_delta),
            'direction': get_direction(mean_delta),
            'low_pct_value': float(lab_low[l]),
            'percentile_20': float(lab_low[l]),
            'high_pct_value': float(lab_high[l]),
            'percentile_80': float(lab_high[l]),
            'n_samples': len(deltas),
        })
    
    return pd.DataFrame(records)


# ============================================================================
# Main Analysis Function
# ============================================================================

def run_explainability_analysis(
    cfg: Config,
    tag: str = "full",
    n_samples: Optional[int] = None,
    ig_baseline_mode: str = "train_mean",
    gene_pool_size: int = 3,
    gene_top_k: int = 50
) -> Dict[str, pd.DataFrame]:
    """Run complete explainability analysis with visualization."""
    print("\n" + "="*80)
    print("EXPLAINABILITY ANALYSIS (ONE-HOT DRUG VERSION)")
    print("="*80)
    print(f"  IG baseline: {ig_baseline_mode}")
    print(f"  Gene pooling: {gene_pool_size}x{gene_pool_size}")
    print(f"  Samples: {n_samples if n_samples else 'All'}")
    print(f"  Clinical input dim: {cfg.STATIC_CLINICAL_INPUT_DIM} (with one-hot drug)")
    
    device = torch.device(cfg.DEVICE)
    cfg.create_dirs()
    
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    
    print("\nLoading model and data...")
    model = _load_best_model(cfg, device)
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(cfg)
    
    eval_loader = create_eval_loader(val_dataset, cfg)
    train_eval_loader = create_eval_loader(train_dataset, cfg)
    
    results = {}
    image_attrs = None
    coords = None
    gene_names = None
    
    # Try to import visualization functions
    viz_funcs = None
    try:
        from visualization import (
            plot_gene_signed_importance_and_distribution,
            plot_gene_spatial_map_from_ig,
            plot_lab_importance_counterfactual,
            plot_lab_gradient_direction,
            plot_drug_combination_effects
        )
        viz_funcs = {
            'gene_importance': plot_gene_signed_importance_and_distribution,
            'gene_spatial': plot_gene_spatial_map_from_ig,
            'lab': plot_lab_importance_counterfactual,
            'lab_gradient': plot_lab_gradient_direction,
            'drug': plot_drug_combination_effects
        }
        print("  Using visualization.py for plots")
    except ImportError as e:
        print(f"  [WARN] visualization.py not available: {e}")
        print("  Using fallback visualizations")
    
    # 1. Gene importance
    if cfg.USE_IMAGE:
        print("\n[1/3] Gene importance...")
        try:
            coords, gene_names = _load_gene_mapping(cfg)
            
            image_attrs, patient_ids, clinical_data = compute_image_attributions_ig(
                model, eval_loader, device,
                n_samples=n_samples,
                ig_steps=cfg.IG_STEPS,
                baseline_mode=ig_baseline_mode,
                train_eval_loader=train_eval_loader
            )
            
            gene_df = compute_gene_importance_aggregated(
                image_attrs, coords, gene_names, cfg, pool_size=gene_pool_size
            )
            
            results['gene'] = gene_df
            
            gene_path = os.path.join(cfg.GENE_IMPORTANCE_DIR, f"gene_importance_agg_{tag}.csv")
            gene_df.to_csv(gene_path, index=False)
            print(f"  Saved: {gene_path}")
            
            if viz_funcs:
                try:
                    viz_funcs['gene_importance'](gene_df, cfg, tag, top_n=gene_top_k)
                    viz_funcs['gene_spatial'](gene_df, coords, gene_names, cfg, tag, n_top=10)
                except Exception as e:
                    print(f"  [WARN] Visualization failed: {e}")
            
            print(f"\n  Top {min(gene_top_k, len(gene_df))} genes:")
            print(gene_df.head(gene_top_k)[['gene_name', 'mean_attr', 'abs_mean']].to_string())
            
        except Exception as e:
            print(f"  Gene analysis failed: {e}")
            import traceback
            traceback.print_exc()
            results['gene'] = pd.DataFrame()
    
    # 2. Lab importance
    if cfg.USE_LABS:
        print("\n[2/3] Lab importance...")
        try:
            lab_df = compute_counterfactual_lab_importance(
                model, eval_loader, train_dataset, device, cfg, n_samples
            )
            
            results['lab'] = lab_df
            
            lab_path = os.path.join(cfg.EXPLAIN_DIR, f"lab_importance_agg_{tag}.csv")
            lab_df.to_csv(lab_path, index=False)
            print(f"  Saved: {lab_path}")
            
            if viz_funcs:
                try:
                    viz_funcs['lab'](lab_df, cfg, tag)
                    viz_funcs['lab_gradient'](lab_df, cfg, tag)
                except Exception as e:
                    print(f"  [WARN] Visualization failed: {e}")
            
            print(f"\n  Lab effects:")
            print(lab_df[['lab_name', 'mean_delta', 'direction']].to_string())
            
        except Exception as e:
            print(f"  Lab analysis failed: {e}")
            import traceback
            traceback.print_exc()
            results['lab'] = pd.DataFrame()
    
    # 3. Drug Counterfactual (with ONE-HOT encoding)
    if cfg.USE_CLINICAL:
        print("\n[3/3] Drug effects (counterfactual with ONE-HOT)...")
        try:
            # Compute with pairwise mode to get everything
            drug_patient_df, drug_summary_df, pairwise_matrix = compute_drug_counterfactual_effects(
                model, eval_loader, device, cfg,
                n_patients=n_samples,
                ref_mode="pairwise"
            )
            
            results['drug'] = drug_summary_df
            results['drug_patient'] = drug_patient_df
            results['drug_pairwise'] = pairwise_matrix
            
            # Save patient-level results
            drug_patient_path = os.path.join(cfg.EXPLAIN_DIR, f"drug_counterfactual_patient_{tag}.csv")
            drug_patient_df.to_csv(drug_patient_path, index=False)
            print(f"  Saved: {drug_patient_path}")
            
            # Save summary
            drug_summary_path = os.path.join(cfg.EXPLAIN_DIR, f"drug_importance_agg_{tag}.csv")
            drug_summary_df.to_csv(drug_summary_path, index=False)
            print(f"  Saved: {drug_summary_path}")
            
            # Save pairwise matrix
            if pairwise_matrix is not None:
                pairwise_df = pd.DataFrame(
                    pairwise_matrix,
                    index=cfg.DRUG_CLASS_LABELS,
                    columns=cfg.DRUG_CLASS_LABELS
                )
                pairwise_path = os.path.join(cfg.EXPLAIN_DIR, f"drug_pairwise_matrix_{tag}.csv")
                pairwise_df.to_csv(pairwise_path)
                print(f"  Saved: {pairwise_path}")
                
                # Plot pairwise heatmap
                plot_drug_pairwise_heatmap(pairwise_matrix, cfg.DRUG_CLASS_LABELS, cfg, tag)
            
            # Plot centered bar chart
            if not drug_summary_df.empty:
                plot_drug_counterfactual_effects(drug_summary_df, cfg, tag)
            
            print(f"\n  Drug effects (centered, patient-wise mean as baseline):")
            print(drug_summary_df[['drug_name', 'mean_delta', 'direction', 'n_samples']].to_string())
            
            if pairwise_matrix is not None:
                print(f"\n  Pairwise Δhazard matrix (row→col):")
                print(pairwise_df.round(4).to_string())
            
            print("\n  [NOTE] Drug effects now use ONE-HOT encoding (proper categorical handling)")
            print("  [NOTE] Model associations, not causal effects")
            
        except Exception as e:
            print(f"  Drug analysis failed: {e}")
            import traceback
            traceback.print_exc()
            results['drug'] = pd.DataFrame()
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    
    return results


def plot_drug_counterfactual_effects(drug_summary_df: pd.DataFrame, cfg: Config, tag: str = "full"):
    """Plot drug counterfactual effects."""
    if drug_summary_df.empty:
        print("  No drug data to plot")
        return
    
    os.makedirs(cfg.EXPLAIN_DIR, exist_ok=True)
    
    df = drug_summary_df.copy()
    df_sorted = df.sort_values('mean_delta', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    drugs = df_sorted['drug_name'].values
    deltas = df_sorted['mean_delta'].values
    directions = df_sorted['direction'].values
    
    colors = []
    for d in directions:
        if d == '↑ Risk':
            colors.append('#e74c3c')
        elif d == '↓ Protect':
            colors.append('#3498db')
        else:
            colors.append('#95a5a6')
    
    y_pos = np.arange(len(drugs))
    
    if 'ci_low' in df_sorted.columns and 'ci_high' in df_sorted.columns:
        xerr_low = deltas - df_sorted['ci_low'].values
        xerr_high = df_sorted['ci_high'].values - deltas
        xerr = [xerr_low, xerr_high]
    else:
        xerr = df_sorted['std_delta'].values
    
    ax.barh(y_pos, deltas, xerr=xerr, color=colors, alpha=0.85,
           edgecolor='black', linewidth=1.5, capsize=4, ecolor='gray')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(drugs, fontsize=11, fontweight='medium')
    ax.set_xlabel('Δ Hazard (centered, patient-wise mean = 0)', fontweight='bold', fontsize=13)
    ax.set_title('Drug Treatment Effects: Centered Counterfactual Analysis (ONE-HOT)\n(Positive = above patient average risk)',
                 fontweight='bold', fontsize=14, pad=15)
    ax.axvline(0, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    for i, (drug, val, direction) in enumerate(zip(drugs, deltas, directions)):
        label = f'{val:+.4f}'
        
        if abs(val) > 0.015:
            x_pos = val * 0.5
            ha = 'center'
            color = 'white'
            bbox_props = dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7)
        else:
            x_pos = val + (0.003 if val >= 0 else -0.003)
            ha = 'left' if val >= 0 else 'right'
            color = 'black'
            bbox_props = None
        
        ax.text(x_pos, i, label, va='center', ha=ha,
               fontweight='bold', fontsize=10, color=color, bbox=bbox_props)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', edgecolor='black', label='↑ Above Average Risk'),
        Patch(facecolor='#3498db', edgecolor='black', label='↓ Below Average Risk'),
        Patch(facecolor='#95a5a6', edgecolor='black', label='≈ Average (Neutral)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.95)
    
    ax.text(0.02, 0.98, "Note: Model associations, not causal effects (ONE-HOT encoding)",
           transform=ax.transAxes, fontsize=9, va='top', style='italic',
           color='gray')
    
    plt.tight_layout()
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'drug_combination_effects_{tag}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")


if __name__ == "__main__":
    cfg = Config()
    cfg.create_dirs()
    
    results = run_explainability_analysis(
        cfg, 
        tag="full",
        n_samples=100,
        ig_baseline_mode="train_mean",
        gene_pool_size=3,
        gene_top_k=50
    )
