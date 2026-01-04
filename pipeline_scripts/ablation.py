# -*- coding: utf-8 -*-
"""ablation.py

Complete Ablation + Benchmark Study for MMRF CoMMpass Multi-modal Survival Project.

Features:
1) Compare Ours vs baselines (RSF, DeepSurv, GBSurv) on ALL modality settings
2) Each modality setting (All, Image, Clinical, Labs) runs all methods
3) Generate comprehensive comparison plots like publication figures
4) Single-modality = retrain from scratch (not mask)

Outputs:
- CSV:  <cfg.RESULTS_DIR>/ablation_results.csv
- PNG:  <cfg.PLOT_DIR>/ablation_study.png (comprehensive 4-panel figure)

"""

from __future__ import annotations

import os
import copy
import glob
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import Config
from dataset import create_dataloaders, create_eval_loader
from model import create_model
from train import Trainer
from utils import set_seed, evaluate_model, compute_c_index, compute_ipcw_time_dependent_auc

warnings.filterwarnings('ignore')


# -------------------------
# Path / checkpoint helpers
# -------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _set_output_dirs(cfg: Config, output_dir: str) -> None:
    """Make a cfg write into an isolated experiment folder."""
    cfg.OUTPUT_DIR = output_dir
    cfg.CHECKPOINT_DIR = os.path.join(output_dir, "checkpoints")
    cfg.RESULTS_DIR = os.path.join(output_dir, "results")
    cfg.LOGS_DIR = os.path.join(output_dir, "logs")
    cfg.EXPLAIN_DIR = os.path.join(output_dir, "explain")
    cfg.PLOT_DIR = os.path.join(output_dir, "plots")
    cfg.GENE_IMPORTANCE_DIR = os.path.join(cfg.EXPLAIN_DIR, "gene_importance")
    cfg.IMAGE_ATTR_DIR = os.path.join(cfg.EXPLAIN_DIR, "image_attribution")
    cfg.create_dirs()


def _find_best_checkpoint(root_dir: str, filename: str) -> Optional[str]:
    """Find best_model.pth under root_dir."""
    cand = os.path.join(root_dir, "checkpoints", filename)
    if os.path.exists(cand):
        return cand
    paths = glob.glob(os.path.join(root_dir, "**", filename), recursive=True)
    if not paths:
        return None
    paths = sorted(paths, key=lambda p: os.path.getmtime(p), reverse=True)
    return paths[0]


def _load_model_from_ckpt(cfg: Config, ckpt_path: str) -> torch.nn.Module:
    model = create_model(cfg)
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(torch.device(cfg.DEVICE))
    model.eval()
    return model


# -------------------------
# Metric helpers
# -------------------------

def _tdauc_key(t: float) -> str:
    t = float(t)
    if abs(t - 365.0) < 1e-6:
        return "ipcw_auc_1y"
    if abs(t - 730.0) < 1e-6:
        return "ipcw_auc_2y"
    return f"ipcw_auc_{int(round(t))}d"


def _metric_columns(cfg: Config) -> List[str]:
    cols = ["c_index"]
    tps = list(getattr(cfg, "TD_AUC_TIME_POINTS", [730]))
    cols.extend([_tdauc_key(t) for t in tps])
    return cols


# -------------------------
# Baseline Methods
# -------------------------

class BaselineTrainer:
    """Trainer for baseline survival methods: RSF, DeepSurv, GBSurv"""
    
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.DEVICE)
    
    def _prepare_features(self, dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract features from dataset for baseline methods."""
        features_list = []
        times_list = []
        events_list = []
        
        # Check if using baseline lab mode
        use_baseline_lab = hasattr(self.cfg, 'should_use_baseline_lab') and self.cfg.should_use_baseline_lab()
        if use_baseline_lab:
            print("  [Baseline] Using baseline lab mode (first timepoint only)")
        
        for i in range(len(dataset)):
            sample = dataset[i]
            feat_parts = []
            
            # Clinical features
            if 'clinical_features' in sample and self.cfg.USE_CLINICAL:
                clinical = sample['clinical_features']
                if isinstance(clinical, torch.Tensor):
                    clinical = clinical.numpy()
                feat_parts.append(clinical.flatten())
            
            # Lab features - shape (T, L) = (timepoints, lab_types)
            if 'lab_values' in sample and self.cfg.USE_LABS:
                lab_vals = sample['lab_values']
                if isinstance(lab_vals, torch.Tensor):
                    lab_vals = lab_vals.numpy()
                
                # If baseline lab mode, only use first timepoint
                if use_baseline_lab and lab_vals.ndim == 2:
                    lab_vals_to_use = lab_vals[0:1, :]  # Only first timepoint
                else:
                    lab_vals_to_use = lab_vals
                
                lab_summary = []
                if lab_vals_to_use.ndim == 2:
                    # Transpose to (L, T) for per-lab processing
                    lab_vals_t = lab_vals_to_use.T
                    for j in range(lab_vals_t.shape[0]):
                        vals = lab_vals_t[j, :]
                        valid_vals = vals[vals != 0]
                        if len(valid_vals) > 0:
                            lab_summary.extend([
                                np.mean(valid_vals),
                                np.max(valid_vals),
                                np.min(valid_vals),
                                valid_vals[-1]
                            ])
                        else:
                            lab_summary.extend([0, 0, 0, 0])
                if lab_summary:
                    feat_parts.append(np.array(lab_summary))
            
            # Image features - simple statistics
            if 'image' in sample and self.cfg.USE_IMAGE:
                img = sample['image']
                if isinstance(img, torch.Tensor):
                    img = img.numpy()
                
                img_stats = []
                if img.ndim == 3:
                    for c in range(img.shape[0]):
                        channel = img[c].flatten()
                        img_stats.extend([
                            np.mean(channel),
                            np.std(channel),
                            np.percentile(channel, 25),
                            np.percentile(channel, 75)
                        ])
                if img_stats:
                    feat_parts.append(np.array(img_stats))
            
            if len(feat_parts) > 0:
                features = np.concatenate(feat_parts)
            else:
                features = np.zeros(10)
            
            features_list.append(features)
            
            # Use CONSISTENT time/event pairs (both raw)
            if hasattr(dataset, 'os_days_raw'):
                times_list.append(dataset.os_days_raw[i])
            else:
                times_list.append(float(sample['os_days']))
            
            if hasattr(dataset, 'os_status_raw'):
                events_list.append(float(dataset.os_status_raw[i]))
            elif 'os_status_raw' in sample:
                events_list.append(float(sample['os_status_raw']))
            else:
                events_list.append(float(sample['os_status']))
        
        X = np.array(features_list)
        T = np.array(times_list)
        E = np.array(events_list)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        return X, T, E
    
    def train_rsf(self, train_dataset, val_dataset) -> Dict[str, float]:
        """Train Random Survival Forest"""
        try:
            from sksurv.ensemble import RandomSurvivalForest
            from sksurv.util import Surv
        except ImportError:
            print("[RSF] scikit-survival not installed")
            return {'c_index': np.nan, 'ipcw_auc_2y': np.nan}
        
        try:
            X_train, T_train, E_train = self._prepare_features(train_dataset)
            X_val, T_val, E_val = self._prepare_features(val_dataset)
            
            # Feature selection
            max_feat = min(X_train.shape[1], self.cfg.BASELINE_RSF_MAX_FEATURES)
            if X_train.shape[1] > max_feat:
                variances = np.var(X_train, axis=0)
                top_idx = np.argsort(variances)[-max_feat:]
                X_train = X_train[:, top_idx]
                X_val = X_val[:, top_idx]
            
            y_train = Surv.from_arrays(event=E_train.astype(bool), time=T_train)
            
            rsf = RandomSurvivalForest(
                n_estimators=self.cfg.BASELINE_RSF_N_ESTIMATORS,
                max_depth=self.cfg.BASELINE_RSF_MAX_DEPTH,
                min_samples_split=self.cfg.BASELINE_RSF_MIN_SAMPLES_SPLIT,
                min_samples_leaf=self.cfg.BASELINE_RSF_MIN_SAMPLES_LEAF,
                max_features=min(max_feat, self.cfg.BASELINE_RSF_MAX_FEATURES),
                n_jobs=-1,
                random_state=self.cfg.RANDOM_SEED
            )
            rsf.fit(X_train, y_train)
            risk_scores = rsf.predict(X_val)
            
            return self._evaluate(risk_scores, T_val, E_val, T_train, E_train)
        except Exception as e:
            print(f"[RSF] Error: {e}")
            return {'c_index': np.nan, 'ipcw_auc_2y': np.nan}
    
    def train_deepsurv(self, train_dataset, val_dataset) -> Dict[str, float]:
        """Train DeepSurv"""
        try:
            from pycox.models import CoxPH
            import torchtuples as tt
        except ImportError:
            print("[DeepSurv] pycox not installed")
            return {'c_index': np.nan, 'ipcw_auc_2y': np.nan}
        
        try:
            X_train, T_train, E_train = self._prepare_features(train_dataset)
            X_val, T_val, E_val = self._prepare_features(val_dataset)
            
            max_feat = min(X_train.shape[1], self.cfg.BASELINE_DEEPSURV_MAX_FEATURES)
            if X_train.shape[1] > max_feat:
                variances = np.var(X_train, axis=0)
                top_idx = np.argsort(variances)[-max_feat:]
                X_train = X_train[:, top_idx]
                X_val = X_val[:, top_idx]
            
            # Standardize
            mean = X_train.mean(axis=0)
            std = X_train.std(axis=0) + 1e-8
            X_train = (X_train - mean) / std
            X_val = (X_val - mean) / std
            
            # Build network
            in_features = X_train.shape[1]
            hidden_dims = self.cfg.BASELINE_DEEPSURV_HIDDEN_DIMS
            
            layers = []
            prev_dim = in_features
            for dim in hidden_dims:
                layers.extend([
                    torch.nn.Linear(prev_dim, dim),
                    torch.nn.ReLU(),
                    torch.nn.BatchNorm1d(dim),
                    torch.nn.Dropout(self.cfg.BASELINE_DEEPSURV_DROPOUT)
                ])
                prev_dim = dim
            layers.append(torch.nn.Linear(prev_dim, 1))
            net = torch.nn.Sequential(*layers)
            
            model = CoxPH(net, tt.optim.Adam)
            model.optimizer.set_lr(self.cfg.BASELINE_DEEPSURV_LR)
            
            X_train_t = X_train.astype('float32')
            X_val_t = X_val.astype('float32')
            y_train = (T_train.astype('float32'), E_train.astype('float32'))
            
            model.fit(X_train_t, y_train, epochs=self.cfg.BASELINE_DEEPSURV_EPOCHS, verbose=False)
            risk_scores = model.predict(X_val_t).flatten()
            
            return self._evaluate(risk_scores, T_val, E_val, T_train, E_train)
        except Exception as e:
            print(f"[DeepSurv] Error: {e}")
            return {'c_index': np.nan, 'ipcw_auc_2y': np.nan}
    
    def train_gbsurv(self, train_dataset, val_dataset) -> Dict[str, float]:
        """Train Gradient Boosted Survival"""
        try:
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis
            from sksurv.util import Surv
        except ImportError:
            print("[GBSurv] scikit-survival not installed")
            return {'c_index': np.nan, 'ipcw_auc_2y': np.nan}
        
        try:
            X_train, T_train, E_train = self._prepare_features(train_dataset)
            X_val, T_val, E_val = self._prepare_features(val_dataset)
            
            max_feat = min(X_train.shape[1], self.cfg.BASELINE_GBSURV_MAX_FEATURES)
            if X_train.shape[1] > max_feat:
                variances = np.var(X_train, axis=0)
                top_idx = np.argsort(variances)[-max_feat:]
                X_train = X_train[:, top_idx]
                X_val = X_val[:, top_idx]
            
            y_train = Surv.from_arrays(event=E_train.astype(bool), time=T_train)
            
            gbsurv = GradientBoostingSurvivalAnalysis(
                n_estimators=self.cfg.BASELINE_GBSURV_N_ESTIMATORS,
                learning_rate=self.cfg.BASELINE_GBSURV_LEARNING_RATE,
                max_depth=self.cfg.BASELINE_GBSURV_MAX_DEPTH,
                min_samples_split=self.cfg.BASELINE_GBSURV_MIN_SAMPLES_SPLIT,
                min_samples_leaf=self.cfg.BASELINE_GBSURV_MIN_SAMPLES_LEAF,
                subsample=self.cfg.BASELINE_GBSURV_SUBSAMPLE,
                random_state=self.cfg.RANDOM_SEED
            )
            gbsurv.fit(X_train, y_train)
            risk_scores = gbsurv.predict(X_val)
            
            return self._evaluate(risk_scores, T_val, E_val, T_train, E_train)
        except Exception as e:
            print(f"[GBSurv] Error: {e}")
            return {'c_index': np.nan, 'ipcw_auc_2y': np.nan}
    
    def _evaluate(self, risk_scores, times, events, train_times, train_events) -> Dict[str, float]:
        c_index = compute_c_index(risk_scores, times, events)
        time_points = getattr(self.cfg, 'TD_AUC_TIME_POINTS', [730])
        td_auc = compute_ipcw_time_dependent_auc(
            risk_scores, times, events,
            time_points=time_points,
            train_os_days=train_times,
            train_os_status=train_events
        )
        return {'c_index': c_index, **td_auc}


# -------------------------
# Training config helpers
# -------------------------

def _apply_ablation_training_budget(cfg: Config, quick_mode: bool = False) -> None:
    if quick_mode:
        cfg.NUM_EPOCHS = min(int(getattr(cfg, "ABLATION_EPOCHS", 200)), 50)
        cfg.WARMUP_EPOCHS = min(int(getattr(cfg, "ABLATION_WARMUP_EPOCHS", 30)), 10)
        cfg.EARLY_STOPPING_PATIENCE = min(int(getattr(cfg, "ABLATION_EARLY_STOPPING", 50)), 15)
    else:
        cfg.NUM_EPOCHS = int(getattr(cfg, "ABLATION_EPOCHS", cfg.NUM_EPOCHS))
        cfg.WARMUP_EPOCHS = int(getattr(cfg, "ABLATION_WARMUP_EPOCHS", cfg.WARMUP_EPOCHS))
        cfg.EARLY_STOPPING_PATIENCE = int(getattr(cfg, "ABLATION_EARLY_STOPPING", cfg.EARLY_STOPPING_PATIENCE))
    
    # Apply unified ablation dropout config
    if hasattr(cfg, 'apply_ablation_dropout'):
        cfg.apply_ablation_dropout()
    
    # Disable modality dropout for ablation
    if getattr(cfg, 'ABLATION_DISABLE_DROPOUT', True):
        cfg.USE_MODALITY_DROPOUT = False
        print(f"  [Ablation] Modality dropout disabled")


def _force_single_modality_dropout_off(cfg: Config) -> None:
    if cfg.num_enabled_modalities() <= 1:
        cfg.USE_MODALITY_DROPOUT = False


# -------------------------
# Evaluation
# -------------------------

def _eval_on_split(cfg: Config, model: torch.nn.Module, dataloader, train_dataset, split: str) -> Dict[str, float]:
    m = evaluate_model(model, dataloader, torch.device(cfg.DEVICE), cfg=cfg, train_dataset=train_dataset, split=split)
    cols = _metric_columns(cfg)
    out = {k: float(m.get(k, np.nan)) for k in cols}
    out = {k: v for k, v in out.items() if np.isfinite(v)}
    if "c_index" not in out:
        out["c_index"] = float(m.get("c_index", np.nan))
    return out


# -------------------------
# Plotting - Publication Quality
# -------------------------

def _plot_ablation_study(df: pd.DataFrame, cfg: Config) -> str:
    """
    Create comprehensive ablation study figure with 4 panels:
    - Top-left: C-index comparison by modality
    - Top-right: TD-AUC comparison by modality
    - Bottom-left: Single modality vs Full (Ours only)
    - Bottom-right: Summary table
    """
    _ensure_dir(cfg.PLOT_DIR)
    out_png = os.path.join(cfg.PLOT_DIR, "ablation_study.png")
    
    # Filter to val split
    d = df[df["split"] == "val"].copy()
    if d.empty:
        print("[WARN] No validation data for plotting")
        return None
    
    # Prepare data
    modalities = ["All", "Image", "Clinical", "Labs"]
    methods = ["Proposed", "RSF", "DeepSurv", "GBSurv"]
    colors = {
        "Proposed": "#2ecc71",      # Green
        "RSF": "#3498db",       # Blue
        "DeepSurv": "#e67e22",  # Orange
        "GBSurv": "#9b59b6"     # Purple
    }
    
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    # ========== Panel 1: C-index Comparison ==========
    ax1 = fig.add_subplot(gs[0, 0])
    
    x = np.arange(len(modalities))
    width = 0.2
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width
    
    for i, method in enumerate(methods):
        vals = []
        for mod in modalities:
            row = d[(d['model'] == method) & (d['setting'] == mod)]
            if not row.empty and 'c_index' in row.columns:
                v = row['c_index'].values[0]
                vals.append(v if np.isfinite(v) else 0)
            else:
                vals.append(0)
        
        bars = ax1.bar(x + offsets[i], vals, width, label=method, color=colors[method], 
                       edgecolor='black', linewidth=0.5)
        
        for j, (bar, val) in enumerate(zip(bars, vals)):
            if val > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(modalities, fontweight='bold', fontsize=11)
    ax1.set_ylabel("C-index", fontweight='bold', fontsize=12)
    ax1.set_title("C-index Comparison", fontweight='bold', fontsize=13)
    ax1.set_ylim(0.3, 0.95)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.3)
    
    # ========== Panel 2: TD-AUC Comparison ==========
    ax2 = fig.add_subplot(gs[0, 1])
    
    for i, method in enumerate(methods):
        vals = []
        for mod in modalities:
            row = d[(d['model'] == method) & (d['setting'] == mod)]
            if not row.empty and 'ipcw_auc_2y' in row.columns:
                v = row['ipcw_auc_2y'].values[0]
                vals.append(v if np.isfinite(v) else 0)
            else:
                vals.append(0)
        
        bars = ax2.bar(x + offsets[i], vals, width, label=method, color=colors[method],
                       edgecolor='black', linewidth=0.5)
        
        for j, (bar, val) in enumerate(zip(bars, vals)):
            if val > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(modalities, fontweight='bold', fontsize=11)
    ax2.set_ylabel("TD-AUC (2-year)", fontweight='bold', fontsize=12)
    ax2.set_title("TD-AUC Comparison", fontweight='bold', fontsize=13)
    ax2.set_ylim(0.3, 1.0)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.3)
    
    # ========== Panel 3: Single Modality vs Full ==========
    ax3 = fig.add_subplot(gs[1, 0])
    
    ours_data = d[d['model'] == 'Proposed']
    ours_all = ours_data[ours_data['setting'] == 'All']
    
    if not ours_all.empty and 'c_index' in ours_all.columns:
        full_cindex = ours_all['c_index'].values[0]
        
        single_mods = ['Labs', 'Clinical', 'Image']  # Order for horizontal bar
        deltas = []
        labels = []
        
        for mod in single_mods:
            row = ours_data[ours_data['setting'] == mod]
            if not row.empty and 'c_index' in row.columns:
                mod_cindex = row['c_index'].values[0]
                if np.isfinite(mod_cindex) and np.isfinite(full_cindex):
                    delta_pct = (mod_cindex - full_cindex) / full_cindex * 100
                    deltas.append(delta_pct)
                    labels.append(f"{mod}\n({delta_pct:+.1f}%, C={mod_cindex:.3f})")
                else:
                    deltas.append(0)
                    labels.append(f"{mod}\n(N/A)")
            else:
                deltas.append(0)
                labels.append(f"{mod}\n(N/A)")
        
        y_pos = np.arange(len(single_mods))
        bar_colors = ['#e74c3c' if d < 0 else '#2ecc71' for d in deltas]
        
        bars = ax3.barh(y_pos, deltas, color=bar_colors, edgecolor='black', linewidth=0.5, height=0.6)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(labels, fontsize=10)
        ax3.axvline(0, color='black', linewidth=1)
        ax3.set_xlabel("Delta C-index vs Full (%)", fontweight='bold', fontsize=11)
        ax3.set_title("Single Modality vs Full", fontweight='bold', fontsize=13)
        ax3.grid(True, axis='x', linestyle='--', alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "No data available", ha='center', va='center', fontsize=12)
        ax3.set_title("Single Modality vs Full", fontweight='bold', fontsize=13)
    
    # ========== Panel 4: Summary Table ==========
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    # Build table data
    table_data = []
    for mod in modalities:
        row_data = [mod]
        for method in methods:
            m_row = d[(d['model'] == method) & (d['setting'] == mod)]
            if not m_row.empty and 'c_index' in m_row.columns:
                v = m_row['c_index'].values[0]
                row_data.append(f"{v:.3f}" if np.isfinite(v) else "N/A")
            else:
                row_data.append("N/A")
        table_data.append(row_data)
    
    col_labels = ["Modality"] + methods
    
    table = ax4.table(
        cellText=table_data,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
        colColours=['#f0f0f0'] + [colors[m] for m in methods],
        colWidths=[0.18] + [0.16] * len(methods)
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    
    # Style header
    for i, key in enumerate(col_labels):
        cell = table[(0, i)]
        cell.set_text_props(fontweight='bold', color='white' if i > 0 else 'black')
    
    ax4.set_title("C-index Summary", fontweight='bold', fontsize=13, pad=20)
    
    # Main title
    fig.suptitle("Ablation Study", fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    return out_png


# -------------------------
# Core Runners
# -------------------------

def _run_ours_model(
    base_cfg: Config,
    setting: str,
    use_image: bool,
    use_clinical: bool,
    use_labs: bool,
    quick_mode: bool = False,
    reuse_if_all: bool = True,
    full_model_root: Optional[str] = None,
) -> Dict:
    """Run Ours model for a specific modality setting."""
    cfg = copy.deepcopy(base_cfg)
    cfg.USE_IMAGE = bool(use_image)
    cfg.USE_CLINICAL = bool(use_clinical)
    cfg.USE_LABS = bool(use_labs)
    
    # For "All" setting, try to load existing model
    if setting == "All" and reuse_if_all:
        root = full_model_root or cfg.OUTPUT_DIR
        ckpt = _find_best_checkpoint(root, filename=cfg.BEST_MODEL_FILENAME)
        if ckpt is not None:
            print(f"\n[Ours-{setting}] Loading existing model: {ckpt}")
            set_seed(cfg.RANDOM_SEED)
            train_loader, val_loader, train_dataset, _ = create_dataloaders(cfg)
            model = _load_model_from_ckpt(cfg, ckpt)
            val_metrics = _eval_on_split(cfg, model, val_loader, train_dataset, split="val")
            return {
                "setting": setting,
                "model": "Proposed",
                "split": "val",
                **val_metrics,
            }
    
    # Train from scratch
    _apply_ablation_training_budget(cfg, quick_mode=quick_mode)
    _force_single_modality_dropout_off(cfg)
    
    base_out = os.path.join(base_cfg.OUTPUT_DIR, "ablation_retrain")
    out_dir = os.path.join(base_out, f"Ours_{setting}")
    _set_output_dirs(cfg, out_dir)
    
    print(f"\n[Ours-{setting}] Training | modalities={cfg.get_modality_config_string()}")
    
    trainer = Trainer(cfg)
    trainer.train()
    
    train_loader, val_loader, train_dataset, _ = create_dataloaders(cfg)
    ckpt = _find_best_checkpoint(cfg.OUTPUT_DIR, filename=cfg.BEST_MODEL_FILENAME)
    if ckpt is None:
        print(f"[Ours-{setting}] No checkpoint found!")
        return {"setting": setting, "model": "Proposed", "split": "val", "c_index": np.nan, "ipcw_auc_2y": np.nan}
    
    model = _load_model_from_ckpt(cfg, ckpt)
    val_metrics = _eval_on_split(cfg, model, val_loader, train_dataset, split="val")
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return {"setting": setting, "model": "Proposed", "split": "val", **val_metrics}


def _run_baselines_for_setting(
    base_cfg: Config,
    setting: str,
    use_image: bool,
    use_clinical: bool,
    use_labs: bool,
) -> List[Dict]:
    """Run all baseline methods for a specific modality setting."""
    cfg = copy.deepcopy(base_cfg)
    cfg.USE_IMAGE = bool(use_image)
    cfg.USE_CLINICAL = bool(use_clinical)
    cfg.USE_LABS = bool(use_labs)
    
    print(f"\n[Baselines-{setting}] Running RSF, DeepSurv, GBSurv...")
    
    set_seed(cfg.RANDOM_SEED)
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(cfg)
    
    baseline_trainer = BaselineTrainer(cfg)
    rows = []
    
    # RSF
    print(f"  [RSF] Training...")
    rsf_metrics = baseline_trainer.train_rsf(train_dataset, val_dataset)
    rows.append({"setting": setting, "model": "RSF", "split": "val", **rsf_metrics})
    print(f"  [RSF] C-index: {rsf_metrics.get('c_index', np.nan):.4f}")
    
    # DeepSurv
    print(f"  [DeepSurv] Training...")
    ds_metrics = baseline_trainer.train_deepsurv(train_dataset, val_dataset)
    rows.append({"setting": setting, "model": "DeepSurv", "split": "val", **ds_metrics})
    print(f"  [DeepSurv] C-index: {ds_metrics.get('c_index', np.nan):.4f}")
    
    # GBSurv
    print(f"  [GBSurv] Training...")
    gb_metrics = baseline_trainer.train_gbsurv(train_dataset, val_dataset)
    rows.append({"setting": setting, "model": "GBSurv", "split": "val", **gb_metrics})
    print(f"  [GBSurv] C-index: {gb_metrics.get('c_index', np.nan):.4f}")
    
    return rows


def run_ablation_study(
    cfg: Config,
    quick_mode: bool = False,
    reuse_full_model: bool = True,
    full_model_root: Optional[str] = None,
    run_baselines: bool = True,
) -> pd.DataFrame:
    """
    Run complete ablation study.
    
    For each modality setting (All, Image, Clinical, Labs):
    - Train/evaluate Ours model
    - Train/evaluate baseline methods (RSF, DeepSurv, GBSurv)
    
    Args:
        cfg: Configuration object
        quick_mode: Use reduced training budget
        reuse_full_model: Load existing full model for "All" setting
        full_model_root: Path to existing full model
        run_baselines: Whether to run baseline methods
    
    Returns:
        DataFrame with all results
    """
    _ensure_dir(cfg.RESULTS_DIR)
    _ensure_dir(cfg.PLOT_DIR)
    
    rows: List[Dict] = []
    
    # Define modality settings
    settings = [
        ("All", True, True, True),
        ("Image", True, False, False),
        ("Clinical", False, True, False),
        ("Labs", False, False, True),
    ]
    
    # Run experiments for each setting
    for setting_name, use_img, use_clin, use_labs in settings:
        print("\n" + "=" * 80)
        print(f"MODALITY SETTING: {setting_name}")
        print("=" * 80)
        
        # Run Ours
        ours_result = _run_ours_model(
            cfg, setting_name, use_img, use_clin, use_labs,
            quick_mode=quick_mode,
            reuse_if_all=(setting_name == "All" and reuse_full_model),
            full_model_root=full_model_root,
        )
        rows.append(ours_result)
        print(f"[Ours-{setting_name}] C-index: {ours_result.get('c_index', np.nan):.4f}, "
              f"TD-AUC: {ours_result.get('ipcw_auc_2y', np.nan):.4f}")
        
        # Run baselines
        if run_baselines:
            baseline_results = _run_baselines_for_setting(cfg, setting_name, use_img, use_clin, use_labs)
            rows.extend(baseline_results)
    
    # Create DataFrame
    df = pd.DataFrame(rows)
    
    # Save CSV
    csv_path = os.path.join(cfg.RESULTS_DIR, "ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] Saved results: {csv_path}")
    
    # Generate plot
    plot_path = _plot_ablation_study(df, cfg)
    if plot_path:
        print(f"[OK] Saved plot: {plot_path}")
    
    # Print summary
    print("\n" + "=" * 100)
    print("ABLATION STUDY RESULTS SUMMARY")
    print("=" * 100)
    
    # Pivot table for display
    pivot = df.pivot_table(
        index='setting',
        columns='model',
        values='c_index',
        aggfunc='first'
    )
    
    # Reorder
    mod_order = ["All", "Image", "Clinical", "Labs"]
    method_order = ["Proposed", "RSF", "DeepSurv", "GBSurv"]
    pivot = pivot.reindex(index=mod_order, columns=[m for m in method_order if m in pivot.columns])
    
    print("\nC-index by Modality and Method:")
    print(pivot.to_string())
    
    # Key findings
    print("\n" + "-" * 100)
    print("KEY FINDINGS:")
    print("-" * 100)
    
    ours_all = df[(df['model'] == 'Proposed') & (df['setting'] == 'All')]
    if not ours_all.empty:
        all_cindex = ours_all['c_index'].values[0]
        
        # vs single modality
        ours_single = df[(df['model'] == 'Proposed') & (df['setting'] != 'All')]
        if not ours_single.empty:
            best_single = ours_single.loc[ours_single['c_index'].idxmax()]
            print(f"1. Multi-modal advantage:")
            print(f"   Ours-All: {all_cindex:.4f}")
            print(f"   Best Single ({best_single['setting']}): {best_single['c_index']:.4f}")
            print(f"   Improvement: +{all_cindex - best_single['c_index']:.4f}")
        
        # vs baselines on All
        baselines_all = df[(df['model'] != 'Proposed') & (df['setting'] == 'All')]
        if not baselines_all.empty:
            valid_baselines = baselines_all.dropna(subset=['c_index'])
            if not valid_baselines.empty:
                best_baseline = valid_baselines.loc[valid_baselines['c_index'].idxmax()]
                print(f"\n2. Proposed vs Baselines (All modalities):")
                print(f"   Proposed-All: {all_cindex:.4f}")
                print(f"   Best Baseline ({best_baseline['model']}): {best_baseline['c_index']:.4f}")
                print(f"   Improvement: +{all_cindex - best_baseline['c_index']:.4f}")
    
    print("=" * 100 + "\n")
    
    return df


if __name__ == "__main__":
    _cfg = Config()
    run_ablation_study(
        _cfg,
        quick_mode=False,
        reuse_full_model=True,
        full_model_root=None,
        run_baselines=True,
    )
