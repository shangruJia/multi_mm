# -*- coding: utf-8 -*-
"""
Unified Analysis Module

Contains:
- Benchmark comparison with baselines
- Ablation studies
- Pathway enrichment analysis
- Threshold calculation for risk stratification
"""

import os
import json
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import re
import textwrap
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
from dataclasses import dataclass, asdict
import warnings
import pickle
warnings.filterwarnings('ignore')

# Core imports
from .config import Config
from .utils import (
    set_seed, worker_init_fn, to_device,
    load_normalization_stats, save_checkpoint, load_checkpoint,
    smart_load_state_dict,
)


try:
    from sksurv.ensemble import RandomSurvivalForest
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False

try:
    import gseapy as gp
    HAS_GSEAPY = True
except ImportError:
    HAS_GSEAPY = False

try:
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False



# =============================================================================
# Benchmark Comparison
# =============================================================================


# =============================================================================
# Feature Extraction (Same as Multimodal Pipeline)
# =============================================================================
class TabularFeatureExtractor:
    """
 Extract tabular features using SAME preprocessing as multimodal model.
 
 This ensures fair comparison by applying identical:
 - Normalization statistics (from training set)
 - Feature selection
 - Time masking (respects observation window)
 """
    
    def __init__(self, cfg, include_image_features: bool = False,
                 include_labs: bool = True, include_drugs: bool = True,
                 include_demographics: bool = False):
        """
 Args:
 cfg: Configuration object
 include_image_features: If True, include pooled image features
 include_labs: Include lab time series features
 include_drugs: Include drug exposure features
 include_demographics: Include demographics features
 """
        self.cfg = cfg
        self.include_image_features = include_image_features
        self.include_labs = include_labs
        self.include_drugs = include_drugs
        self.include_demographics = include_demographics
        
        # Load normalization statistics from training
        self.norm_stats = self._load_norm_stats()
        
    def _load_norm_stats(self) -> Dict:
        """Load normalization statistics computed during training."""
        stats_path = Path(self.cfg.get_normalization_stats_path())
        if stats_path.exists():
            try:
                import pickle
                with open(stats_path, 'rb') as f:
                    data = pickle.load(f)
                if isinstance(data, dict):
                    return data
                return {}
            except Exception:
                pass
        return {}
    
    def extract(self, sample: Dict, t_landmark: int) -> np.ndarray:
        """
 Extract features from a single sample at landmark t.
 
 Args:
 sample: Data sample dictionary
 t_landmark: Landmark time (observation cutoff)
 
 Returns:
 Feature vector
 """
        features = []
        
        # Demographics (time-invariant)
        if self.include_demographics and 'demographics' in sample:
            demo = sample['demographics']
            if isinstance(demo, torch.Tensor):
                demo = demo.numpy()
            features.append(demo.flatten())
        
        # Labs: aggregate over OBSERVED time points only
        # Support both 'lab_values' and 'labs' field names
        labs_key = 'lab_values' if 'lab_values' in sample else 'labs'
        if self.include_labs and labs_key in sample:
            labs = sample[labs_key]  # [T, L]
            if isinstance(labs, torch.Tensor):
                labs = labs.numpy()
            
            # Get time mask
            if 'time_mask' in sample:
                time_mask = sample['time_mask']
                if isinstance(time_mask, torch.Tensor):
                    time_mask = time_mask.numpy()
            else:
                # Assume all time points up to t_landmark are observed
                time_mask = np.zeros(labs.shape[0])
                time_mask[:min(t_landmark, len(time_mask))] = 1
            
            # Mask to observed time points
            observed_mask = time_mask.astype(bool)
            if observed_mask.sum() > 0:
                observed_labs = labs[observed_mask]
                
                # Summary statistics
                lab_mean = np.nanmean(observed_labs, axis=0)
                lab_last = observed_labs[-1]  # Most recent
                lab_trend = observed_labs[-1] - observed_labs[0] if len(observed_labs) > 1 else np.zeros_like(lab_last)
                
                features.extend([lab_mean, lab_last, lab_trend])
            else:
                # No observations: use zeros
                n_labs = labs.shape[1]
                features.extend([np.zeros(n_labs)] * 3)
        
        # Drugs: cumulative exposure within observation window
        # Support both 'drug_usage' and 'drugs' field names
        drugs_key = 'drug_usage' if 'drug_usage' in sample else 'drugs'
        if self.include_drugs and drugs_key in sample:
            drugs = sample[drugs_key]  # [T, D]
            if isinstance(drugs, torch.Tensor):
                drugs = drugs.numpy()
            
            if 'time_mask' in sample:
                time_mask = sample['time_mask']
                if isinstance(time_mask, torch.Tensor):
                    time_mask = time_mask.numpy()
                observed_mask = time_mask.astype(bool)
            else:
                observed_mask = np.ones(drugs.shape[0], dtype=bool)
                observed_mask[t_landmark:] = False
            
            if observed_mask.sum() > 0:
                drug_exposure = drugs[observed_mask].sum(axis=0)
            else:
                drug_exposure = np.zeros(drugs.shape[1])
            
            features.append(drug_exposure)
        
        # Optional: pooled image features
        if self.include_image_features and 'image_features' in sample:
            img_feat = sample['image_features']
            if isinstance(img_feat, torch.Tensor):
                img_feat = img_feat.numpy()
            features.append(img_feat.flatten())
        
        # Concatenate all features
        feature_vector = np.concatenate([f.flatten() for f in features])
        
        # Apply normalization
        if 'feature_mean' in self.norm_stats and 'feature_std' in self.norm_stats:
            mean = self.norm_stats['feature_mean'][:len(feature_vector)]
            std = self.norm_stats['feature_std'][:len(feature_vector)]
            std = np.where(std > 0, std, 1.0)  # Avoid division by zero
            feature_vector = (feature_vector - mean) / std
        
        return feature_vector
    
    def extract_batch(self, dataset, t_landmark: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
 Extract features for entire dataset at landmark t.
 
 IMPORTANT: DynamicSurvivalDataset.__getitem__ returns os_days as
 RESIDUAL time (os_days_original - t_days), already positive.
 We must NOT subtract t_landmark again.
 
 Returns:
 (features, events, times)  -- times are residual days
 """
        features_list = []
        events_list = []
        times_list = []
        
        for idx in range(len(dataset)):
            sample = dataset[idx]
            
            # os_days from DynamicSurvivalDataset is ALREADY residual time
            if 'os_days' in sample:
                residual_time = sample['os_days']
                if isinstance(residual_time, torch.Tensor):
                    residual_time = residual_time.item()
            else:
                residual_time = sample.get('event_time', sample.get('delta_t', 100))
                if isinstance(residual_time, torch.Tensor):
                    residual_time = residual_time.item()
            
            # Dataset already filters to patients alive at landmark
            # (positive residual guaranteed by dataset). Skip if somehow <=0.
            if residual_time <= 0:
                continue
            
            features = self.extract(sample, t_landmark)
            features_list.append(features)
            
            # Get event indicator
            if 'os_status' in sample:
                event = sample['os_status']
            else:
                event = sample.get('event', sample.get('y', 0))
            if isinstance(event, torch.Tensor):
                event = event.item()
            
            events_list.append(event)
            times_list.append(residual_time)  # Already residual — no subtraction
        
        if len(features_list) == 0:
            raise ValueError(f"No eligible samples at t={t_landmark}m")
        
        return (np.stack(features_list),
                np.array(events_list),
                np.array(times_list))

    @staticmethod
    def compute_normalization(X_train):
        mean = np.nanmean(X_train, axis=0).astype(np.float32)
        std = np.nanstd(X_train, axis=0).astype(np.float32)
        std = np.where(std > 1e-8, std, 1.0)
        return {'feature_mean': mean, 'feature_std': std}

    @staticmethod
    def apply_normalization(X, norm):
        mean = norm['feature_mean'][:X.shape[1]]
        std = norm['feature_std'][:X.shape[1]]
        std = np.where(std > 1e-8, std, 1.0)
        return ((X - mean) / std).astype(np.float32)


# =============================================================================
# Baseline Models
# =============================================================================
class CoxLinear(nn.Module):
    """Simple linear Cox model."""
    
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class CoxMLP(nn.Module):
    """DeepSurv-style MLP for Cox regression."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64], dropout: float = 0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)



class DeepSurv(nn.Module):
    """Deeper MLP variant (3 hidden layers) for Cox regression."""
    
    def __init__(self, input_dim: int, hidden_dims=None, dropout: float = 0.4):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), 
                          nn.BatchNorm1d(h), nn.Dropout(dropout)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class RSFWrapper:
    """Wrapper for Random Survival Forest."""
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 5):
        if not HAS_SKSURV:
            raise ImportError("scikit-survival required for RSF")
        self.model = RandomSurvivalForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        self.fitted = False
    
    def fit(self, X: np.ndarray, events: np.ndarray, times: np.ndarray):
        """Fit RSF model."""
        # sksurv requires structured array
        y = np.array([(bool(e), t) for e, t in zip(events, times)],
                     dtype=[('event', bool), ('time', float)])
        self.model.fit(X, y)
        self.fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict risk scores (higher = higher risk)."""
        if not self.fitted:
            raise RuntimeError("Model not fitted")
        return self.model.predict(X)


class CoxPHWrapper:
    def __init__(self, alpha=0.1):
        if not HAS_SKSURV: raise ImportError("scikit-survival required")
        self.alpha=alpha; self.model=None; self.fitted=False; self._pca=None
    def fit(self, X, events, times):
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        y=np.array([(bool(e),t) for e,t in zip(events,times)],dtype=[('event',bool),('time',float)])
        self.model=CoxPHSurvivalAnalysis(alpha=self.alpha); Xu=X
        if X.shape[1]>X.shape[0]//2:
            from sklearn.decomposition import PCA
            self._pca=PCA(n_components=min(50,X.shape[0]//3),random_state=42); Xu=self._pca.fit_transform(X)
        self.model.fit(Xu,y); self.fitted=True
    def predict(self, X):
        return self.model.predict(self._pca.transform(X) if self._pca else X)


class ElasticNetWrapper:
    def __init__(self, l1_ratio=0.5, n_alphas=50):
        if not HAS_SKSURV: raise ImportError("scikit-survival required")
        self.l1_ratio=l1_ratio; self.n_alphas=n_alphas; self.model=None; self.fitted=False
    def fit(self, X, events, times):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        y=np.array([(bool(e),t) for e,t in zip(events,times)],dtype=[('event',bool),('time',float)])
        self.model=CoxnetSurvivalAnalysis(l1_ratio=self.l1_ratio,n_alphas=self.n_alphas,alpha_min_ratio=0.01,fit_baseline_model=True)
        self.model.fit(X,y); self.fitted=True
    def predict(self, X):
        return self.model.predict(X)


# =============================================================================
# Training Functions
# =============================================================================
def cox_partial_likelihood_loss(risk_scores: torch.Tensor,
                                 events: torch.Tensor,
                                 times: torch.Tensor) -> torch.Tensor:
    """
 Compute negative Cox partial log-likelihood.
 
 Always returns tensor with grad_fn by using operations that
 maintain the computation graph even for edge cases.
 
 Args:
 risk_scores: Predicted risk scores [N]
 events: Event indicators [N]
 times: Event/censoring times [N]
 
 Returns:
 Loss value (always requires_grad=True if risk_scores requires grad)
 """
    # Handle empty or single sample case
    if risk_scores.numel() < 2:
        # Return a differentiable zero that maintains grad
        return (risk_scores * 0.0).sum()
    
    # Sort by descending time
    order = torch.argsort(times, descending=True)
    risk_scores = risk_scores[order]
    events = events[order]
    
    # Log-sum-exp trick for numerical stability
    log_risk = risk_scores
    log_cumsum = torch.logcumsumexp(log_risk, dim=0)
    
    # Partial likelihood
    uncensored_likelihood = log_risk - log_cumsum
    censored_likelihood = uncensored_likelihood * events
    
    # Negative log likelihood
    n_events = events.sum()
    
    # Always return tensor that maintains computation graph
    if n_events == 0:
        # No events: return a small regularization term that maintains grad
        # This ensures backward() can still be called
        return (risk_scores * 0.0).sum() + 1e-8
    
    loss = -censored_likelihood.sum() / (n_events + 1e-8)
    
    return loss


def compute_c_index(risk_scores: np.ndarray,
                    times: np.ndarray,
                    events: np.ndarray) -> float:
    """Compute concordance index.

    Signature: (risk, time, event) — matches utils.compute_c_index.
    """
    n = len(risk_scores)
    concordant = 0
    comparable = 0

    for i in range(n):
        for j in range(i + 1, n):
            if events[i] == 1 and times[i] < times[j]:
                comparable += 1
                if risk_scores[i] > risk_scores[j]:
                    concordant += 1
                elif risk_scores[i] == risk_scores[j]:
                    concordant += 0.5
            elif events[j] == 1 and times[j] < times[i]:
                comparable += 1
                if risk_scores[j] > risk_scores[i]:
                    concordant += 1
                elif risk_scores[i] == risk_scores[j]:
                    concordant += 0.5

    return concordant / comparable if comparable > 0 else np.nan


def train_baseline(model, train_features, train_events, train_times,
                   val_features, val_events, val_times, device='cuda',
                   n_epochs=300, batch_size=64, lr=1e-3, weight_decay=1e-4,
                   patience=35, min_epoch=25, warmup_epochs=8):
    model=model.to(device)
    Xtr=torch.FloatTensor(train_features).to(device); etr=torch.FloatTensor(train_events).to(device); ttr=torch.FloatTensor(train_times).to(device)
    Xva=torch.FloatTensor(val_features).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    def _lrl(ep):
        if ep<warmup_epochs: return max(0.1,ep/max(warmup_epochs,1))
        return max(0.05,0.5*(1+np.cos(np.pi*(ep-warmup_epochs)/max(n_epochs-warmup_epochs,1))))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,_lrl)
    best_c=0.0; best_cr=np.nan; best_st=None; best_ep=0; wait=0
    ns=len(Xtr); nb=max(1,(ns+batch_size-1)//batch_size)
    for epoch in range(n_epochs):
        model.train(); el=0.0; vb=0; pm=torch.randperm(ns); Xs,es,ts=Xtr[pm],etr[pm],ttr[pm]
        for i in range(nb):
            s2=i*batch_size; end=min(s2+batch_size,ns); Xb,eb,tb=Xs[s2:end],es[s2:end],ts[s2:end]
            if len(Xb)<2 or eb.sum()<1: continue
            opt.zero_grad(); loss=cox_partial_likelihood_loss(model(Xb),eb,tb)
            if hasattr(model,'regularization_loss'): loss=loss+model.regularization_loss(weight_decay)
            if loss.requires_grad:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); el+=loss.item(); vb+=1
        if vb>0: el/=vb
        sch.step(); model.eval()
        with torch.no_grad(): vr=model(Xva).cpu().numpy()
        vc=compute_c_index(vr,val_times,val_events); vi=0.5 if np.isnan(vc) else vc
        if vi>best_c:
            best_c=vi; best_cr=vc; best_st={k:v.cpu().clone() for k,v in model.state_dict().items()}; best_ep=epoch; wait=0
        else:
            wait+=1
            if epoch>=min_epoch and wait>=patience: break
    if best_st: model.load_state_dict(best_st)
    return {'model':model,'best_val_c':best_cr if not np.isnan(best_cr) else best_c,'epochs_trained':epoch+1,'best_epoch':best_ep,'best_state_dict':best_st}


# =============================================================================
# Benchmark Runner
# =============================================================================
def _bootstrap_c_index_ci(risk_scores, times, events, n_boot=200, ci=0.95, seed=42):
    """Bootstrap 95% CI for C-index with proper seeding."""
    alpha = (1 - ci) / 2
    n = len(risk_scores)
    point = compute_c_index(risk_scores, times, events)
    if n < 10 or events.sum() < 3:
        return point, np.nan, np.nan
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        r, t, e = risk_scores[idx], times[idx], events[idx]
        if e.sum() < 2:
            continue
        c = compute_c_index(r, t, e)
        if not np.isnan(c):
            boots.append(c)
    if len(boots) < 20:
        return point, np.nan, np.nan
    return point, float(np.percentile(boots, alpha * 100)), float(np.percentile(boots, (1 - alpha) * 100))


def _bootstrap_metric_ci(scores, times, events, metric_fn, n_boot=200, seed=42):
    """Bootstrap 95% CI for any metric function."""
    n = len(scores)
    point = metric_fn(scores, times, events)
    if n < 10 or events.sum() < 3 or np.isnan(point):
        return point, np.nan, np.nan
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        v = metric_fn(scores[idx], times[idx], events[idx])
        if not np.isnan(v):
            boots.append(v)
    if len(boots) < 20:
        return point, np.nan, np.nan
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# =============================================================================
# Landmarking Supermodel Baseline
# =============================================================================
class LandmarkingSupermodel:
    """Landmarking supermodel (van Houwelingen & Putter, 2012).
    
    Stacks landmark datasets from multiple t values, adds normalized t
    as a covariate, fits a single Cox MLP or RSF. Standard non-DL baseline
    for dynamic prediction.
    """
    
    def __init__(self, base_model='cox', **kwargs):
        self.base_model = base_model
        self.kwargs = kwargs
        self.model = None
        self.t_mean = 0.0
        self.t_std = 1.0
    
    def fit(self, datasets_by_t: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]):
        """Fit on stacked landmark data. Each entry: (X, events, times)."""
        X_all, e_all, t_all, t_cov = [], [], [], []
        for t_month, (X, e, t) in datasets_by_t.items():
            X_all.append(X)
            e_all.append(e)
            t_all.append(t)
            t_cov.append(np.full(len(X), t_month, dtype=np.float32))
        
        X_stack = np.vstack(X_all)
        e_stack = np.concatenate(e_all).astype(bool)
        t_stack = np.concatenate(t_all)
        t_month_stack = np.concatenate(t_cov)
        
        # Normalize t covariate
        self.t_mean = t_month_stack.mean()
        self.t_std = t_month_stack.std() + 1e-8
        t_norm = (t_month_stack - self.t_mean) / self.t_std
        X_with_t = np.column_stack([X_stack, t_norm])
        
        # Structured array for sksurv
        y_struct = np.array([(e, t) for e, t in zip(e_stack, t_stack)],
                           dtype=[('event', bool), ('time', float)])
        
        if self.base_model == 'rsf':
            try:
                from sksurv.ensemble import RandomSurvivalForest
                self.model = RandomSurvivalForest(
                    n_estimators=self.kwargs.get('n_estimators', 100),
                    max_depth=self.kwargs.get('max_depth', 5),
                    min_samples_leaf=10,
                    random_state=42,
                    n_jobs=-1,
                )
                self.model.fit(X_with_t, y_struct)
            except ImportError:
                print("  [WARN] sksurv not available for RSF supermodel")
                return self
        else:
            # Cox PH via sksurv
            try:
                from sksurv.linear_model import CoxPHSurvivalAnalysis
                self.model = CoxPHSurvivalAnalysis(alpha=0.1)
                # Limit features if too many (CoxPH can't handle >N features)
                if X_with_t.shape[1] > X_with_t.shape[0] // 2:
                    from sklearn.decomposition import PCA
                    n_comp = min(50, X_with_t.shape[0] // 3)
                    self._pca = PCA(n_components=n_comp)
                    X_with_t = self._pca.fit_transform(X_with_t)
                else:
                    self._pca = None
                self.model.fit(X_with_t, y_struct)
            except ImportError:
                print("  [WARN] sksurv not available for Cox supermodel")
                return self
        
        return self
    
    def predict(self, X: np.ndarray, t_month: int) -> np.ndarray:
        """Predict risk scores for samples at landmark t_month."""
        if self.model is None:
            return np.zeros(len(X))
        t_norm = (t_month - self.t_mean) / self.t_std
        t_col = np.full(len(X), t_norm, dtype=np.float32)
        X_with_t = np.column_stack([X, t_col])
        if hasattr(self, '_pca') and self._pca is not None:
            X_with_t = self._pca.transform(X_with_t)
        return self.model.predict(X_with_t)


def _load_omics_for_patients(cfg, dataset, t_landmark: int,
                             pca_model=None, scaler_model=None
                             ) -> Tuple[Optional[np.ndarray], List[str], Any, Any]:
    """Load omics features (expr + mut) for patients present in dataset at landmark t.
    
    Args:
        cfg: Config
        dataset: Dataset
        t_landmark: Landmark time
        pca_model: Pre-fit PCA model (for val set). If None, fits new PCA on this data.
        scaler_model: Pre-fit StandardScaler (for val set). If None, fits new scaler.
    
    Returns:
        (feature_matrix, patient_ids, pca_model, scaler_model) or (None, [], None, None)
    """
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    
    # Collect patient IDs from dataset
    pids = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        pid = sample.get('patient_id', str(idx))
        if isinstance(pid, torch.Tensor):
            pid = pid.item()
        pids.append(str(pid))
    
    # Try to load expr and mut from train/val paths
    data_dir = getattr(cfg, 'DATA_DIR', None)
    if data_dir is None:
        train_path = getattr(cfg, 'ORIGINAL_TRAIN_PATH', '')
        data_dir = os.path.dirname(train_path)
    
    split = dataset.split if hasattr(dataset, 'split') else 'train'
    
    dfs = []
    for prefix, name in [('expr', 'expression'), ('mut', 'mutation')]:
        fpath = os.path.join(data_dir, split, f'{prefix}_{split}.csv')
        if not os.path.exists(fpath):
            # Try alternate location
            fpath = os.path.join(data_dir, f'{prefix}_{split}.csv')
        if not os.path.exists(fpath):
            print(f"  [WARN] {name} file not found: {fpath}")
            continue
        df = pd.read_csv(fpath, index_col=0)
        # patient_id as string index
        df.index = df.index.astype(str)
        dfs.append((name, df))
    
    if not dfs:
        return None, [], None, None
    
    # Find common patients
    common_pids = set(pids)
    for name, df in dfs:
        common_pids &= set(df.index)
    
    if len(common_pids) < 20:
        print(f"  [WARN] Only {len(common_pids)} patients with omics data, skipping")
        return None, [], None, None
    
    # Build aligned feature matrix
    ordered_pids = [p for p in pids if p in common_pids]
    feature_blocks = []
    for name, df in dfs:
        block = df.loc[ordered_pids].values.astype(np.float32)
        # Handle NaN
        col_means = np.nanmean(block, axis=0)
        col_means = np.where(np.isnan(col_means), 0, col_means)
        nan_mask = np.isnan(block)
        if nan_mask.any():
            for col_idx in range(block.shape[1]):
                col_nans = nan_mask[:, col_idx]
                if col_nans.any():
                    block[col_nans, col_idx] = col_means[col_idx]
        feature_blocks.append(block)
        print(f"  {name}: {block.shape[1]} features for {len(ordered_pids)} patients")
    
    X = np.hstack(feature_blocks)
    
    # PCA if high-dimensional (expr+mut can be >20k features)
    if X.shape[1] > 100:
        if pca_model is not None and scaler_model is not None:
            # Transform using pre-fit models (val set)
            X_scaled = scaler_model.transform(X)
            X = pca_model.transform(X_scaled)
            print(f"  PCA transform (pre-fit): {X.shape[1]} components")
        else:
            # Fit new PCA (train set)
            n_comp = min(50, X.shape[0] // 3, X.shape[1])
            scaler_model = StandardScaler()
            X_scaled = scaler_model.fit_transform(X)
            pca_model = PCA(n_components=n_comp, random_state=42)
            X = pca_model.fit_transform(X_scaled)
            var_explained = pca_model.explained_variance_ratio_.sum()
            print(f"  PCA fit: {X.shape[1]} components, {var_explained:.1%} variance explained")
    
    return X, ordered_pids, pca_model, scaler_model


def _run_omics_benchmark(cfg, train_dataset, val_dataset, t_landmark,
                          e_train, t_train, e_val, t_val,
                          _eval_model, _run_torch_model, _fmt, device):
    """Run Cox models on omics (expr + mut) features."""
    results = []
    
    # Fit PCA on train, then transform val with same model
    X_tr_omics, pids_tr, pca_model, scaler_model = _load_omics_for_patients(
        cfg, train_dataset, t_landmark)
    X_va_omics, pids_va, _, _ = _load_omics_for_patients(
        cfg, val_dataset, t_landmark,
        pca_model=pca_model, scaler_model=scaler_model)
    
    if X_tr_omics is None or X_va_omics is None:
        print("  Omics data not available for benchmark")
        return results
    
    # Verify feature dimensions match
    if X_tr_omics.shape[1] != X_va_omics.shape[1]:
        print(f"  [WARN] Omics dim mismatch: train={X_tr_omics.shape[1]}, val={X_va_omics.shape[1]}")
        return results
    
    # Align events/times with omics patient subset
    tr_pid_list = []
    for idx in range(len(train_dataset)):
        sample = train_dataset[idx]
        pid = sample.get('patient_id', str(idx))
        if isinstance(pid, torch.Tensor): pid = pid.item()
        tr_pid_list.append(str(pid))
    
    va_pid_list = []
    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        pid = sample.get('patient_id', str(idx))
        if isinstance(pid, torch.Tensor): pid = pid.item()
        va_pid_list.append(str(pid))
    
    tr_mask = np.array([p in set(pids_tr) for p in tr_pid_list])
    va_mask = np.array([p in set(pids_va) for p in va_pid_list])
    
    e_tr_o, t_tr_o = e_train[tr_mask], t_train[tr_mask]
    e_va_o, t_va_o = e_val[va_mask], t_val[va_mask]
    
    if len(e_tr_o) < 20 or len(e_va_o) < 10:
        print(f"  Too few omics-matched samples (train={len(e_tr_o)}, val={len(e_va_o)})")
        return results
    
    d = X_tr_omics.shape[1]
    print(f"  Omics features: {d} dims, train={len(e_tr_o)}, val={len(e_va_o)}")
    on=TabularFeatureExtractor.compute_normalization(X_tr_omics)
    X_tr_omics=TabularFeatureExtractor.apply_normalization(X_tr_omics,on)
    X_va_omics=TabularFeatureExtractor.apply_normalization(X_va_omics,on)
    if HAS_SKSURV:
        try:
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis
            ys=np.array([(bool(e),float(t)) for e,t in zip(e_tr_o,t_tr_o)],dtype=[('event',bool),('time',float)])
            g=GradientBoostingSurvivalAnalysis(n_estimators=100,max_depth=3,learning_rate=0.1,subsample=0.8,random_state=42)
            g.fit(X_tr_omics,ys); vr=g.predict(X_va_omics)
            vc,a1,a2,cl,ch=_eval_model('GBSA [omics]',vr)
            results.append({'model':'GBSA [omics]','val_c':vc,'val_auc1y':a1,'val_auc2y':a2,'ci_lo':cl,'ci_hi':ch,'t':t_landmark})
        except Exception as e: print(f"  GBSA [omics]: FAILED ({e})")

        try:
            m=ElasticNetWrapper(0.5); m.fit(X_tr_omics,e_tr_o,t_tr_o); vr=m.predict(X_va_omics)
            vc,a1,a2,cl,ch=_eval_model('ElasticNet [omics]',vr)
            results.append({'model':'ElasticNet [omics]','val_c':vc,'val_auc1y':a1,'val_auc2y':a2,'ci_lo':cl,'ci_hi':ch,'t':t_landmark})
        except Exception as e: print(f"  ElasticNet [omics]: FAILED ({e})")
    return results


def _run_multimodal_benchmark(cfg, X_tabular_train, X_tabular_val,
                               train_dataset, val_dataset, t_landmark,
                               e_train, t_train, e_val, t_val,
                               _eval_model, _run_torch_model, _fmt, device):
    """Run Cox models on full multimodal features (tabular + omics)."""
    results = []
    
    # Fit PCA on train, then transform val with same model
    X_tr_omics, pids_tr, pca_model, scaler_model = _load_omics_for_patients(
        cfg, train_dataset, t_landmark)
    X_va_omics, pids_va, _, _ = _load_omics_for_patients(
        cfg, val_dataset, t_landmark,
        pca_model=pca_model, scaler_model=scaler_model)
    
    if X_tr_omics is None or X_va_omics is None:
        print("  Cannot build multimodal: omics data not available")
        return results
    
    # Verify feature dimensions match
    if X_tr_omics.shape[1] != X_va_omics.shape[1]:
        print(f"  [WARN] Omics dim mismatch: train={X_tr_omics.shape[1]}, val={X_va_omics.shape[1]}")
        return results
    
    # Build patient_id → index maps
    tr_pid_list = []
    for idx in range(len(train_dataset)):
        sample = train_dataset[idx]
        pid = sample.get('patient_id', str(idx))
        if isinstance(pid, torch.Tensor): pid = pid.item()
        tr_pid_list.append(str(pid))
    
    va_pid_list = []
    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        pid = sample.get('patient_id', str(idx))
        if isinstance(pid, torch.Tensor): pid = pid.item()
        va_pid_list.append(str(pid))
    
    # Align: keep only patients present in both tabular and omics
    tr_set = set(pids_tr)
    va_set = set(pids_va)
    tr_mask = np.array([p in tr_set for p in tr_pid_list])
    va_mask = np.array([p in va_set for p in va_pid_list])
    
    X_tr_tab_aligned = X_tabular_train[tr_mask]
    X_va_tab_aligned = X_tabular_val[va_mask]
    e_tr_m, t_tr_m = e_train[tr_mask], t_train[tr_mask]
    e_va_m, t_va_m = e_val[va_mask], t_val[va_mask]
    
    if len(e_tr_m) < 20 or len(e_va_m) < 10:
        print(f"  Too few multimodal-matched samples")
        return results
    
    on=TabularFeatureExtractor.compute_normalization(X_tr_omics)
    Xon=TabularFeatureExtractor.apply_normalization(X_tr_omics,on); Xov=TabularFeatureExtractor.apply_normalization(X_va_omics,on)
    X_tr_multi=np.hstack([X_tr_tab_aligned,Xon]); X_va_multi=np.hstack([X_va_tab_aligned,Xov])
    d=X_tr_multi.shape[1]
    print(f"  Multimodal features: {d} dims")
    r=_run_torch_model('MLP [all]',CoxMLP(d,[128,64],dropout=0.4),X_tr_multi,e_tr_m,t_tr_m,X_va_multi,e_va_m,t_va_m)
    if r: results.append(r)
    r=_run_torch_model('DeepSurv [all]',DeepSurv(d,[256,128,64],dropout=0.5),X_tr_multi,e_tr_m,t_tr_m,X_va_multi,e_va_m,t_va_m)
    if r: results.append(r)
    if HAS_SKSURV:
        try:
            m=ElasticNetWrapper(0.5); m.fit(X_tr_multi,e_tr_m,t_tr_m); vr=m.predict(X_va_multi)
            vc,a1,a2,cl,ch=_eval_model('ElasticNet [all]',vr)
            results.append({'model':'ElasticNet [all]','val_c':vc,'val_auc1y':a1,'val_auc2y':a2,'ci_lo':cl,'ci_hi':ch,'t':t_landmark})
        except Exception as e: print(f"  ElasticNet [all]: FAILED ({e})")
    return results


def run_benchmark_at_t(cfg,
                        train_dataset,
                        val_dataset,
                        t_landmark: int,
                        device: str = 'cuda',
                        include_rsf: bool = True) -> pd.DataFrame:
    """
 Run benchmark comparison at a specific landmark time.
 
 Args:
 cfg: Configuration object
 train_dataset: Training dataset
 val_dataset: Validation dataset
 t_landmark: Landmark time
 device: Computation device
 include_rsf: Include Random Survival Forest
 
 Returns:
 DataFrame with results (includes val_c, val_auc1y, val_auc2y)
 """
    from .utils import (
        compute_time_dependent_auc, fit_censoring_km,
    )

    print(f"\n{'='*50}")
    print(f"Benchmark at t={t_landmark}")
    print('='*50)
    
    # Extract features
    extractor = TabularFeatureExtractor(cfg, include_image_features=False,
                                        include_demographics=False)
    
    X_train, e_train, t_train = extractor.extract_batch(train_dataset, t_landmark)
    X_val, e_val, t_val = extractor.extract_batch(val_dataset, t_landmark)
    tab_norm = TabularFeatureExtractor.compute_normalization(X_train)
    X_train = TabularFeatureExtractor.apply_normalization(X_train, tab_norm)
    X_val = TabularFeatureExtractor.apply_normalization(X_val, tab_norm)
    n_val_events = int(e_val.sum())
    n_cases_1y = int(((t_val <= 365) & (e_val == 1)).sum())
    n_controls_1y = int(((t_val > 365) | ((t_val >= 365) & (e_val == 0))).sum())
    n_cases_2y = int(((t_val <= 730) & (e_val == 1)).sum())
    n_controls_2y = int(((t_val > 730) | ((t_val >= 730) & (e_val == 0))).sum())

    print(f"Train: {len(X_train)} samples, {e_train.sum()} events")
    print(f"Val: {len(X_val)} samples, {n_val_events} events")
    print(f"  AUC@1y diagnosable: n_cases={n_cases_1y}, n_controls={n_controls_1y}")
    print(f"  AUC@2y diagnosable: n_cases={n_cases_2y}, n_controls={n_controls_2y}")
    
    # Check minimum events
    if e_train.sum() < 5:
        print(f"WARNING: Too few training events ({e_train.sum()}), skipping benchmark at t={t_landmark}")
        return pd.DataFrame()

    # If val has 0 events, C-index/AUC are undefined — SKIP
    if n_val_events < 1:
        print(f"SKIP (0 val events at t={t_landmark}) — C-index / AUC undefined")
        return pd.DataFrame()

    # Fit censoring KM on training data for IPCW
    try:
        censor_km = fit_censoring_km(t_train, e_train)
    except Exception:
        censor_km = None

    input_dim = X_train.shape[1]
    results = []

    def _eval_model(model_name, val_risk_np):
        vc = compute_c_index(val_risk_np, t_val, e_val)
        auc_1y = compute_time_dependent_auc(val_risk_np, t_val, e_val, 365, censor_km)
        auc_2y = compute_time_dependent_auc(val_risk_np, t_val, e_val, 730, censor_km)
        return vc, auc_1y, auc_2y, np.nan, np.nan

    def _fmt(v):
        """Format metric: show N/A for nan."""
        return f"{v:.4f}" if not np.isnan(v) else "N/A"
    
    def _run_torch_model(name, model, X_tr, e_tr, t_tr, X_va, e_va, t_va):
        try:
            result = train_baseline(model, X_tr, e_tr, t_tr, X_va, e_va, t_va, device=device)
            with torch.no_grad():
                val_risk = result['model'](torch.FloatTensor(X_va).to(device)).cpu().numpy()
            val_c, auc1y, auc2y, ci_lo, ci_hi = _eval_model(name, val_risk)
            print(f"  {name}: C={_fmt(val_c)}, AUC@1y={_fmt(auc1y)}")
            return {'model':name,'val_c':val_c,'val_auc1y':auc1y,'val_auc2y':auc2y,'ci_lo':ci_lo,'ci_hi':ci_hi,'t':t_landmark}
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
            return None
    
    def _run_sksurv_model(name, model_cls, model_kwargs, X_tr, e_tr, t_tr, X_va):
        try:
            y_struct = np.array([(bool(e),float(t)) for e,t in zip(e_tr,t_tr)],dtype=[('event',bool),('time',float)])
            mdl = model_cls(**model_kwargs); mdl.fit(X_tr,y_struct); val_risk = mdl.predict(X_va)
            val_c, auc1y, auc2y, ci_lo, ci_hi = _eval_model(name, val_risk)
            print(f"  {name}: C={_fmt(val_c)}, AUC@1y={_fmt(auc1y)}")
            return {'model':name,'val_c':val_c,'val_auc1y':auc1y,'val_auc2y':auc2y,'ci_lo':ci_lo,'ci_hi':ci_hi,'t':t_landmark}
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
            return None

    # ================================================================
    # BENCHMARK SUITE
    # ================================================================
    
    print("\n--- Clinical ---")
    
    r = _run_torch_model('MLP [clinical]', CoxMLP(input_dim, [128, 64], dropout=0.3),
                         X_train, e_train, t_train, X_val, e_val, t_val)
    if r: results.append(r)

    if HAS_SKSURV:
        print("\nTraining RSF...")
        try:
            rsf = RSFWrapper(n_estimators=100, max_depth=5)
            rsf.fit(X_train, e_train, t_train)
            val_risk = rsf.predict(X_val)
            val_c, auc1y, auc2y, ci_lo, ci_hi = _eval_model('RSF', val_risk)
            print(f"  RSF: C={_fmt(val_c)}, AUC@1y={_fmt(auc1y)}")
            results.append({'model':'RSF','val_c':val_c,'val_auc1y':auc1y,'val_auc2y':auc2y,'ci_lo':ci_lo,'ci_hi':ci_hi,'t':t_landmark})
        except Exception as e:
            print(f"  RSF: FAILED ({e})")
        
        try:
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis
            r = _run_sksurv_model('GBSA', GradientBoostingSurvivalAnalysis,
                                  {'n_estimators': 100, 'max_depth': 3,
                                   'learning_rate': 0.1, 'subsample': 0.8, 'random_state': 42},
                                  X_train, e_train, t_train, X_val)
            if r: results.append(r)
        except ImportError:
            print("  GBSA: not available (sksurv.ensemble)")
        try:
            m=ElasticNetWrapper(0.5); m.fit(X_train,e_train,t_train); vr=m.predict(X_val)
            vc,a1,a2,cl,ch=_eval_model('ElasticNet [clinical]',vr)
            results.append({'model':'ElasticNet [clinical]','val_c':vc,'val_auc1y':a1,'val_auc2y':a2,'ci_lo':cl,'ci_hi':ch,'t':t_landmark})
            print(f"  ElasticNet [clinical]: C={_fmt(vc)}")
        except Exception as e: print(f"  ElasticNet [clinical]: FAILED ({e})")

    print("\n--- Omics (expr + mut) ---")
    try:
        omics_result = _run_omics_benchmark(
            cfg, train_dataset, val_dataset, t_landmark,
            e_train, t_train, e_val, t_val,
            _eval_model, _run_torch_model, _fmt, device
        )
        results.extend(omics_result)
    except Exception as e:
        print(f"  Omics benchmark skipped: {e}")
    
    print("\n--- Full multimodal ---")
    try:
        multi_result = _run_multimodal_benchmark(
            cfg, X_train, X_val, train_dataset, val_dataset, t_landmark,
            e_train, t_train, e_val, t_val,
            _eval_model, _run_torch_model, _fmt, device
        )
        results.extend(multi_result)
    except Exception as e:
        print(f"  Multimodal benchmark skipped: {e}")

    return pd.DataFrame(results)


def run_benchmark_cv(cfg,
                     device: str = 'cuda',
                     t_list: Optional[List[int]] = None,
                     n_bootstrap: int = 200) -> Dict:
    import json as _json
    from .dataset import DynamicSurvivalDataset, PatientSurvivalDataset
    from .train import set_seed
    from sklearn.model_selection import StratifiedKFold

    set_seed(cfg.RANDOM_SEED)

    if t_list is None:
        t_list = [12]

    cv_dir = os.path.join(cfg.OUTPUT_DIR, 'cv')
    splits_path = os.path.join(cv_dir, 'cv_splits.json')

    if os.path.exists(splits_path):
        with open(splits_path) as f:
            splits_data = json.load(f)
        n_folds = splits_data.get('n_folds', 5)
        folds = splits_data['folds']
        print(f"  Reusing {n_folds} CV folds from {splits_path}")
    else:
        n_folds = getattr(getattr(cfg, 'CV', None), 'N_FOLDS', 5) if hasattr(cfg, 'CV') else 5
        seed = getattr(getattr(cfg, 'CV', None), 'RANDOM_SEED', 42) if hasattr(cfg, 'CV') else 42

        full_train = PatientSurvivalDataset(cfg, split='train')
        patient_ids = np.array(full_train.patient_ids)
        events = np.array(full_train.os_status_original).astype(int)

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = []
        for train_idx, val_idx in skf.split(np.zeros(len(patient_ids)), events):
            folds.append({
                'train_pids': patient_ids[train_idx].tolist(),
                'val_pids': patient_ids[val_idx].tolist(),
            })

        os.makedirs(cv_dir, exist_ok=True)
        with open(splits_path, 'w') as f:
            json.dump({'n_folds': n_folds, 'seed': seed, 'folds': folds}, f, indent=2)
        print(f"  Generated {n_folds} CV folds -> {splits_path}")

    all_fold_results = []

    for fold_idx, fold_info in enumerate(folds):
        fold_train_pids = set(str(p) for p in fold_info['train_pids'])
        print(f"\n{'='*60}")
        print(f"  BENCHMARK FOLD {fold_idx + 1}/{n_folds} (train={len(fold_train_pids)} patients)")
        print(f"{'='*60}")

        for t in t_list:
            try:
                train_ds = DynamicSurvivalDataset(
                    cfg, split='train', fixed_t_month=int(t),
                    patient_subset=fold_train_pids,
                )
                val_ds = DynamicSurvivalDataset(cfg, split='val', fixed_t_month=int(t))
            except Exception as e:
                print(f"  [ERROR] Dataset creation failed for fold {fold_idx} t={t}: {e}")
                continue

            result = run_benchmark_at_t(
                cfg, train_ds, val_ds,
                t_landmark=t, device=device)

            if len(result) > 0:
                result['fold'] = fold_idx
                all_fold_results.append(result)

    if len(all_fold_results) == 0:
        print("WARNING: No benchmark results generated")
        return {'summary_df': pd.DataFrame()}

    raw_df = pd.concat(all_fold_results, ignore_index=True)

    abl_dir = (cfg.get_ablation_dir() if hasattr(cfg, 'get_ablation_dir')
        else getattr(cfg, 'ABLATION_DIR', os.path.join(cfg.OUTPUT_DIR, 'ablation')))
    abl_cands = [os.path.join(abl_dir, f) for f in ['training_ablation_cv.csv','training_ablation_raw.csv','training_ablation_per_landmark.csv']]
    abl_path = next((c for c in abl_cands if os.path.exists(c)), None)
    if abl_path:
        try:
            adf = pd.read_csv(abl_path)
            for aexp, bname in [('Only_Omics','MLP [omics]')]:
                edf = adf[(adf['experiment']==aexp) & (adf['t'].isin(t_list))]
                if len(edf)>0:
                    rows2=[{'model':bname,'t':int(r['t']),'val_c':r['c_index'],'val_auc1y':r.get('auc_1y',np.nan),'val_auc2y':r.get('auc_2y',np.nan),'ci_lo':np.nan,'ci_hi':np.nan,'fold':int(r['fold'])} for _,r in edf.iterrows()]
                    raw_df = pd.concat([raw_df,pd.DataFrame(rows2)],ignore_index=True)
                    print(f"\n  {bname}: {len(rows2)} entries from ablation")
        except Exception as e: print(f"\n  Ablation loading failed: {e}")
    else: print(f"\n  Ablation not found.")

    best_records = []
    for (mn,t2),grp in raw_df.groupby(['model','t']):
        v=grp.dropna(subset=['val_c'])
        if len(v)>0:
            br=v.loc[v['val_c'].idxmax()]
            best_records.append({'model':mn,'t':int(t2),'val_c':br['val_c'],
                'val_auc1y':br.get('val_auc1y',np.nan),'val_auc2y':br.get('val_auc2y',np.nan),
                'ci_lo':br.get('ci_lo',np.nan),'ci_hi':br.get('ci_hi',np.nan),'fold':int(br['fold'])})
    best_df = pd.DataFrame(best_records)

    bench_dir = os.path.join(cfg.OUTPUT_DIR, 'results', 'benchmark')
    os.makedirs(bench_dir, exist_ok=True)
    raw_df.to_csv(os.path.join(bench_dir, 'benchmark_cv_raw.csv'), index=False)
    best_df.to_csv(os.path.join(bench_dir, 'benchmark_best_fold.csv'), index=False)

    print(f"\n{'='*80}")
    print("BENCHMARK (CV Fold Variation)")
    print(f"{'='*80}")

    # Aggregate across folds: median as center, best/worst as error bars
    fold_agg_records = []
    for mn, grp in raw_df.groupby('model'):
        c_vals = grp['val_c'].dropna().values
        a1_vals = grp['val_auc1y'].dropna().values if 'val_auc1y' in grp.columns else np.array([])
        a2_vals = grp['val_auc2y'].dropna().values if 'val_auc2y' in grp.columns else np.array([])
        rec = {'model': mn,
            'val_c': float(np.median(c_vals)) if len(c_vals) > 0 else 0,
            'val_c_best': float(np.max(c_vals)) if len(c_vals) > 0 else 0,
            'val_c_worst': float(np.min(c_vals)) if len(c_vals) > 0 else 0,
            'val_c_mean': float(np.mean(c_vals)) if len(c_vals) > 0 else 0,
            'val_c_std': float(np.std(c_vals)) if len(c_vals) > 1 else 0,
            'val_auc1y': float(np.median(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'val_auc1y_best': float(np.max(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'val_auc1y_worst': float(np.min(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'val_auc1y_mean': float(np.mean(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'val_auc1y_std': float(np.std(a1_vals)) if len(a1_vals) > 1 else 0,
            'val_auc2y': float(np.median(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'val_auc2y_best': float(np.max(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'val_auc2y_worst': float(np.min(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'val_auc2y_mean': float(np.mean(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'val_auc2y_std': float(np.std(a2_vals)) if len(a2_vals) > 1 else 0,
            'n_folds': len(c_vals)}
        fold_agg_records.append(rec)
        c_str = f"C={rec['val_c']:.4f} [{rec['val_c_worst']:.3f}-{rec['val_c_best']:.3f}]"
        print(f"  {mn:<40s} {c_str} (n_folds={rec['n_folds']})")

    fold_agg_df = pd.DataFrame(fold_agg_records)
    fold_agg_df.to_csv(os.path.join(bench_dir, 'benchmark_fold_agg.csv'), index=False)

    try:
        proposed = _load_proposed_multimodal_results(cfg)
        _plot_benchmark_fold_variation(fold_agg_df, os.path.join(bench_dir, 'benchmark_cv_best_fold'), proposed_results=proposed)
        _plot_benchmark_mean_std(fold_agg_df, os.path.join(bench_dir, 'benchmark_cv_mean_std'), proposed_results=proposed)
    except Exception as e:
        print(f"  Plot failed: {e}"); import traceback; traceback.print_exc()

    try:
        export_t = sorted(set([1]+list(cfg.PRIMARY_LANDMARKS)))
        _export_best_fold_models(cfg, raw_df, folds, export_t, device)
    except Exception as e:
        print(f"  [WARN] Export failed: {e}"); import traceback; traceback.print_exc()

    return {'best_df':best_df, 'raw_df':raw_df, 'fold_agg_df':fold_agg_df}


def _benchmark_plot_core(pdf, axes, x, n, gc, err_mode='range'):
    colors=[gc.get(g,'#999') for g in pdf['group']]
    metrics=[('val_c','C-index'),('val_auc1y','AUC@1y'),('val_auc2y','AUC@2y')]
    has=[(k,lb) for k,lb in metrics if pdf[k].notna().any()]
    for ai,(mk,lab) in enumerate(has):
        ax=axes[ai]
        vals=pdf[mk].fillna(0).values.astype(float)
        if err_mode=='range':
            best_col=mk+'_best'; worst_col=mk+'_worst'
            if best_col in pdf.columns and worst_col in pdf.columns:
                w_raw=pdf[worst_col].values.astype(float); w_filled=np.where(np.isnan(w_raw),vals,w_raw)
                b_raw=pdf[best_col].values.astype(float); b_filled=np.where(np.isnan(b_raw),vals,b_raw)
                err_lo=np.clip(vals-w_filled,0,None); err_hi=np.clip(b_filled-vals,0,None)
            else: err_lo=np.zeros(n); err_hi=np.zeros(n)
        else:
            std_col=mk+'_std'
            if std_col in pdf.columns:
                s=pdf[std_col].fillna(0).values.astype(float)
                err_lo=s; err_hi=s
            else: err_lo=np.zeros(n); err_hi=np.zeros(n)
        bars=ax.bar(x,vals,yerr=[err_lo,err_hi],width=0.7,color=colors,alpha=0.88,
            edgecolor='white',linewidth=0.8,capsize=4,error_kw={'linewidth':1.2})
        for i2,v2 in enumerate(vals):
            if v2>0:
                offset=max(err_hi[i2],0)+0.008
                ax.text(x[i2],v2+offset,f'{v2:.3f}',ha='center',va='bottom',fontsize=7.5,fontweight='bold')
        for i2,g in enumerate(pdf['group']):
            if pdf['display'].iloc[i2]=='Proposed': bars[i2].set_edgecolor('#8B0000'); bars[i2].set_linewidth(2)
        vv=[float(v2) for v2 in vals if v2>0]
        eh_max=float(np.nanmax(err_hi)) if len(err_hi)>0 else 0
        if vv: ax.set_ylim(max(0.4,min(vv)-0.06),min(1.0,max(vv)+eh_max+0.04))
        ax.set_xticks(x); ax.set_xticklabels(pdf['display'],rotation=35,ha='right',fontsize=9)
        ax.set_title(lab,fontweight='bold',fontsize=13); ax.set_ylabel(lab)
        ax.axhline(0.5,color='gray',linestyle='--',alpha=0.2)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(True,axis='y',alpha=0.15)
        prev_g=None
        for i2,g in enumerate(pdf['group']):
            if prev_g and g!=prev_g: ax.axvline(x[i2]-0.6,color='#AAA',linewidth=0.8,alpha=0.5)
            prev_g=g


def _prepare_benchmark_plot_df(fold_agg_df, proposed_results):
    EXCLUDED = {'CoxPH [clinical]','CoxPH [omics]','CoxPH'}
    modality_of = {
        'MLP [all]':'Full','DeepSurv [all]':'Full','ElasticNet [all]':'Full','Proposed Multimodal':'Full',
        'MLP [clinical]':'Clinical','RSF':'Clinical','GBSA':'Clinical','ElasticNet [clinical]':'Clinical',
        'MLP [omics]':'Omics','GBSA [omics]':'Omics','ElasticNet [omics]':'Omics',
    }
    display_of = {
        'MLP [all]':'MLP','DeepSurv [all]':'DeepSurv','ElasticNet [all]':'ElasticNet','Proposed Multimodal':'Proposed',
        'MLP [clinical]':'MLP','RSF':'RSF','GBSA':'GBSA','ElasticNet [clinical]':'ElasticNet',
        'MLP [omics]':'MLP (omics)','GBSA [omics]':'GBSA (omics)','ElasticNet [omics]':'ElasticNet (omics)',
    }
    gc = {'Full':'#E74C3C','Clinical':'#2ECC71','Omics':'#9B59B6'}
    go = ['Full','Clinical','Omics']
    records = []
    for _, row in fold_agg_df.iterrows():
        mn = row['model']
        if mn in EXCLUDED or mn not in modality_of: continue
        rec = dict(row)
        rec['display'] = display_of.get(mn, mn)
        rec['group'] = modality_of[mn]
        records.append(rec)
    if proposed_results:
        pr = proposed_results
        rec = {'model':'Proposed Multimodal','display':'Proposed','group':'Full'}
        for mk in ['val_c','val_auc1y','val_auc2y']:
            short = mk.replace('val_','')
            rec[mk] = pr.get(mk, pr.get(short, np.nan))
            for sfx in ['_best','_worst','_mean','_std']:
                rec[mk+sfx] = pr.get(mk+sfx, pr.get(short+sfx, pr.get(mk, np.nan) if sfx in ['_best','_worst','_mean'] else 0))
        records.append(rec)
    pdf = pd.DataFrame(records)
    if len(pdf)==0: return None, gc, go
    pdf['group']=pd.Categorical(pdf['group'],categories=go,ordered=True)
    pdf=pdf.sort_values(['group','val_c'],ascending=[True,False]).reset_index(drop=True)
    return pdf, gc, go


def _plot_benchmark_fold_variation(fold_agg_df, save_prefix, proposed_results=None):
    pdf, gc, go = _prepare_benchmark_plot_df(fold_agg_df, proposed_results)
    if pdf is None: return
    for mk in ['val_c','val_auc1y','val_auc2y']:
        bc = mk+'_best'
        if bc in pdf.columns:
            pdf[mk] = pdf[bc].fillna(pdf[mk]).values
    n=len(pdf)
    metrics=[('val_c','C-index'),('val_auc1y','AUC@1y'),('val_auc2y','AUC@2y')]
    has=[(k,lb) for k,lb in metrics if pdf[k].notna().any()]
    np2=len(has)
    fig,axes=plt.subplots(1,np2,figsize=(max(10,n*1.1+2)*np2/max(np2,1.5),6.5))
    if np2==1: axes=[axes]
    x=np.arange(n)*1.15
    colors=[gc.get(g,'#999') for g in pdf['group']]
    for ai,(mk,lab) in enumerate(has):
        ax=axes[ai]
        vals=pdf[mk].fillna(0).values.astype(float)
        bars=ax.bar(x,vals,width=0.7,color=colors,alpha=0.88,
            edgecolor='white',linewidth=0.8)
        for i2,v2 in enumerate(vals):
            if v2>0:
                ax.text(x[i2],v2+0.008,f'{v2:.3f}',ha='center',va='bottom',fontsize=7.5,fontweight='bold')
        for i2,g in enumerate(pdf['group']):
            if pdf['display'].iloc[i2]=='Proposed': bars[i2].set_edgecolor('#8B0000'); bars[i2].set_linewidth(2)
        vv=[float(v2) for v2 in vals if v2>0]
        if vv: ax.set_ylim(max(0.4,min(vv)-0.06),min(1.0,max(vv)+0.06))
        ax.set_xticks(x); ax.set_xticklabels(pdf['display'],rotation=35,ha='right',fontsize=9)
        ax.set_title(lab,fontweight='bold',fontsize=13); ax.set_ylabel(lab)
        ax.axhline(0.5,color='gray',linestyle='--',alpha=0.2)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(True,axis='y',alpha=0.15)
        prev_g=None
        for i2,g in enumerate(pdf['group']):
            if prev_g and g!=prev_g: ax.axvline(x[i2]-0.6,color='#AAA',linewidth=0.8,alpha=0.5)
            prev_g=g
    from matplotlib.patches import Patch
    legend_els=[Patch(facecolor=gc[g],label=g) for g in go if g in set(pdf['group'])]
    axes[-1].legend(handles=legend_els,loc='upper right',frameon=True,framealpha=0.9,fontsize=9)
    fig.suptitle('Benchmark (Best Fold)',fontweight='bold',fontsize=14,y=1.01)
    plt.tight_layout()
    fig.savefig(save_prefix+'.png',dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(save_prefix+'.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig); print(f"  Saved: {save_prefix}.png")


def _plot_benchmark_mean_std(fold_agg_df, save_prefix, proposed_results=None):
    pdf, gc, go = _prepare_benchmark_plot_df(fold_agg_df, proposed_results)
    if pdf is None: return
    for mk in ['val_c','val_auc1y','val_auc2y']:
        mc = mk+'_mean'
        if mc in pdf.columns: pdf[mk] = pdf[mc].values
    if proposed_results:
        pr = proposed_results
        proposed_mask = pdf['model'] == 'Proposed Multimodal'
        if proposed_mask.any():
            idx = pdf.index[proposed_mask][0]
            for mk in ['val_c','val_auc1y','val_auc2y']:
                std_key = mk + '_std'
                short = mk.replace('val_','')
                s_val = pr.get(std_key, pr.get(short+'_std', 0))
                if s_val and s_val > 0:
                    pdf.loc[idx, std_key] = s_val
    n=len(pdf)
    metrics=[('val_c','C-index'),('val_auc1y','AUC@1y'),('val_auc2y','AUC@2y')]
    has=[(k,lb) for k,lb in metrics if pdf[k].notna().any()]
    np2=len(has)
    fig,axes=plt.subplots(1,np2,figsize=(max(10,n*1.1+2)*np2/max(np2,1.5),6.5))
    if np2==1: axes=[axes]
    x=np.arange(n)*1.15
    _benchmark_plot_core(pdf, axes, x, n, gc, err_mode='std')
    from matplotlib.patches import Patch
    legend_els=[Patch(facecolor=gc[g],label=g) for g in go if g in set(pdf['group'])]
    axes[-1].legend(handles=legend_els,loc='upper right',frameon=True,framealpha=0.9,fontsize=9)
    fig.suptitle('Benchmark (Mean +/- Std across Folds)',fontweight='bold',fontsize=14,y=1.01)
    plt.tight_layout()
    fig.savefig(save_prefix+'.png',dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(save_prefix+'.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig); print(f"  Saved: {save_prefix}.png")



def _export_best_fold_models(cfg, raw_df, folds, t_list, device='cuda'):
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats
    from .train import set_seed
    sd=os.path.join(cfg.OUTPUT_DIR,'benchmark_models'); os.makedirs(sd,exist_ok=True)
    lso,_=load_normalization_stats(cfg)
    fm={'lab_names':cfg.LAB_NAMES,'num_lab_types':cfg.NUM_LAB_TYPES,
        'drug_types':cfg.DRUG_TYPES if hasattr(cfg,'DRUG_TYPES') else [],'num_drug_types':cfg.NUM_DRUG_TYPES,
        'include_demographics':False,'demographic_dim':0,
        'feature_order':['lab_mean','lab_last','lab_trend','drug_exposure'],
        'lab_stats':{k:{'mean':float(v['mean']),'std':float(v['std'])} for k,v in lso.items()} if lso else {},
        'summary_clinical_lab_indices':list(cfg.DISTILLATION.SUMMARY_CLINICAL_LAB_INDICES),
        'summary_clinical_lab_names':list(cfg.DISTILLATION.SUMMARY_CLINICAL_LAB_NAMES)}
    with open(os.path.join(sd,'feature_metadata.json'),'w') as f: json.dump(fm,f,indent=2)
    import shutil; ns=cfg.get_normalization_stats_path()
    if os.path.exists(ns): shutil.copy2(ns,os.path.join(sd,'normalization_stats.pkl'))
    bf={}
    for (mn,t2),grp in raw_df.groupby(['model','t']):
        v=grp.dropna(subset=['val_c'])
        if len(v)>0: bf[(mn,int(t2))]=int(v.loc[v['val_c'].idxmax()]['fold'])
    print(f"\n{'='*60}\n  EXPORTING BEST-FOLD MODELS\n{'='*60}")
    for t in t_list:
        fm2={mn:fi for (mn,tt),fi in bf.items() if tt==t}
        if not fm2: fm2={mn:fi for (mn,tt),fi in bf.items()}
        if not fm2: continue
        bi=int(np.median(list(fm2.values()))); set_seed(cfg.RANDOM_SEED+bi)
        fps=set(str(p) for p in folds[bi]['train_pids'])
        print(f"\n  --- t={t} (fold {bi}) ---")
        try:
            tds=DynamicSurvivalDataset(cfg,split='train',fixed_t_month=int(t),patient_subset=fps)
            vds=DynamicSurvivalDataset(cfg,split='val',fixed_t_month=int(t))
        except: continue
        ext=TabularFeatureExtractor(cfg,include_image_features=False,include_demographics=False)
        Xtr2,etr2,ttr2=ext.extract_batch(tds,t); Xva2,eva2,tva2=ext.extract_batch(vds,t)
        tn2=TabularFeatureExtractor.compute_normalization(Xtr2)
        Xtr2=TabularFeatureExtractor.apply_normalization(Xtr2,tn2); Xva2=TabularFeatureExtractor.apply_normalization(Xva2,tn2)
        with open(os.path.join(sd,f't{t}_tabular_norm.pkl'),'wb') as f: pickle.dump(tn2,f)
        dim2=Xtr2.shape[1]
        def _sv2(nm,cls,kw,xtr,etr3,ttr3,xva,eva3,tva3):
            try:
                r=train_baseline(cls(**kw),xtr,etr3,ttr3,xva,eva3,tva3,device=device)
                tg=nm.replace(' ','_').replace('[','').replace(']','')
                p=os.path.join(sd,f't{t}_{tg}.pth')
                torch.save({'model_state_dict':r['model'].state_dict(),'model_class':cls.__name__,'model_kwargs':kw,
                    'input_dim':kw.get('input_dim',xtr.shape[1]),'feature_type':'omics' if 'omics' in nm.lower() else ('all' if 'all' in nm.lower() else 'tabular'),
                    't_month':t,'val_c':r.get('best_val_c',np.nan)},p)
                print(f"  {nm} -> {os.path.basename(p)}")
            except Exception as e: print(f"  {nm} FAILED: {e}")
        _sv2('MLP [clinical]',CoxMLP,{'input_dim':dim2,'hidden_dims':[128,64],'dropout':0.3},Xtr2,etr2,ttr2,Xva2,eva2,tva2)
        if HAS_SKSURV:
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis as GBS
            for lb,mk in [('RSF_clinical',lambda:RSFWrapper(100,5)),('ElasticNet_clinical',lambda:ElasticNetWrapper(0.5))]:
                try:
                    m=mk(); m.fit(Xtr2,etr2,ttr2); p=os.path.join(sd,f't{t}_{lb}.pkl')
                    with open(p,'wb') as f: pickle.dump({'model':m,'input_dim':dim2,'t_month':t},f); print(f"  {lb}")
                except Exception as e: print(f"  {lb} FAILED: {e}")
            try:
                ys=np.array([(bool(e),float(tt)) for e,tt in zip(etr2,ttr2)],dtype=[('event',bool),('time',float)])
                g=GBS(n_estimators=100,max_depth=3,learning_rate=0.1,subsample=0.8,random_state=42); g.fit(Xtr2,ys)
                with open(os.path.join(sd,f't{t}_GBSA_clinical.pkl'),'wb') as f: pickle.dump({'model':g,'input_dim':dim2,'t_month':t},f); print(f"  GBSA")
            except Exception as e: print(f"  GBSA FAILED: {e}")
        Xo_tr,pid_tr,pca_m,scl_m=_load_omics_for_patients(cfg,tds,t)
        Xo_va,pid_va,_,_=_load_omics_for_patients(cfg,vds,t,pca_model=pca_m,scaler_model=scl_m)
        if Xo_tr is not None and Xo_va is not None:
            tpl=[]; vpl=[]
            for i2 in range(len(tds)):
                s2=tds[i2]; pid=s2.get('patient_id',str(i2))
                if isinstance(pid,torch.Tensor): pid=pid.item()
                tpl.append(str(pid))
            for i2 in range(len(vds)):
                s2=vds[i2]; pid=s2.get('patient_id',str(i2))
                if isinstance(pid,torch.Tensor): pid=pid.item()
                vpl.append(str(pid))
            trm=np.array([p in set(pid_tr) for p in tpl]); vam=np.array([p in set(pid_va) for p in vpl])
            on3=TabularFeatureExtractor.compute_normalization(Xo_tr)
            Xo_tn=TabularFeatureExtractor.apply_normalization(Xo_tr,on3); Xo_vn=TabularFeatureExtractor.apply_normalization(Xo_va,on3)
            od2=Xo_tn.shape[1]; dd=getattr(cfg,'DATA_DIR','')
            eg=list(pd.read_csv(os.path.join(dd,'train','expr_train.csv'),index_col=0,nrows=0).columns) if os.path.exists(os.path.join(dd,'train','expr_train.csv')) else []
            mg=list(pd.read_csv(os.path.join(dd,'train','mut_train.csv'),index_col=0,nrows=0).columns) if os.path.exists(os.path.join(dd,'train','mut_train.csv')) else []
            with open(os.path.join(sd,f't{t}_omics_preprocessor.pkl'),'wb') as f:
                pickle.dump({'pca_model':pca_m,'scaler_model':scl_m,'omics_dim':od2,'omics_norm':on3,'expr_genes':eg,'mut_genes':mg,'t_month':t},f)
            _sv2('MLP [omics]',CoxMLP,{'input_dim':od2,'hidden_dims':[128,64],'dropout':0.3},Xo_tn,etr2[trm],ttr2[trm],Xo_vn,eva2[vam],tva2[vam])
            if HAS_SKSURV:
                try:
                    from sksurv.ensemble import GradientBoostingSurvivalAnalysis as GBS_o
                    ys_o=np.array([(bool(e),float(tt)) for e,tt in zip(etr2[trm],ttr2[trm])],dtype=[('event',bool),('time',float)])
                    g_o=GBS_o(n_estimators=100,max_depth=3,learning_rate=0.1,subsample=0.8,random_state=42); g_o.fit(Xo_tn,ys_o)
                    with open(os.path.join(sd,f't{t}_GBSA_omics.pkl'),'wb') as f: pickle.dump({'model':g_o,'input_dim':od2,'t_month':t},f); print(f"  GBSA_omics")
                except Exception as e: print(f"  GBSA_omics FAILED: {e}")
                try:
                    en_o=ElasticNetWrapper(0.5); en_o.fit(Xo_tn,etr2[trm],ttr2[trm])
                    with open(os.path.join(sd,f't{t}_ElasticNet_omics.pkl'),'wb') as f: pickle.dump({'model':en_o,'input_dim':od2,'t_month':t},f); print(f"  ElasticNet_omics")
                except Exception as e: print(f"  ElasticNet_omics FAILED: {e}")
            Xm_tr=np.hstack([Xtr2[trm],Xo_tn]); Xm_va=np.hstack([Xva2[vam],Xo_vn]); md2=Xm_tr.shape[1]
            _sv2('MLP [all]',CoxMLP,{'input_dim':md2,'hidden_dims':[128,64],'dropout':0.4},Xm_tr,etr2[trm],ttr2[trm],Xm_va,eva2[vam],tva2[vam])
            _sv2('DeepSurv [all]',DeepSurv,{'input_dim':md2,'hidden_dims':[256,128,64],'dropout':0.5},Xm_tr,etr2[trm],ttr2[trm],Xm_va,eva2[vam],tva2[vam])
    print(f"\n{'='*60}\n  MODELS -> {sd}\n{'='*60}")
    return sd


def run_benchmark(cfg,
                   device: str = 'cuda',
                   t_list: Optional[List[int]] = None,
                   output_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Run complete benchmark across all landmarks (train/val only, no test).
    
    Creates fixed_t_month datasets per landmark so that
    sample['os_days'] is correctly the residual time at that landmark.
    
    Returns:
        DataFrame with all results
    """
    from .dataset import DynamicSurvivalDataset
    
    if t_list is None:
        t_list = list(cfg.PRIMARY_LANDMARKS)
    
    all_results = []
    
    for t in t_list:
        # Create fixed-t datasets so os_days = residual time at this landmark
        train_dataset = DynamicSurvivalDataset(cfg, split='train', fixed_t_month=int(t))
        val_dataset = DynamicSurvivalDataset(cfg, split='val', fixed_t_month=int(t))
        
        results = run_benchmark_at_t(
            cfg, train_dataset, val_dataset,
            t_landmark=t, device=device
        )
        if len(results) > 0:
            all_results.append(results)
    
    if len(all_results) == 0:
        print("WARNING: No benchmark results generated")
        return pd.DataFrame()
    
    df = pd.concat(all_results, ignore_index=True)
    
    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / 'benchmark_results.csv', index=False)
        
        # Plot with proposed model results
        proposed = _load_proposed_multimodal_results(cfg)
        fig = plot_benchmark_comparison(df, output_dir / 'benchmark_comparison.png',
                                         proposed_results=proposed)
        plt.close(fig)
    
    return df


# =============================================================================
# Visualization
# =============================================================================

def _load_cv_val_proposed_results(cfg) -> Optional[Dict]:
    cv_dir = os.path.join(cfg.OUTPUT_DIR, 'cv')
    cv_val_path = os.path.join(cv_dir, 'cv_val_results.json')
    if not os.path.exists(cv_val_path):
        return None
    try:
        with open(cv_val_path) as f:
            data = json.load(f)
        per_fold = data.get('per_fold', [])
        ok_folds = [r for r in per_fold if r.get('status') == 'ok']
        if len(ok_folds) < 2:
            return None

        c_vals = np.array([r['val_c_avg'] for r in ok_folds
                           if not np.isnan(r.get('val_c_avg', np.nan))])
        a1_vals = np.array([r['val_auc_1y_avg'] for r in ok_folds
                            if not np.isnan(r.get('val_auc_1y_avg', np.nan))])
        a2_vals = np.array([r['val_auc_2y_avg'] for r in ok_folds
                            if not np.isnan(r.get('val_auc_2y_avg', np.nan))])

        if len(c_vals) < 2:
            return None

        result = {
            'val_c': float(np.mean(c_vals)),
            'val_c_best': float(np.max(c_vals)),
            'val_c_worst': float(np.min(c_vals)),
            'val_c_std': float(np.std(c_vals)),
            'val_c_mean': float(np.mean(c_vals)),
            'n_folds': len(c_vals),
            'source': 'cv_val',
        }
        if len(a1_vals) > 0:
            result['val_auc1y'] = float(np.mean(a1_vals))
            result['val_auc1y_best'] = float(np.max(a1_vals))
            result['val_auc1y_worst'] = float(np.min(a1_vals))
            result['val_auc1y_std'] = float(np.std(a1_vals)) if len(a1_vals) > 1 else 0
            result['val_auc1y_mean'] = float(np.mean(a1_vals))
        if len(a2_vals) > 0:
            result['val_auc2y'] = float(np.mean(a2_vals))
            result['val_auc2y_best'] = float(np.max(a2_vals))
            result['val_auc2y_worst'] = float(np.min(a2_vals))
            result['val_auc2y_std'] = float(np.std(a2_vals)) if len(a2_vals) > 1 else 0
            result['val_auc2y_mean'] = float(np.mean(a2_vals))

        result['per_fold_raw'] = ok_folds

        print(f"  Loaded proposed model from CV val ({len(c_vals)} folds): "
              f"C={result['val_c']:.4f}±{result['val_c_std']:.4f} "
              f"[{result['val_c_worst']:.4f}-{result['val_c_best']:.4f}]")
        return result
    except Exception as e:
        print(f"  [WARN] Failed to load CV val results: {e}")
        return None


def _load_proposed_multimodal_results(cfg) -> Optional[Dict]:
    """Load proposed multimodal model results.

    Strategy (in order):
      0. CV val per-fold results (cross-fold stats, most comparable to baselines)
      1. Directly evaluate best_model.pth on val split
      2. Parse evaluation summary JSON
      3. Training log best_score fallback
    """

    cv_result = _load_cv_val_proposed_results(cfg)
    if cv_result is not None:
        return cv_result

    model_path = cfg.get_best_model_path() if hasattr(cfg, 'get_best_model_path') else None
    if model_path and os.path.exists(model_path):
        try:
            result = _evaluate_best_model_on_val(cfg, model_path)
            if result is not None:
                return result
        except Exception as e:
            print(f"  [WARN] Direct model evaluation failed: {e}")
            import traceback; traceback.print_exc()

    json_candidates = []
    if hasattr(cfg, 'get_evaluation_summary_path'):
        json_candidates.append(cfg.get_evaluation_summary_path())
    json_candidates.append(
        os.path.join(getattr(cfg, 'DYNAMIC_EVAL_DIR', ''), 'summary_val.json'))

    for json_path in json_candidates:
        if not json_path or not os.path.exists(json_path):
            continue
        try:
            with open(json_path) as f:
                data = json.load(f)
            t_list = list(getattr(cfg, 'PRIMARY_LANDMARKS', [6, 12]))
            c_vals = [float(data[f'val_c_t{t}']) for t in t_list
                      if f'val_c_t{t}' in data and data[f'val_c_t{t}'] is not None
                      and not np.isnan(float(data[f'val_c_t{t}']))]
            if c_vals:
                result = {
                    'val_c': np.mean(c_vals),
                    'val_c_std': np.std(c_vals) if len(c_vals) > 1 else 0,
                    'n_landmarks': len(c_vals),
                }
                for metric, key in [('val_auc1y_t', 'val_auc1y'), ('val_auc2y_t', 'val_auc2y')]:
                    a_vals = [float(data[f'{metric}{t}']) for t in t_list
                              if f'{metric}{t}' in data and data[f'{metric}{t}'] is not None
                              and not np.isnan(float(data[f'{metric}{t}']))]
                    if a_vals:
                        result[key] = np.mean(a_vals)
                        result[f'{key}_std'] = np.std(a_vals) if len(a_vals) > 1 else 0
                print(f"  Loaded proposed model from {json_path}: "
                      f"C={result['val_c']:.4f}±{result['val_c_std']:.4f}")
                return result
        except Exception as e:
            print(f"  [WARN] Failed to parse {json_path}: {e}")

    ckpt_dir = getattr(cfg, 'CHECKPOINT_DIR',
                       os.path.join(getattr(cfg, 'OUTPUT_DIR', ''), 'checkpoints'))
    log_path = os.path.join(ckpt_dir, 'training_log.json')
    if os.path.exists(log_path):
        try:
            with open(log_path) as f:
                log = json.load(f)
            best = log.get('best_score', log.get('best_c_index'))
            if best and float(best) > 0:
                print(f"  Loaded proposed model C-index from training log: {float(best):.4f}")
                return {'val_c': float(best), 'val_c_std': 0, 'n_landmarks': 1}
        except Exception:
            pass

    print("  [INFO] No proposed multimodal evaluation results found")
    return None


def _evaluate_best_model_on_val(cfg, model_path: str,
                                 device: Optional[str] = None,
                                 n_bootstrap: int = 0) -> Optional[Dict]:
    """Evaluate best_model.pth directly on val split at t=1-12 months.

    Computes C-index, AUC@1y, AUC@2y per landmark month.
    Error bars: best (max) vs worst (min) across time points.
    Center value: time-averaged mean across time points.
    """
    from .model import create_model
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"  Evaluating proposed model from {model_path} ...")

    model = create_model(cfg)
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    smart_load_state_dict(model, state_dict, strict=True, verbose=False)
    model = model.to(device)
    model.eval()

    lab_stats, age_scaler = load_normalization_stats(cfg)
    t_list = list(range(1, 13))

    lm_c = []
    lm_auc1y = []
    lm_auc2y = []
    t_with_c = []
    t_with_auc1y = []
    t_with_auc2y = []

    for t in t_list:
        val_dataset = DynamicSurvivalDataset(
            cfg, split='val', fixed_t_month=int(t),
            lab_stats=lab_stats, age_scaler=age_scaler
        )
        if len(val_dataset) == 0:
            continue

        val_loader = DataLoader(
            val_dataset, batch_size=cfg.BATCH_SIZE,
            shuffle=False, num_workers=0, worker_init_fn=worker_init_fn
        )

        all_hazards, all_events, all_times = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                out = model(batch)
                haz_key = 'log_hazard' if 'log_hazard' in out else (
                    'hazard' if 'hazard' in out else 'risk_score')
                all_hazards.append(out[haz_key].cpu().numpy().flatten())
                all_events.append(batch['os_status'].cpu().numpy().flatten())
                all_times.append(batch['os_days'].cpu().numpy().flatten())

        hazards = np.concatenate(all_hazards)
        events = np.concatenate(all_events).astype(bool)
        times = np.concatenate(all_times)

        if events.sum() < 3 or len(hazards) < 10:
            continue

        def _ci(h, tt, e):
            try:
                from lifelines.utils import concordance_index as li_ci
                return li_ci(tt, -h, e)
            except Exception:
                try:
                    from sksurv.metrics import concordance_index_censored
                    return concordance_index_censored(e, tt, h)[0]
                except Exception:
                    return np.nan

        def _auc(h, tt, e, horizon):
            try:
                from .utils import compute_time_dependent_auc, fit_censoring_km
                km = fit_censoring_km(tt, e)
                a = compute_time_dependent_auc(h, tt, e, horizon, km)
                return a if (a is not None and not np.isnan(a)) else np.nan
            except Exception:
                return np.nan

        c_pt = _ci(hazards, times, events)
        a1_pt = _auc(hazards, times, events, 365)
        a2_pt = _auc(hazards, times, events, 730)

        if not np.isnan(c_pt):
            lm_c.append(c_pt)
            t_with_c.append(t)
        if not np.isnan(a1_pt):
            lm_auc1y.append(a1_pt)
            t_with_auc1y.append(t)
        if not np.isnan(a2_pt):
            lm_auc2y.append(a2_pt)
            t_with_auc2y.append(t)

        auc_str = ""
        if not np.isnan(a1_pt):
            auc_str += f", AUC@1y={a1_pt:.4f}"
        if not np.isnan(a2_pt):
            auc_str += f", AUC@2y={a2_pt:.4f}"
        print(f"    t={t}: C={c_pt:.4f}{auc_str}")

    if not lm_c:
        return None

    result = {
        'val_c': float(np.mean(lm_c)),
        'val_c_best': float(np.max(lm_c)),
        'val_c_worst': float(np.min(lm_c)),
        'val_c_std': float(np.std(lm_c)) if len(lm_c) > 1 else 0,
        'n_landmarks': len(lm_c),
    }
    if lm_auc1y:
        result['val_auc1y'] = float(np.mean(lm_auc1y))
        result['val_auc1y_best'] = float(np.max(lm_auc1y))
        result['val_auc1y_worst'] = float(np.min(lm_auc1y))
        result['val_auc1y_std'] = float(np.std(lm_auc1y)) if len(lm_auc1y) > 1 else 0
    if lm_auc2y:
        result['val_auc2y'] = float(np.mean(lm_auc2y))
        result['val_auc2y_best'] = float(np.max(lm_auc2y))
        result['val_auc2y_worst'] = float(np.min(lm_auc2y))
        result['val_auc2y_std'] = float(np.std(lm_auc2y)) if len(lm_auc2y) > 1 else 0

    per_landmark = {}
    for i, t in enumerate(t_with_c):
        per_landmark[t] = {'val_c': lm_c[i], 'val_c_std': 0}
    for i, t in enumerate(t_with_auc1y):
        if t in per_landmark:
            per_landmark[t]['val_auc1y'] = lm_auc1y[i]
            per_landmark[t]['val_auc1y_std'] = 0
    for i, t in enumerate(t_with_auc2y):
        if t in per_landmark:
            per_landmark[t]['val_auc2y'] = lm_auc2y[i]
            per_landmark[t]['val_auc2y_std'] = 0
    result['per_landmark'] = per_landmark

    print(f"  Proposed model: C={result['val_c']:.4f} [{result['val_c_worst']:.4f}-{result['val_c_best']:.4f}]"
          + (f", AUC@1y={result.get('val_auc1y', float('nan')):.4f} [{result.get('val_auc1y_worst', 0):.4f}-{result.get('val_auc1y_best', 0):.4f}]" if 'val_auc1y' in result else "")
          + (f", AUC@2y={result.get('val_auc2y', float('nan')):.4f} [{result.get('val_auc2y_worst', 0):.4f}-{result.get('val_auc2y_best', 0):.4f}]" if 'val_auc2y' in result else ""))
    return result


def plot_benchmark_comparison(df: pd.DataFrame,
                               save_path: Optional[str] = None,
                               multimodal_results: Optional[Dict] = None,
                               ci_col_lower: Optional[str] = None,
                               ci_col_upper: Optional[str] = None,
                               proposed_results: Optional[Dict] = None) -> plt.Figure:
    """Publication-quality benchmark: vertical grouped bar chart with selected baselines.

    Automatically loads proposed multimodal evaluation results from cfg if
    proposed_results is not explicitly provided and can be inferred from df metadata.
    """
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 10,
        'axes.titlesize': 12, 'axes.labelsize': 11,
        'figure.dpi': 150, 'savefig.dpi': 300,
    })

    if df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, 'No benchmark results', ha='center', va='center', fontsize=14)
        if save_path:
            fig.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
        return fig

    # --- Aggregate across landmarks (mean ± std) ---
    agg_data = []
    for model_name, grp in df.groupby('model'):
        c_vals = grp['val_c'].dropna().values
        a1_vals = grp['val_auc1y'].dropna().values if 'val_auc1y' in grp.columns else np.array([])
        a2_vals = grp['val_auc2y'].dropna().values if 'val_auc2y' in grp.columns else np.array([])
        row = {
            'model': model_name,
            'mean_c': float(np.mean(c_vals)) if len(c_vals) > 0 else 0,
            'best_c': float(np.max(c_vals)) if len(c_vals) > 0 else 0,
            'worst_c': float(np.min(c_vals)) if len(c_vals) > 0 else 0,
            'std_c': 0,
            'mean_auc1y': float(np.mean(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'best_auc1y': float(np.max(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'worst_auc1y': float(np.min(a1_vals)) if len(a1_vals) > 0 else np.nan,
            'std_auc1y': 0,
            'mean_auc2y': float(np.mean(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'best_auc2y': float(np.max(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'worst_auc2y': float(np.min(a2_vals)) if len(a2_vals) > 0 else np.nan,
            'std_auc2y': 0,
            'n_landmarks': len(grp),
        }
        agg_data.append(row)

    # Add proposed multimodal from explicit parameter
    if proposed_results:
        agg_data.append({
            'model': 'Proposed Multimodal',
            'mean_c': proposed_results.get('val_c', 0),
            'best_c': proposed_results.get('val_c_best', proposed_results.get('val_c', 0)),
            'worst_c': proposed_results.get('val_c_worst', proposed_results.get('val_c', 0)),
            'std_c': 0,
            'mean_auc1y': proposed_results.get('val_auc1y', np.nan),
            'best_auc1y': proposed_results.get('val_auc1y_best', proposed_results.get('val_auc1y', np.nan)),
            'worst_auc1y': proposed_results.get('val_auc1y_worst', proposed_results.get('val_auc1y', np.nan)),
            'std_auc1y': 0,
            'mean_auc2y': proposed_results.get('val_auc2y', np.nan),
            'best_auc2y': proposed_results.get('val_auc2y_best', proposed_results.get('val_auc2y', np.nan)),
            'worst_auc2y': proposed_results.get('val_auc2y_worst', proposed_results.get('val_auc2y', np.nan)),
            'std_auc2y': 0,
            'n_landmarks': proposed_results.get('n_landmarks', 1),
        })

    # Multimodal results
    if multimodal_results and not proposed_results:
        vals = [v[0] if isinstance(v, (tuple, list)) else v for v in multimodal_results.values()]
        agg_data.append({
            'model': 'Proposed Multimodal', 'mean_c': float(np.mean(vals)),
            'best_c': float(np.max(vals)) if vals else 0,
            'worst_c': float(np.min(vals)) if vals else 0,
            'std_c': 0,
            'mean_auc1y': np.nan, 'best_auc1y': np.nan, 'worst_auc1y': np.nan, 'std_auc1y': 0,
            'mean_auc2y': np.nan, 'best_auc2y': np.nan, 'worst_auc2y': np.nan, 'std_auc2y': 0,
            'n_landmarks': len(vals),
        })

    agg_df = pd.DataFrame(agg_data)

    # --- Filter & rename models for publication ---
    # display_name = method only (modality shown by color in legend)
    keep_map = {
        'MLP [all]':           'MLP',
        'DeepSurv [all]':      'DeepSurv',
        'MLP [omics]':         'MLP',
        'MLP [labs+drugs]':    'MLP',
        'MLP [clinical]':    'MLP',
        'RSF':                 'RSF',
        'GBSA':                'GBSA',
        'GBSA [omics]':        'GBSA',
        'ElasticNet [clinical]':'ElasticNet',
        'ElasticNet [omics]':  'ElasticNet',
        'Proposed Multimodal': 'Proposed',
    }
    modality_of = {
        'MLP [all]':           'all',
        'DeepSurv [all]':      'all',
        'MLP [omics]':         'omics',
        'MLP [labs+drugs]':    'labs_drugs',
        'MLP [clinical]':    'labs_drugs',
        'RSF':                 'labs_drugs',
        'GBSA':                'labs_drugs',
        'GBSA [omics]':        'omics',
        'Proposed Multimodal': 'proposed',
    }
    mask = agg_df['model'].isin(keep_map.keys())
    if mask.sum() == 0:
        print("  [WARN] No models matched filter, showing all")
    else:
        agg_df = agg_df[mask].copy()

    agg_df['display_name'] = agg_df['model'].map(keep_map).fillna(agg_df['model'])
    agg_df['modality_tag'] = agg_df['model'].map(modality_of).fillna('labs_drugs')
    agg_df = agg_df.sort_values('mean_c', ascending=False).reset_index(drop=True)

    # Check if proposed multimodal is actually present
    has_proposed = agg_df['model'].str.contains('Proposed').any()

    # --- Color by modality tag ---
    _color_palette = {
        'proposed':   '#E74C3C',
        'all':        '#E74C3C',
        'omics':      '#9B59B6',
        'labs_drugs': '#2ECC71',
    }
    colors = [_color_palette.get(t, '#2ECC71') for t in agg_df['modality_tag']]
    n_models = len(agg_df)

    # --- Panels ---
    has_auc1y = agg_df['mean_auc1y'].notna().any()
    has_auc2y = agg_df['mean_auc2y'].notna().any()
    n_panels = 1 + int(has_auc1y) + int(has_auc2y)

    # Generous figure width: ~1.5 units per model per panel
    fig_w = max(8, n_models * 1.5 + 2) * n_panels / max(n_panels, 1.5)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 6.5))
    if n_panels == 1:
        axes = [axes]

    x_pos = np.arange(n_models) * 1.1  # extra spacing between bars
    bar_width = 0.65

    def _draw_panel(ax, means, err_lo, err_hi, title, ylabel):
        means = np.array(means, dtype=float)
        err_lo = np.array(err_lo, dtype=float)
        err_hi = np.array(err_hi, dtype=float)
        means = np.nan_to_num(means, nan=0.0)
        err_lo = np.clip(np.nan_to_num(err_lo, nan=0.0), 0, None)
        err_hi = np.clip(np.nan_to_num(err_hi, nan=0.0), 0, None)
        bars = ax.bar(x_pos, means, yerr=[err_lo, err_hi], width=bar_width,
                      color=colors, alpha=0.88, edgecolor='white', linewidth=0.8,
                      capsize=5, error_kw={'linewidth': 1.3, 'capthick': 1.3})
        ax.set_title(title, fontweight='bold', fontsize=14, pad=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.2, linewidth=0.8)
        for i, (v, eh) in enumerate(zip(means, err_hi)):
            if v > 0:
                ax.text(x_pos[i], v + eh + 0.008, f'{v:.3f}', ha='center', va='bottom',
                        fontsize=9, fontweight='bold')
        valid = [float(v) for v in means if v > 0]
        valid_top = [float(v + eh) for v, eh in zip(means, err_hi) if v > 0]
        if valid:
            y_lo = max(0.45, min(valid) - 0.06)
            y_hi = min(1.0, max(valid_top) + 0.04) if valid_top else min(1.0, max(valid) + 0.06)
            ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(agg_df['display_name'], rotation=35, ha='right', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, axis='y', alpha=0.15, linewidth=0.5)
        for i, tag in enumerate(agg_df['modality_tag']):
            if tag == 'proposed':
                bars[i].set_edgecolor('#8B0000')
                bars[i].set_linewidth(2.5)

    def _get_err(df, mean_col, best_col, worst_col):
        m = df[mean_col].fillna(0).values.astype(float)
        if best_col in df.columns and worst_col in df.columns:
            b_raw = df[best_col].values.astype(float)
            w_raw = df[worst_col].values.astype(float)
            b = np.where(np.isnan(b_raw), m, b_raw)
            w = np.where(np.isnan(w_raw), m, w_raw)
            return m, np.clip(m - w, 0, None), np.clip(b - m, 0, None)
        std_col = mean_col.replace('mean_', 'std_')
        if std_col in df.columns:
            s = df[std_col].fillna(0).values.astype(float)
            return m, s, s
        return m, np.zeros(len(m)), np.zeros(len(m))

    m_c, el_c, eh_c = _get_err(agg_df, 'mean_c', 'best_c', 'worst_c')
    _draw_panel(axes[0], m_c, el_c, eh_c, 'C-index', 'C-index')
    panel_idx = 1
    if has_auc1y:
        m_a1, el_a1, eh_a1 = _get_err(agg_df, 'mean_auc1y', 'best_auc1y', 'worst_auc1y')
        _draw_panel(axes[panel_idx], m_a1, el_a1, eh_a1, 'AUC@1y', 'AUC@1y')
        panel_idx += 1
    if has_auc2y:
        m_a2, el_a2, eh_a2 = _get_err(agg_df, 'mean_auc2y', 'best_auc2y', 'worst_auc2y')
        _draw_panel(axes[panel_idx], m_a2, el_a2, eh_a2, 'AUC@2y', 'AUC@2y')

    # Legend — only modality colors (Proposed uses same red as All Modalities)
    from matplotlib.patches import Patch
    legend_elements = []
    present_tags = set(agg_df['modality_tag'])
    if 'proposed' in present_tags or 'all' in present_tags:
        legend_elements.append(Patch(facecolor='#E74C3C', label='All Modalities'))
    if 'omics' in present_tags:
        legend_elements.append(Patch(facecolor='#9B59B6', label='Omics'))
    if 'labs_drugs' in present_tags:
        legend_elements.append(Patch(facecolor='#2ECC71', label='Labs + Drugs'))
    if legend_elements:
        axes[-1].legend(handles=legend_elements, loc='upper right',
                        frameon=True, framealpha=0.9, fontsize=9)

    landmarks_str = ', '.join([str(int(t)) for t in sorted(df['t'].unique())])
    fig.suptitle(f'Benchmark Comparison (Landmarks t = {landmarks_str})',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
        pdf_path = Path(save_path).with_suffix('.pdf')
        fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
        print(f"  Benchmark plot saved: {save_path}")

    return fig

# =============================================================================
# Main
# =============================================================================
if __name__ == '__main__':
    print("Benchmark module loaded.")
    print(f"scikit-survival available: {HAS_SKSURV}")

# =============================================================================
# Ablation Studies
# =============================================================================
# ==================== Inference Ablation ====================

class InferenceAblation:
    """
 Inference-time ablation by zeroing out modalities.
 
 Fast method that doesn't require retraining.
 Uses proper masking to gate modality embeddings.
 """
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = device
    
    def evaluate_with_mask(self, loader: DataLoader, 
                           modality_mask: Dict[str, bool],
                           verbose: bool = False) -> Dict[str, float]:
        """
 Evaluate model with specific modalities masked.
 
 Args:
 loader: Data loader
 modality_mask: Dict mapping modality -> enabled (True/False)
 Keys: 'image', 'labs', 'drugs', 'demographics'
 verbose: Print debug info
 
 Returns:
 Dictionary with metrics
 """
        self.model.eval()
        
        all_hazards = []
        all_times = []
        all_events = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                # Apply masking by zeroing out modality data AND masks
                masked_batch = self._apply_mask(batch, modality_mask)
                masked_batch = to_device(masked_batch, self.device)
                
                # Debug: check first batch
                if verbose and batch_idx == 0:
                    self._debug_batch(masked_batch, modality_mask)
                
                output = self.model(masked_batch)
                hazard = output['risk_score']
                
                all_hazards.extend(hazard.cpu().numpy().flatten())
                all_times.extend(masked_batch['os_days'].cpu().numpy())
                all_events.extend(masked_batch['os_status'].cpu().numpy())
        
        risk = np.array(all_hazards, dtype=float)
        events = np.array(all_events, dtype=int)
        times = np.array(all_times, dtype=float)
        
        c_index = compute_c_index(risk, times, events)

        
        return {
            'c_index': c_index,
            'n_samples': len(all_hazards),
            'n_events': int(np.array(all_events).sum()),
            'hazard_mean': float(np.mean(all_hazards)),
            'hazard_std': float(np.std(all_hazards))
        }
    
    def _debug_batch(self, batch: Dict, modality_mask: Dict[str, bool]):
        """Print debug info for first batch."""
        print(f"\n    [DEBUG] Modality mask: {modality_mask}")
        
        if 'image' in batch:
            img = batch['image']
            img_mask = batch.get('image_mask', None)
            print(f"    [DEBUG] Image: shape={img.shape}, "
                  f"sum={img.sum().item():.4f}, "
                  f"mask_sum={img_mask.sum().item() if img_mask is not None else 'N/A'}")
        
        if 'lab_values' in batch:
            lab = batch['lab_values']
            lab_mask = batch.get('lab_mask', None)
            print(f"    [DEBUG] Labs: shape={lab.shape}, "
                  f"sum={lab.sum().item():.4f}, "
                  f"mask_sum={lab_mask.sum().item() if lab_mask is not None else 'N/A'}")
        
        if 'drug_usage' in batch:
            drug = batch['drug_usage']
            print(f"    [DEBUG] Drugs: shape={drug.shape}, sum={drug.sum().item():.4f}")
        
        if 'demographics' in batch:
            demo = batch['demographics']
            print(f"    [DEBUG] Demographics: shape={demo.shape}, sum={demo.sum().item():.4f}")
    
    def _apply_mask(self, batch: Dict, modality_mask: Dict[str, bool]) -> Dict:
        """
 Apply modality mask to batch by zeroing data and masks.
 
 Supports fine-grained controls:
 - lab_values_only: If False, zero lab_values but keep mask/TSLO/density
 - lab_missingness_only: If False, zero mask/TSLO/density but keep lab_values
 """
        batch = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        # Image (DeepInsight: RNA/Mutation)
        if not modality_mask.get('image', True):
            if 'image' in batch:
                batch['image'] = torch.zeros_like(batch['image'])
            if 'image_mask' in batch:
                batch['image_mask'] = torch.zeros_like(batch['image_mask'])
        
        # Labs (Clinical) - Full ablation
        if not modality_mask.get('labs', True):
            if 'lab_values' in batch:
                batch['lab_values'] = torch.zeros_like(batch['lab_values'])
            if 'lab_mask' in batch:
                batch['lab_mask'] = torch.zeros_like(batch['lab_mask'])
            # Also gate attention/availability masks and auxiliary features
            for k in ['lab_attn_mask', 'lab_obs_mask', 'lab_tslo', 'lab_density', 'lab_any']:
                if k in batch and isinstance(batch[k], torch.Tensor):
                    batch[k] = torch.zeros_like(batch[k])
            if 'lab_attn_mask' in batch and isinstance(batch['lab_attn_mask'], torch.Tensor):
                batch['lab_attn_mask'] = batch['lab_attn_mask'].bool()
        
        # Fine-grained lab ablations
        # Zero only lab values (keep missingness features)
        if not modality_mask.get('lab_values_only', True) and modality_mask.get('labs', True):
            if 'lab_values' in batch:
                batch['lab_values'] = torch.zeros_like(batch['lab_values'])
        
        # Zero only missingness features (keep values)
        if not modality_mask.get('lab_missingness_only', True) and modality_mask.get('labs', True):
            if 'lab_mask' in batch:
                # Keep mask structure but set to ones (observed everywhere) to remove missingness signal
                batch['lab_mask'] = torch.ones_like(batch['lab_mask'])
            for k in ['lab_tslo', 'lab_density', 'lab_any']:
                if k in batch and isinstance(batch[k], torch.Tensor):
                    batch[k] = torch.zeros_like(batch[k])
        
        # Drugs
        if not modality_mask.get('drugs', True):
            if 'drug_usage' in batch:
                batch['drug_usage'] = torch.zeros_like(batch['drug_usage'])
            if 'drug_mask' in batch:
                batch['drug_mask'] = torch.zeros_like(batch['drug_mask'])
            # Also gate attention/availability masks and auxiliary features
            for k in ['drug_attn_mask', 'drug_obs_mask', 'drug_tslo', 'drug_density', 'drug_any']:
                if k in batch and isinstance(batch[k], torch.Tensor):
                    batch[k] = torch.zeros_like(batch[k])
            if 'drug_attn_mask' in batch and isinstance(batch['drug_attn_mask'], torch.Tensor):
                batch['drug_attn_mask'] = batch['drug_attn_mask'].bool()
        
        # Demographics
        if not modality_mask.get('demographics', True):
            if 'demographics' in batch:
                batch['demographics'] = torch.zeros_like(batch['demographics'])
        
        # Handle image channel ablation (expression = channel 0, mutation = channel 1)
        if 'expression' in modality_mask and not modality_mask.get('expression', True):
            if 'image' in batch and batch['image'].shape[1] >= 1:
                batch['image'][:, 0] = 0  # Zero expression channel
        
        if 'mutation' in modality_mask and not modality_mask.get('mutation', True):
            if 'image' in batch and batch['image'].shape[1] >= 2:
                batch['image'][:, 1] = 0  # Zero mutation channel
        
        return batch


def run_inference_ablation(cfg: Config, model: nn.Module,
                           val_loaders: Dict[int, DataLoader],
                           device: str = 'cuda',
                           verbose: bool = False) -> pd.DataFrame:
    """Run comprehensive inference ablation study.

 Tests various modality combinations. Reports NA when n_samples/n_events
 are insufficient at a given t.
 
 Modality names:
 - image: DeepInsight (RNA/Mutation)
 - labs: Clinical lab values
 - drugs: Drug usage
 - demographics: Patient demographics
 """
    ablation = InferenceAblation(model, device)
    min_events = int(getattr(cfg, 'MIN_EVENTS_FOR_METRIC', 3))
    min_samples = int(getattr(cfg, 'MIN_SAMPLES_FOR_METRIC', 10))

    # Define ablation experiments
    # image = DeepInsight (RNA/Mutation), labs = Clinical, drugs = Drugs, demographics = Demographics
    experiments = {
        'Full': {'image': True, 'labs': True, 'drugs': True, 'demographics': False, 'mutation': False},
        'No_Image': {'image': False, 'labs': True, 'drugs': True, 'demographics': False, 'mutation': False},
        'No_Lab': {'image': True, 'labs': False, 'drugs': True, 'demographics': False, 'mutation': False},
        'No_Drug': {'image': True, 'labs': True, 'drugs': False, 'demographics': False, 'mutation': False},
        'Only_Omics': {'image': False, 'labs': False, 'drugs': False, 'demographics': False, 'omics_mlp': True, 'mutation': False},
        'Only_Omics_Image': {'image': True, 'labs': False, 'drugs': False, 'demographics': False, 'omics_mlp': False, 'mutation': False},
        'Only_Lab': {'image': False, 'labs': True, 'drugs': False, 'demographics': False, 'omics_mlp': False, 'mutation': False},
        'Only_Drug': {'image': False, 'labs': False, 'drugs': True, 'demographics': False, 'omics_mlp': False, 'mutation': False},
    }

    def _status(n_samples: int, n_events: int) -> str:
        if n_samples < min_samples:
            return f'low_samples_{n_samples}<{min_samples}'
        if n_events < min_events:
            return f'low_events_{n_events}<{min_events}'
        return 'ok'

    # Baseline (full model) per t
    baseline_c_indices = {}
    baseline_status = {}
    baseline_hazard_stats = {}

    print("\n Computing baseline (Full model)...")
    for t_month, loader in val_loaders.items():
        m = ablation.evaluate_with_mask(loader, experiments['Full'], verbose=verbose)
        ns = int(m.get('n_samples', 0))
        ne = int(m.get('n_events', 0))
        st = _status(ns, ne)
        baseline_status[t_month] = st
        baseline_c_indices[t_month] = float(m.get('c_index', float('nan'))) if st == 'ok' else float('nan')
        baseline_hazard_stats[t_month] = {
            'mean': m.get('hazard_mean', 0),
            'std': m.get('hazard_std', 0)
        }
        print(f"    t={t_month}m: C-index={baseline_c_indices[t_month]:.4f}, "
              f"hazard_mean={m.get('hazard_mean', 0):.4f}, hazard_std={m.get('hazard_std', 0):.4f}")

    results = []

    for exp_name, mask in experiments.items():
        print(f"\n  Running: {exp_name}")
        for t_month, loader in val_loaders.items():
            # Enable verbose for first experiment (after Full) at first t
            do_verbose = verbose and exp_name == 'No_Image' and t_month == list(val_loaders.keys())[0]
            
            m = ablation.evaluate_with_mask(loader, mask, verbose=do_verbose)
            ns = int(m.get('n_samples', 0))
            ne = int(m.get('n_events', 0))
            st = _status(ns, ne)

            c = float(m.get('c_index', float('nan'))) if st == 'ok' else float('nan')
            b = baseline_c_indices.get(t_month, float('nan'))

            delta = (c - b) if (c == c and b == b) else float('nan')
            relative = (delta / b * 100) if (delta == delta and b == b and b != 0) else float('nan')
            
            # Check if hazard changed
            baseline_stats = baseline_hazard_stats.get(t_month, {})
            hazard_changed = abs(m.get('hazard_mean', 0) - baseline_stats.get('mean', 0)) > 1e-6

            results.append({
                'experiment': exp_name,
                't_month': int(t_month),
                'c_index': c,
                'c_index_delta': delta,
                'relative_drop_pct': relative,
                'n_samples': ns,
                'n_events': ne,
                'status': st,
                'baseline_status': baseline_status.get(t_month, 'unknown'),
                'hazard_mean': m.get('hazard_mean', 0),
                'hazard_std': m.get('hazard_std', 0),
                'hazard_changed': hazard_changed,
            })
            
            # Print result
            change_str = "[OK] changed" if hazard_changed else "[MISSING] unchanged"
            print(f"    t={t_month}m: C-index={c:.4f} (delta={delta:+.4f}), hazard {change_str}")

    df = pd.DataFrame(results)
    return df




# ==================== Training Ablation (5-Fold CV) ====================

def _train_single_ablation_fold(
    base_cfg: Config, fold_idx: int,
    train_pids: set, val_pids: set,
    modality_mask: Dict[str, bool],
    exp_name: str,
    device: str, cv_output_dir: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train a single CV fold for ablation with specific modality mask.

    Uses IDENTICAL training settings to benchmark CV folds (_train_single_fold
    in cv.py): same epochs, patience, warmup, min_epoch, optimizer, and
    small-dataset overrides.  Only the modality flags differ.

    Output directory is isolated under ablation_models/ to avoid overwriting
    the main model or other ablation experiments.
    """
    from .dataset import PatientSurvivalDataset
    from .train import PatientLevelTrainer, create_multi_t_val_loaders, apply_small_dataset_overrides
    from .model import create_model

    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')

    fold_cfg = base_cfg.clone()

    # --- Apply modality mask ---
    fold_cfg.USE_IMAGE = modality_mask.get('image', False)
    fold_cfg.USE_LABS = modality_mask.get('labs', False)
    fold_cfg.USE_DRUGS = modality_mask.get('drugs', False)
    fold_cfg.USE_DEMOGRAPHICS = False
    fold_cfg.USE_MUTATION = modality_mask.get('mutation', False)

    is_image_only = (
        fold_cfg.USE_IMAGE and
        not fold_cfg.USE_LABS and
        not fold_cfg.USE_DRUGS and
        not modality_mask.get('omics_mlp', False)
    )
    if is_image_only:
        fold_cfg.IMAGE_PRETRAINED = True

    if not fold_cfg.USE_IMAGE:
        fold_cfg.IMAGE_FREEZE_MODE = 'none'
        fold_cfg.FREEZE_IMAGE_BACKBONE = False

    # --- Set isolated output directory ---
    fold_dir = os.path.join(cv_output_dir, exp_name, f'fold_{fold_idx}')
    from .cv import _set_fold_dirs
    _set_fold_dirs(fold_cfg, fold_dir)
    fold_cfg.create_training_dirs()

    cv_cfg = getattr(base_cfg, 'CV', None)
    if cv_cfg:
        if getattr(cv_cfg, 'PER_FOLD_MAX_EPOCHS', 0) > 0:
            fold_cfg.NUM_EPOCHS = cv_cfg.PER_FOLD_MAX_EPOCHS
        if getattr(cv_cfg, 'PER_FOLD_PATIENCE', 0) > 0:
            fold_cfg.EARLY_STOPPING.PATIENCE = cv_cfg.PER_FOLD_PATIENCE
        if getattr(cv_cfg, 'PER_FOLD_MIN_EPOCH', 0) > 0:
            fold_cfg.EARLY_STOPPING.MIN_EPOCH = cv_cfg.PER_FOLD_MIN_EPOCH

    # Check if already trained (skip if model exists)
    fold_model_path = fold_cfg.get_best_model_path()
    if os.path.exists(fold_model_path) and not getattr(base_cfg, 'FORCE_TRAIN', False):
        if verbose:
            print(f"    [SKIP] {exp_name} fold {fold_idx}: model exists at {fold_model_path}")
        return {
            'fold': fold_idx, 'experiment': exp_name,
            'status': 'ok', 'skipped': True,
            'model_path': fold_model_path,
            'best_epoch': -1, 'best_score': float('nan'),
        }

    # Create datasets with patient subset
    train_dataset = PatientSurvivalDataset(fold_cfg, split='train', patient_subset=train_pids)

    # Apply small-dataset overrides (same as benchmark folds)
    n_fold_patients = len(train_pids)
    if not getattr(fold_cfg, '_small_overrides_applied', False):
        if n_fold_patients < 1000 and getattr(fold_cfg, 'AUTO_TUNE_SMALL_DATASET', True):
            if verbose:
                print(f"    [AUTO-TUNE] Applying small dataset overrides (n={n_fold_patients})")
            apply_small_dataset_overrides(fold_cfg, n_fold_patients)
            fold_cfg._small_overrides_applied = True

    # Save per-fold split for traceability
    fold_split_path = os.path.join(fold_dir, 'fold_split.json')
    with open(fold_split_path, 'w') as f:
        json.dump({
            'fold': fold_idx, 'experiment': exp_name,
            'n_train': len(train_pids), 'n_val': len(val_pids),
            'modality_mask': modality_mask,
            'train_patient_ids': sorted(train_pids),
            'val_patient_ids': sorted(val_pids),
            'settings': {
                'NUM_EPOCHS': fold_cfg.NUM_EPOCHS,
                'PATIENCE': getattr(fold_cfg.EARLY_STOPPING, 'PATIENCE', None) if hasattr(fold_cfg, 'EARLY_STOPPING') else None,
                'MIN_EPOCH': getattr(fold_cfg.EARLY_STOPPING, 'MIN_EPOCH', None) if hasattr(fold_cfg, 'EARLY_STOPPING') else None,
                'WARMUP_EPOCHS': getattr(fold_cfg, 'WARMUP_EPOCHS', None),
                'LEARNING_RATE': getattr(fold_cfg, 'LEARNING_RATE', None),
                'WEIGHT_DECAY': getattr(fold_cfg, 'WEIGHT_DECAY', None),
            },
        }, f, indent=2)

    val_loaders = create_multi_t_val_loaders(fold_cfg, train_dataset, patient_subset=val_pids)

    if modality_mask.get('omics_mlp', False):
        from .model import OmicsOnlyModel
        n_expr = getattr(train_dataset, '_n_genes', 0)
        n_mut = getattr(train_dataset, '_n_mut_genes', 0)
        if n_expr == 0:
            n_expr = getattr(fold_cfg, 'N_GENES', 5000)
        model = OmicsOnlyModel(fold_cfg, n_expr_genes=n_expr, n_mut_genes=n_mut)
    else:
        model = create_model(fold_cfg)

    if fold_cfg.IMAGE_ENCODER in ['resnet18', 'resnet34', 'resnet50'] and fold_cfg.USE_IMAGE:
        param_groups = model.get_parameter_groups(fold_cfg.LEARNING_RATE)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=fold_cfg.WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=fold_cfg.LEARNING_RATE,
            weight_decay=fold_cfg.WEIGHT_DECAY
        )

    trainer = PatientLevelTrainer(
        cfg=fold_cfg, model=model, train_dataset=train_dataset,
        val_loaders=val_loaders, optimizer=optimizer, device=str(device_obj),
        val_patient_subset=val_pids,
    )
    train_results = trainer.train(fit_breslow=True, save_artifacts=True)

    fold_result = {
        'fold': fold_idx, 'experiment': exp_name, 'status': 'ok',
        'best_epoch': trainer.early_stopping.best_epoch,
        'best_score': float(trainer.early_stopping.best_score),
        'model_path': fold_cfg.get_best_model_path(),
        'n_train': len(train_pids), 'n_val': len(val_pids),
    }
    for key in ['val_c_weighted', 'val_auc_1y_avg_landmarks', 'train_c_index']:
        if key in train_results:
            fold_result[key] = float(train_results[key])

    if verbose:
        print(f"    {exp_name} fold {fold_idx}: best_epoch={fold_result['best_epoch']}, "
              f"best_score={fold_result['best_score']:.4f}")

    return fold_result


def _evaluate_ablation_fold_on_heldout(
    base_cfg: Config, fold_model_path: str,
    modality_mask: Dict[str, bool],
    device: str = 'cuda',
) -> Dict[int, Dict[str, float]]:
    """Evaluate a trained ablation fold model on the held-out val split.

    Returns per-landmark C-index and AUC metrics on the original val split
    (never seen during CV training).
    """
    from .model import create_model
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats

    eval_cfg = base_cfg.clone()
    is_omics_mlp = modality_mask.get('omics_mlp', False)
    eval_cfg.USE_IMAGE = modality_mask.get('image', False)
    eval_cfg.USE_LABS = modality_mask.get('labs', False)
    eval_cfg.USE_DRUGS = modality_mask.get('drugs', False)
    eval_cfg.USE_DEMOGRAPHICS = False
    eval_cfg.USE_MUTATION = modality_mask.get('mutation', False)

    is_image_only = (
        eval_cfg.USE_IMAGE and
        not eval_cfg.USE_LABS and
        not eval_cfg.USE_DRUGS and
        not is_omics_mlp
    )
    if is_image_only:
        eval_cfg.IMAGE_PRETRAINED = True

    if not eval_cfg.USE_IMAGE:
        eval_cfg.IMAGE_FREEZE_MODE = 'none'
        eval_cfg.FREEZE_IMAGE_BACKBONE = False

    if is_omics_mlp:
        from .model import OmicsOnlyModel
        from .dataset import PatientSurvivalDataset as _PSD
        _tmp = _PSD(base_cfg, split='val')
        n_expr = getattr(_tmp, '_n_genes', 0)
        n_mut = getattr(_tmp, '_n_mut_genes', 0)
        if n_expr == 0:
            n_expr = getattr(base_cfg, 'N_GENES', 5000)
        model = OmicsOnlyModel(eval_cfg, n_expr_genes=n_expr, n_mut_genes=n_mut)
        del _tmp
    else:
        model = create_model(eval_cfg)
    checkpoint = torch.load(fold_model_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    smart_load_state_dict(model, state_dict, strict=True, verbose=False)
    model = model.to(device)
    model.eval()

    lab_stats, age_scaler = load_normalization_stats(base_cfg)
    t_list = list(base_cfg.PRIMARY_LANDMARKS)

    per_t = {}
    for t in t_list:
        val_dataset = DynamicSurvivalDataset(
            base_cfg, split='val', fixed_t_month=int(t),
            lab_stats=lab_stats, age_scaler=age_scaler
        )
        if len(val_dataset) == 0:
            continue

        val_loader = DataLoader(
            val_dataset, batch_size=base_cfg.BATCH_SIZE,
            shuffle=False, num_workers=0, worker_init_fn=worker_init_fn
        )

        # Run inference
        all_hazards = []
        all_events = []
        all_times = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                out = model(batch)
                # Model returns 'log_hazard' (not 'hazard')
                haz_key = 'log_hazard' if 'log_hazard' in out else (
                    'hazard' if 'hazard' in out else 'risk_score')
                hazard = out[haz_key].cpu().numpy().flatten()
                all_hazards.append(hazard)
                all_events.append(batch['os_status'].cpu().numpy().flatten())
                all_times.append(batch['os_days'].cpu().numpy().flatten())

        hazards = np.concatenate(all_hazards)
        events = np.concatenate(all_events).astype(bool)
        times = np.concatenate(all_times)

        n_events = events.sum()
        if n_events < 3 or len(hazards) < 10:
            continue

        try:
            from lifelines.utils import concordance_index as li_ci
            c = li_ci(times, -hazards, events)
        except Exception:
            try:
                from sksurv.metrics import concordance_index_censored
                c, _, _, _, _ = concordance_index_censored(events, times, hazards)
            except Exception:
                continue

        metrics_t = {'c_index': c, 'n_samples': len(hazards), 'n_events': int(n_events)}

        # AUC@1y, AUC@2y
        try:
            from .utils import compute_time_dependent_auc, fit_censoring_km
            censor_km = fit_censoring_km(times, events)
            auc_1y = compute_time_dependent_auc(hazards, times, events, 365, censor_km)
            if auc_1y is not None and not np.isnan(auc_1y):
                metrics_t['auc_1y'] = float(auc_1y)
            auc_2y = compute_time_dependent_auc(hazards, times, events, 730, censor_km)
            if auc_2y is not None and not np.isnan(auc_2y):
                metrics_t['auc_2y'] = float(auc_2y)
        except Exception:
            pass

        per_t[t] = metrics_t

    return per_t


def run_training_ablation_cv(cfg: Config, device: str = 'cuda',
                              verbose: bool = True) -> pd.DataFrame:
    """Run 5-fold CV training ablation for single-modality experiments.

    Experiments: Image Only, Lab Only, Drug Only.
    Full model results are loaded from the existing evaluation (not retrained).

    Each ablation model is trained in an isolated directory:
      {OUTPUT_DIR}/ablation_models/{exp_name}/fold_{i}/

    Evaluation is performed on the held-out val split (same as benchmark).
    """
    from .dataset import PatientSurvivalDataset
    from .train import set_seed
    from sklearn.model_selection import StratifiedKFold

    set_seed(cfg.RANDOM_SEED)

    # --- Ablation experiments: single-modality only ---
    experiments = {
        'Only_Omics_Image': {'image': True, 'labs': False, 'drugs': False, 'omics_mlp': False, 'mutation': False},
        'Only_Omics':       {'image': False, 'labs': False, 'drugs': False, 'omics_mlp': True, 'mutation': False},
        'Only_Lab':         {'image': False, 'labs': True, 'drugs': False, 'omics_mlp': False, 'mutation': False},
        'Only_Drug':        {'image': False, 'labs': False, 'drugs': True, 'omics_mlp': False, 'mutation': False},
    }

    # --- Load or create CV splits (reuse benchmark splits if available) ---
    cv_dir = os.path.join(cfg.OUTPUT_DIR, 'cv')
    splits_path = os.path.join(cv_dir, 'cv_splits.json')

    if os.path.exists(splits_path):
        with open(splits_path) as f:
            splits_data = json.load(f)
        n_folds = splits_data.get('n_folds', 5)
        folds = splits_data['folds']
        print(f"  Reusing {n_folds} CV folds from {splits_path}")
    else:
        # Generate splits
        n_folds = getattr(getattr(cfg, 'CV', None), 'N_FOLDS', 5) if hasattr(cfg, 'CV') else 5
        seed = getattr(getattr(cfg, 'CV', None), 'RANDOM_SEED', 42) if hasattr(cfg, 'CV') else 42

        full_train = PatientSurvivalDataset(cfg, split='train')
        patient_ids = np.array(full_train.patient_ids)
        events = np.array(full_train.os_status_original).astype(int)

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = []
        for train_idx, val_idx in skf.split(np.zeros(len(patient_ids)), events):
            folds.append({
                'train_pids': patient_ids[train_idx].tolist(),
                'val_pids': patient_ids[val_idx].tolist(),
            })

        os.makedirs(cv_dir, exist_ok=True)
        with open(splits_path, 'w') as f:
            json.dump({'n_folds': n_folds, 'seed': seed, 'folds': folds}, f, indent=2)
        print(f"  Generated {n_folds} CV folds -> {splits_path}")

    # --- Ablation output root (isolated from main model) ---
    ablation_cv_dir = os.path.join(cfg.OUTPUT_DIR, 'ablation_models')
    os.makedirs(ablation_cv_dir, exist_ok=True)

    cv_cfg_obj = getattr(cfg, 'CV', None)
    eff_epochs = getattr(cv_cfg_obj, 'PER_FOLD_MAX_EPOCHS', 0) if cv_cfg_obj else 0
    eff_patience = getattr(cv_cfg_obj, 'PER_FOLD_PATIENCE', 0) if cv_cfg_obj else 0
    eff_min_epoch = getattr(cv_cfg_obj, 'PER_FOLD_MIN_EPOCH', 0) if cv_cfg_obj else 0
    if eff_epochs == 0:
        eff_epochs = cfg.NUM_EPOCHS
    if eff_patience == 0:
        eff_patience = getattr(cfg.EARLY_STOPPING, 'PATIENCE', cfg.EARLY_STOPPING_PATIENCE) if hasattr(cfg, 'EARLY_STOPPING') else getattr(cfg, 'EARLY_STOPPING_PATIENCE', 80)
    print(f"\n  Training settings (SAME as benchmark CV folds):")
    print(f"    NUM_EPOCHS     = {eff_epochs}")
    print(f"    PATIENCE        = {eff_patience}")
    print(f"    MIN_EPOCH       = {eff_min_epoch}")
    print(f"    WARMUP_EPOCHS   = {getattr(cfg, 'WARMUP_EPOCHS', 'N/A')}")
    print(f"    LEARNING_RATE   = {getattr(cfg, 'LEARNING_RATE', 'N/A')}")
    print(f"    WEIGHT_DECAY    = {getattr(cfg, 'WEIGHT_DECAY', 'N/A')}")

    # --- Train single-modality models with CV ---
    all_results = []

    for exp_name, mask in experiments.items():
        print(f"\n{'='*60}")
        print(f"  ABLATION: {exp_name} ({n_folds}-fold CV)")
        active = [k for k, v in mask.items() if v]
        print(f"  Active modalities: {active}")
        print(f"{'='*60}")

        fold_models = []

        for fold_idx, fold_info in enumerate(folds):
            train_pids = set(str(p) for p in fold_info['train_pids'])
            val_pids = set(str(p) for p in fold_info['val_pids'])

            fold_result = _train_single_ablation_fold(
                cfg, fold_idx, train_pids, val_pids,
                mask, exp_name, device, ablation_cv_dir, verbose
            )
            fold_models.append(fold_result)

        # --- Evaluate each fold on held-out val split ---
        print(f"\n  Evaluating {exp_name} on held-out val split...")
        for fold_result in fold_models:
            model_path = fold_result.get('model_path', '')
            if not model_path or not os.path.exists(model_path):
                continue

            per_t = _evaluate_ablation_fold_on_heldout(cfg, model_path, mask, device)

            for t, metrics in per_t.items():
                all_results.append({
                    'experiment': exp_name,
                    'fold': fold_result['fold'],
                    't': int(t),
                    'c_index': metrics['c_index'],
                    'auc_1y': metrics.get('auc_1y', np.nan),
                    'auc_2y': metrics.get('auc_2y', np.nan),
                    'n_samples': metrics['n_samples'],
                    'n_events': metrics['n_events'],
                })

    df = pd.DataFrame(all_results)
    return df


# ==================== Main Entry Point ====================

def run_modality_ablation(cfg: Config, mode: str = 'training',
                          device: str = 'cuda',
                          verbose: bool = False) -> Dict[str, Any]:
    """Run modality ablation study.

    Trains single-modality models (Image Only, Lab Only, Drug Only) using
    5-fold CV, then evaluates on the held-out val split.
    Full model results are loaded directly from evaluate step (not retrained).

    Args:
        cfg: Configuration
        mode: Only 'training' is supported (kept for API compat)
        device: Device string
        verbose: Print debug info

    Returns:
        Dictionary with 'training_ablation' DataFrame
    """
    print("\n" + "=" * 80)
    print("MODALITY ABLATION STUDY (5-Fold CV Training)")
    print("=" * 80)

    set_seed(cfg.RANDOM_SEED)

    if hasattr(cfg, 'validate'):
        cfg.validate('train')

    ablation_dir = (cfg.get_ablation_dir() if hasattr(cfg, 'get_ablation_dir')
                    else getattr(cfg, 'ABLATION_DIR',
                                 os.path.join(getattr(cfg, 'RESULTS_DIR', 'results'), 'ablation')))
    os.makedirs(ablation_dir, exist_ok=True)

    print("\n  Loading Full (proposed) model results...")
    proposed = _load_proposed_multimodal_results(cfg)

    if proposed is not None:
        full_c = proposed['val_c']
        full_c_std = proposed.get('val_c_std', 0)
        full_auc1y = proposed.get('val_auc1y', np.nan)
        full_auc1y_std = proposed.get('val_auc1y_std', 0)
        full_auc2y = proposed.get('val_auc2y', np.nan)
        full_auc2y_std = proposed.get('val_auc2y_std', 0)
        full_per_landmark = proposed.get('per_landmark', {})
        full_per_fold_raw = proposed.get('per_fold_raw', None)
        print(f"  Full model: C={full_c:.4f}±{full_c_std:.4f} [{proposed.get('val_c_worst',full_c):.4f}-{proposed.get('val_c_best',full_c):.4f}]")
    else:
        print("  [WARN] Could not load Full model results!")
        full_c = full_auc1y = full_auc2y = float('nan')
        full_c_std = full_auc1y_std = full_auc2y_std = 0
        full_per_landmark = {}
        full_per_fold_raw = None

    # --- Step 2: Train single-modality models with 5-fold CV ---
    print("\n  Training single-modality ablation models...")
    cv_df = run_training_ablation_cv(cfg, device=device, verbose=verbose)

    if len(cv_df) == 0:
        print("  [WARN] No ablation results generated")
        return {'training_ablation': pd.DataFrame()}

    cv_df.to_csv(os.path.join(ablation_dir, 'training_ablation_cv.csv'), index=False)

    agg_records = []
    for (exp, t), grp in cv_df.groupby(['experiment', 't']):
        c_vals = grp['c_index'].dropna()
        if len(c_vals)==0: continue
        rec = {
            'experiment': exp,
            't': int(t),
            'c_index': float(np.mean(c_vals)),
            'c_index_std': float(np.std(c_vals)) if len(c_vals) > 1 else 0,
            'n_folds': len(c_vals),
            'n_samples_avg': grp['n_samples'].mean() if 'n_samples' in grp else 0,
        }
        for acol in ['auc_1y', 'auc_2y']:
            if acol in grp.columns:
                avals = grp[acol].dropna()
                rec[acol] = float(np.mean(avals)) if len(avals) > 0 else np.nan
                rec[f'{acol}_std'] = float(np.std(avals)) if len(avals) > 1 else 0
        agg_records.append(rec)

    agg_df = pd.DataFrame(agg_records)

    t_list = list(cfg.PRIMARY_LANDMARKS) if hasattr(cfg, 'PRIMARY_LANDMARKS') else sorted(agg_df['t'].unique())
    for t in t_list:
        plm = full_per_landmark.get(t, {})
        agg_df = pd.concat([agg_df, pd.DataFrame([{
            'experiment': 'Full',
            't': int(t),
            'c_index': plm.get('val_c', full_c),
            'c_index_std': 0,
            'auc_1y': plm.get('val_auc1y', full_auc1y),
            'auc_1y_std': 0,
            'auc_2y': plm.get('val_auc2y', full_auc2y),
            'auc_2y_std': 0,
            'n_folds': 1,
            'n_samples_avg': 0,
        }])], ignore_index=True)

    summary_records = []
    for exp, grp in agg_df.groupby('experiment'):
        if exp == 'Full':
            if full_per_fold_raw and len(full_per_fold_raw) >= 2:
                fold_c = np.array([r['val_c_avg'] for r in full_per_fold_raw
                                   if not np.isnan(r.get('val_c_avg', np.nan))])
                c_vals = fold_c if len(fold_c) >= 2 else grp['c_index'].dropna().values
                mean_c = float(np.mean(c_vals)) if len(c_vals) > 0 else np.nan
                std_c = float(np.std(c_vals)) if len(c_vals) > 1 else 0
            else:
                c_vals = grp['c_index'].dropna().values
                mean_c = float(np.mean(c_vals)) if len(c_vals) > 0 else np.nan
                std_c = full_c_std
        else:
            fold_means = []
            for fold_id in cv_df[cv_df['experiment'] == exp]['fold'].unique():
                fold_data = cv_df[(cv_df['experiment'] == exp) & (cv_df['fold'] == fold_id)]
                fc = fold_data['c_index'].dropna().values
                if len(fc) > 0:
                    fold_means.append(float(np.mean(fc)))
            c_vals = np.array(fold_means) if fold_means else grp['c_index'].dropna().values
            mean_c = float(np.mean(c_vals)) if len(c_vals) > 0 else np.nan
            std_c = float(np.std(c_vals)) if len(c_vals) > 1 else 0
        delta = mean_c - full_c if not np.isnan(full_c) else float('nan')
        ci_lo = mean_c - std_c if std_c > 0 else np.nan
        ci_hi = mean_c + std_c if std_c > 0 else np.nan
        rec = {
            'experiment': exp,
            'c_index': mean_c,
            'c_index_lower': ci_lo,
            'c_index_upper': ci_hi,
            'c_index_best': float(np.max(c_vals)) if len(c_vals) > 0 else np.nan,
            'c_index_worst': float(np.min(c_vals)) if len(c_vals) > 0 else np.nan,
            'c_index_std': std_c,
            'c_index_delta': delta,
            'relative_drop_pct': (delta / full_c * 100) if (not np.isnan(full_c) and full_c > 0) else float('nan'),
        }
        for acol in ['auc_1y', 'auc_2y']:
            if acol in grp.columns:
                if exp == 'Full' and full_per_fold_raw and len(full_per_fold_raw) >= 2:
                    auc_key = 'val_auc_1y_avg' if acol == 'auc_1y' else 'val_auc_2y_avg'
                    fold_auc = np.array([r[auc_key] for r in full_per_fold_raw
                                         if not np.isnan(r.get(auc_key, np.nan))])
                    if len(fold_auc) > 0:
                        avals = fold_auc
                        a_std = float(np.std(avals)) if len(avals) > 1 else 0
                    else:
                        avals = grp[acol].dropna().values
                        a_std = 0.0
                elif exp == 'Full':
                    avals = grp[acol].dropna().values
                    a_std = full_auc1y_std if acol == 'auc_1y' else full_auc2y_std
                else:
                    afold_means = []
                    for fold_id in cv_df[cv_df['experiment'] == exp]['fold'].unique():
                        fold_data = cv_df[(cv_df['experiment'] == exp) & (cv_df['fold'] == fold_id)]
                        if acol in fold_data.columns:
                            fa = fold_data[acol].dropna().values
                            if len(fa) > 0:
                                afold_means.append(float(np.mean(fa)))
                    avals = np.array(afold_means) if afold_means else grp[acol].dropna().values
                    a_std = float(np.std(avals)) if len(avals) > 1 else 0
                rec[acol] = float(np.mean(avals)) if len(avals) > 0 else np.nan
                rec[f'{acol}_lower'] = rec[acol] - a_std if a_std > 0 else np.nan
                rec[f'{acol}_upper'] = rec[acol] + a_std if a_std > 0 else np.nan
                rec[f'{acol}_std'] = a_std
        summary_records.append(rec)

    summary_df = pd.DataFrame(summary_records).sort_values('c_index', ascending=False)
    summary_df.to_csv(os.path.join(ablation_dir, 'training_ablation_summary.csv'), index=False)
    agg_df.to_csv(os.path.join(ablation_dir, 'training_ablation_per_landmark.csv'), index=False)

    results = {'training_ablation': summary_df, 'per_landmark': agg_df, 'cv_raw': cv_df}

    # Print summary
    _print_ablation_summary(results, 'training')

    # Generate plots
    _generate_ablation_plots(results, ablation_dir, 'training', cfg)

    # Save metadata
    cv_cfg_obj = getattr(cfg, 'CV', None)
    meta = {
        'mode': 'training_cv',
        'n_folds': len(set(cv_df['fold'])) if len(cv_df) > 0 else 0,
        'experiments': ['Full', 'Only_Omics_Image', 'Only_Omics', 'Only_Lab', 'Only_Drug'],
        'full_model_source': 'evaluate_step',
        'ablation_dir': ablation_dir,
        'training_settings_identical_to_benchmark_cv': True,
        'settings': {
            'NUM_EPOCHS': getattr(cv_cfg_obj, 'PER_FOLD_MAX_EPOCHS', cfg.NUM_EPOCHS) if cv_cfg_obj else cfg.NUM_EPOCHS,
            'PATIENCE': getattr(cv_cfg_obj, 'PER_FOLD_PATIENCE', 0) if cv_cfg_obj else getattr(cfg, 'EARLY_STOPPING_PATIENCE', 80),
            'MIN_EPOCH': getattr(cv_cfg_obj, 'PER_FOLD_MIN_EPOCH', 0) if cv_cfg_obj else 0,
            'WARMUP_EPOCHS': getattr(cfg, 'WARMUP_EPOCHS', None),
            'LEARNING_RATE': getattr(cfg, 'LEARNING_RATE', None),
            'WEIGHT_DECAY': getattr(cfg, 'WEIGHT_DECAY', None),
        },
    }
    with open(os.path.join(ablation_dir, 'summary.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Results saved to: {ablation_dir}")
    return results


def _print_ablation_summary(results: Dict, mode: str):
    """Print ablation summary."""
    print("\n" + "=" * 80)
    print("ABLATION SUMMARY")
    print("=" * 80)

    df = results['training_ablation']
    if len(df) == 0:
        print("  No results available.")
        return

    has_auc1 = 'auc_1y' in df.columns and df['auc_1y'].notna().any()
    has_auc2 = 'auc_2y' in df.columns and df['auc_2y'].notna().any()

    header = f"  {'Experiment':<16s} {'C-index':>8s} {'±std':>6s} {'ΔC':>8s}"
    if has_auc1:
        header += f" {'AUC@1y':>8s}"
    if has_auc2:
        header += f" {'AUC@2y':>8s}"
    print(f"\n{header}")
    print("  " + "-" * (len(header) - 2))

    for _, row in df.iterrows():
        c = row.get('c_index', float('nan'))
        std = row.get('c_index_std', 0)
        delta = row.get('c_index_delta', float('nan'))
        d_str = f'{delta:+8.4f}' if not np.isnan(delta) else '     N/A'
        line = f"  {row['experiment']:<16s} {c:8.4f} {std:6.4f} {d_str}"
        if has_auc1:
            a1 = row.get('auc_1y', float('nan'))
            line += f" {a1:8.4f}" if not np.isnan(a1) else "      N/A"
        if has_auc2:
            a2 = row.get('auc_2y', float('nan'))
            line += f" {a2:8.4f}" if not np.isnan(a2) else "      N/A"
        print(line)


def _generate_ablation_plots(results: Dict, output_dir: str, mode: str, cfg: Config):
    """Generate ablation plots: 2-panel bar chart (C-index + AUC@1y) and delta bar."""
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    # Clean up stale plots from previous runs (e.g. ablation_c_index_vs_t)
    import glob as _glob
    for old_file in _glob.glob(os.path.join(plot_dir, 'ablation_*.png')) + \
                     _glob.glob(os.path.join(plot_dir, 'ablation_*.pdf')):
        try:
            os.remove(old_file)
        except OSError:
            pass

    df = results['training_ablation']
    if len(df) == 0:
        return

    color_map = {
        'Full': '#E74C3C',
        'Only_Omics_Image': '#9B59B6',
        'Only_Omics': '#F39C12',
        'Only_Lab': '#2ECC71',
        'Only_Drug': '#3498DB',
    }
    display_names = {
        'Full': 'Proposed (Full)',
        'Only_Omics_Image': 'DeepInsight Image',
        'Only_Omics': 'Expression MLP',
        'Only_Lab': 'Lab Only',
        'Only_Drug': 'Drug Only',
    }

    order = ['Full', 'Only_Omics_Image', 'Only_Omics', 'Only_Lab', 'Only_Drug']
    df_plot = df.set_index('experiment').reindex(order).dropna(subset=['c_index'])
    labels = [display_names.get(e, e) for e in df_plot.index]
    colors = [color_map.get(e, '#888888') for e in df_plot.index]

    # =====================================================================
    # 1. Multi-panel bar chart: C-index + AUC@1y + AUC@2y
    # =====================================================================
    has_auc1y = 'auc_1y' in df_plot.columns and df_plot['auc_1y'].notna().any()
    has_auc2y = 'auc_2y' in df_plot.columns and df_plot['auc_2y'].notna().any()
    n_panels = 1 + int(has_auc1y) + int(has_auc2y)

    fig_w = max(6, len(df_plot) * 1.6 + 1) * n_panels / max(n_panels, 1.3)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 6.5))
    if n_panels == 1:
        axes = [axes]

    x_pos = np.arange(len(df_plot))
    bar_w = 0.6

    def _draw_ablation_panel(ax, means, err_lo, err_hi, title, ylabel):
        means = np.array(means, dtype=float)
        err_lo = np.clip(np.nan_to_num(np.array(err_lo, dtype=float), nan=0.0), 0, None)
        err_hi = np.clip(np.nan_to_num(np.array(err_hi, dtype=float), nan=0.0), 0, None)
        bars = ax.bar(x_pos, means, yerr=[err_lo, err_hi], width=bar_w,
                      color=colors, alpha=0.88, edgecolor='white', linewidth=0.8,
                      capsize=5, error_kw={'linewidth': 1.3, 'capthick': 1.3})
        ax.set_title(title, fontweight='bold', fontsize=13, pad=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.2, linewidth=0.8)
        for i, (v, eh) in enumerate(zip(means, err_hi)):
            if not np.isnan(v) and v > 0:
                ax.text(x_pos[i], v + eh + 0.005, f'{v:.3f}', ha='center',
                        va='bottom', fontsize=8, fontweight='bold')
        valid = [float(v) for v in means if not np.isnan(v) and v > 0]
        valid_top = [float(v + eh) for v, eh in zip(means, err_hi) if not np.isnan(v) and v > 0]
        if valid:
            y_hi = min(1.0, max(valid_top) + 0.04) if valid_top else min(1.0, max(valid) + 0.06)
            ax.set_ylim(max(0.45, min(valid) - 0.05), y_hi)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8, rotation=35, ha='right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, axis='y', alpha=0.15, linewidth=0.5)
        if 'Full' in df_plot.index:
            idx_full = list(df_plot.index).index('Full')
            bars[idx_full].set_edgecolor('#8B0000')
            bars[idx_full].set_linewidth(2.5)

    def _get_ablation_err(df_p, mean_col, lower_col, upper_col):
        m = df_p[mean_col].values.astype(float)
        if lower_col in df_p.columns and upper_col in df_p.columns:
            lo_raw = df_p[lower_col].values.astype(float)
            hi_raw = df_p[upper_col].values.astype(float)
            el = np.where(np.isnan(lo_raw), 0, np.clip(m - lo_raw, 0, None))
            eh = np.where(np.isnan(hi_raw), 0, np.clip(hi_raw - m, 0, None))
            return el, eh
        return np.zeros(len(m)), np.zeros(len(m))

    el_c, eh_c = _get_ablation_err(df_plot, 'c_index', 'c_index_lower', 'c_index_upper')
    _draw_ablation_panel(axes[0], df_plot['c_index'].values, el_c, eh_c, 'C-index', 'C-index')

    if has_auc1y:
        el_a1, eh_a1 = _get_ablation_err(df_plot, 'auc_1y', 'auc_1y_lower', 'auc_1y_upper')
        _draw_ablation_panel(axes[1], df_plot['auc_1y'].fillna(0).values, el_a1, eh_a1, 'AUC@1y', 'AUC@1y')

    if has_auc2y:
        panel_idx = 1 + int(has_auc1y)
        el_a2, eh_a2 = _get_ablation_err(df_plot, 'auc_2y', 'auc_2y_lower', 'auc_2y_upper')
        _draw_ablation_panel(axes[panel_idx], df_plot['auc_2y'].fillna(0).values, el_a2, eh_a2, 'AUC@2y', 'AUC@2y')

    # No legend — color meaning is self-evident from x-axis labels
    fig.suptitle('Modality Ablation: Single-Modality vs Full Model (Mean ± Std across Folds)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0, 0.02, 1, 0.98])
    plt.savefig(os.path.join(plot_dir, 'ablation_modality_comparison.png'),
                dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(plot_dir, 'ablation_modality_comparison.pdf'),
                bbox_inches='tight', facecolor='white')
    plt.close()

    # =====================================================================
    # 2. Delta C-index bar chart (fix label overlap: place text inside bar)
    # =====================================================================
    single_only = df[df['experiment'] != 'Full'].copy()
    if len(single_only) > 0 and 'c_index_delta' in single_only.columns:
        fig, ax = plt.subplots(figsize=(8, 4))

        single_only = single_only.sort_values('c_index_delta', ascending=True)
        labels_delta = [display_names.get(e, e) for e in single_only['experiment']]
        colors_delta = [color_map.get(e, '#888888') for e in single_only['experiment']]

        y_pos = np.arange(len(single_only))
        bars = ax.barh(y_pos, single_only['c_index_delta'].values,
                       color=colors_delta, alpha=0.85, edgecolor='white', height=0.55)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_delta, fontsize=11)
        ax.axvline(0, color='black', linestyle='-', linewidth=0.8)
        ax.set_xlabel('ΔC-index (vs Full Model)', fontsize=12)
        ax.set_title('Single-Modality Performance Drop', fontsize=13, fontweight='bold')

        # Place value label inside or outside bar to avoid y-axis overlap
        for i, val in enumerate(single_only['c_index_delta'].values):
            if not np.isnan(val):
                # Place text inside bar (right-aligned) for negative bars
                bar_width = abs(val)
                if bar_width > 0.06:
                    # Enough room inside bar
                    ax.text(val / 2, i, f'{val:+.4f}', va='center', ha='center',
                            fontsize=10, fontweight='bold', color='white')
                else:
                    # Small bar → place text outside
                    x = val - 0.005 if val < 0 else val + 0.005
                    ax.text(x, i, f'{val:+.4f}', va='center', fontsize=10,
                            ha='right' if val < 0 else 'left')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, axis='x', alpha=0.2)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'ablation_delta_ci.png'),
                    dpi=600, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(plot_dir, 'ablation_delta_ci.pdf'),
                    bbox_inches='tight', facecolor='white')
        plt.close()

    # No per-landmark line plot (only 2 landmarks, not informative)

    print(f"  Plots saved to: {plot_dir}")

# ==================== CLI ====================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ablation study')
    parser.add_argument('--max_t', type=int, default=18)
    parser.add_argument('--mode', type=str, default='inference',
                       choices=['inference', 'training'])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--verbose', action='store_true', help='Print debug info')
    
    args = parser.parse_args()
    
    cfg = Config(landmark_months=args.max_t, dynamic_mode=True)
    cfg.create_dirs()
    
    results = run_modality_ablation(cfg, mode=args.mode, device=args.device, 
                                    verbose=args.verbose)
    
    print("\nAblation complete!")

# =============================================================================
# Pathway Enrichment Analysis
# =============================================================================

# =============================================================================
# MM-Relevant Pathway Keywords
# =============================================================================
MM_RELEVANT_KEYWORDS = {
    'upr_stress': [
        'unfolded protein', 'upr', 'er stress', 'endoplasmic reticulum',
        'ire1', 'xbp1', 'atf6', 'atf4', 'perk', 'eif2',
        'chaperone', 'heat shock', 'hsp', 'protein folding', 'misfolded',
        'proteasome', 'ubiquitin', 'erad', 'calnexin', 'calreticulin'
    ],
    'plasma_cell': [
        'plasma cell', 'b cell', 'immunoglobulin', 'antibody', 'secretion',
        'protein export', 'glycosylation', 'n-glycan', 'golgi', 'secretory'
    ],
    'cell_cycle_apoptosis': [
        'apoptosis', 'apoptotic', 'cell cycle', 'cell death', 'p53',
        'bcl', 'caspase', 'dna damage', 'dna repair', 'checkpoint',
        'mitotic', 'mitosis', 'g1/s', 'g2/m', 'myc', 'e2f'
    ],
    'signaling': [
        'nfkb', 'nf-kb', 'kappa b', 'jak', 'stat', 'mapk',
        'pi3k', 'akt', 'mtor', 'wnt', 'notch', 'hedgehog',
        'ras', 'raf', 'mek', 'erk', 'interferon'
    ],
    'bone_microenvironment': [
        'osteoclast', 'osteoblast', 'bone', 'rank', 'rankl',
        'cytokine', 'interleukin', 'il-6', 'il6', 'tnf', 'tgf',
        'inflammation', 'inflammatory', 'hypoxia', 'vegf'
    ]
}

CATEGORY_COLORS = {
    'upr_stress': '#E74C3C',
    'plasma_cell': '#3498DB',
    'cell_cycle_apoptosis': '#9B59B6',
    'signaling': '#2ECC71',
    'bone_microenvironment': '#F39C12',
    'other': '#95A5A6'
}


# =============================================================================
# Utility Functions
# =============================================================================
def classify_pathway(term):
    """Classify pathway into MM-relevant categories"""
    term_lower = str(term).lower().replace('_', ' ').replace('-', ' ')
    for category, keywords in MM_RELEVANT_KEYWORDS.items():
        for kw in keywords:
            if kw in term_lower:
                return category
    return 'other'


def wrap_label(text, width=40):
    return "\n".join(textwrap.wrap(str(text), width=width))


def parse_overlap(overlap_str):
    if not isinstance(overlap_str, str):
        return np.nan, np.nan
    m = re.match(r"(\d+)/(\d+)", overlap_str)
    if m:
        return int(m.group(1)), int(m.group(2))
    return np.nan, np.nan


# =============================================================================
# Data Loading
# =============================================================================
def load_gene_importance(filepath, gene_col='gene_name', score_col='mean_attr'):
    """
 Load gene importance scores from CSV
 
 Parameters
 ----------
 filepath: str
 Path to gene importance CSV
 gene_col: str
 Column name for gene symbols
 score_col: str
 Column name for importance scores
 
 Returns
 -------
 df: DataFrame
 Gene importance data
 rnk: Series
 Ranked gene scores for GSEA (gene -> score)
 """
    df = pd.read_csv(filepath)
    
    # Find columns flexibly
    gene_col_actual = None
    score_col_actual = None
    
    for col in df.columns:
        if gene_col.lower() in col.lower():
            gene_col_actual = col
        if score_col.lower() in col.lower():
            score_col_actual = col
    
    if gene_col_actual is None:
        raise ValueError(f"Cannot find gene column matching '{gene_col}'")
    if score_col_actual is None:
        raise ValueError(f"Cannot find score column matching '{score_col}'")
    
    # Clean data
    df_clean = df[[gene_col_actual, score_col_actual]].copy()
    df_clean.columns = ['gene', 'score']
    df_clean['gene'] = df_clean['gene'].astype(str).str.strip().str.upper()
    df_clean['score'] = pd.to_numeric(df_clean['score'], errors='coerce')
    df_clean = df_clean.dropna()
    
    # Remove duplicates (keep max absolute score)
    df_clean['abs_score'] = df_clean['score'].abs()
    df_clean = df_clean.sort_values('abs_score', ascending=False)
    df_clean = df_clean.drop_duplicates(subset=['gene'], keep='first')
    df_clean = df_clean.drop(columns=['abs_score'])
    
    # Create ranking series
    rnk = pd.Series(df_clean['score'].values, index=df_clean['gene'].values)
    rnk = rnk.sort_values(ascending=False)
    
    return df_clean, rnk


# =============================================================================
# ORA Analysis
# =============================================================================
def run_ora(gene_list, library):
    """Run ORA using Enrichr"""
    if not HAS_GSEAPY:
        return None
    
    try:
        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=library,
            organism='Human',
            outdir=None,
            cutoff=1.0
        )
        res = enr.results
    except Exception as e:
        print(f"  ORA failed for {library}: {e}")
        return None
    
    if res is None or len(res) == 0:
        return None
    
    res = res.copy()
    res['Library'] = library
    
    # Parse overlap
    if 'Overlap' in res.columns:
        overlaps = res['Overlap'].apply(parse_overlap)
        res['OverlapK'] = [x[0] for x in overlaps]
        res['SetSize'] = [x[1] for x in overlaps]
        res['GeneRatio'] = res['OverlapK'] / res['SetSize']
    
    # Standardize FDR
    for col in ['Adjusted P-value', 'FDR', 'q-value']:
        if col in res.columns:
            res['FDR'] = pd.to_numeric(res[col], errors='coerce')
            break
    
    res['neglog10FDR'] = -np.log10(res['FDR'].replace(0, 1e-300))
    res['Category'] = res['Term'].apply(classify_pathway)
    
    return res


# =============================================================================
# GSEA Analysis
# =============================================================================
def run_gsea(rnk, library, out_dir, nperm=1000):
    """Run pre-ranked GSEA"""
    if not HAS_GSEAPY:
        return None, None
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Add small random noise to break ties (fixes duplicate values warning)
    rnk_noisy = rnk.copy()
    np.random.seed(42)
    noise = np.random.uniform(-1e-10, 1e-10, size=len(rnk_noisy))
    rnk_noisy = rnk_noisy + noise
    rnk_noisy = rnk_noisy.sort_values(ascending=False)
    
    try:
        pre = gp.prerank(
            rnk=rnk_noisy,
            gene_sets=library,
            processes=4,
            permutation_num=nperm,
            min_size=10,
            max_size=500,
            outdir=out_dir,
            seed=42,
            verbose=False
        )
        res = pre.res2d.copy()
    except Exception as e:
        print(f"  GSEA failed for {library}: {e}")
        return None, None
    
    if res is None or len(res) == 0:
        return None, None
    
    # Use Term column as index
    if 'Term' in res.columns:
        res.index = res['Term'].astype(str)
    
    res['Library'] = library
    res['Category'] = res.index.map(classify_pathway)
    
    # Standardize columns
    for col in ['FDR q-val', 'fdr', 'FDR']:
        if col in res.columns:
            res['fdr'] = pd.to_numeric(res[col], errors='coerce').fillna(1.0)
            break
    
    for col in ['NES', 'nes']:
        if col in res.columns:
            res['nes'] = pd.to_numeric(res[col], errors='coerce').fillna(0.0)
            break
    
    res['neglog10FDR'] = -np.log10(res['fdr'].replace(0, 1e-300))
    
    return pre, res


# =============================================================================
# Visualization
# =============================================================================
def plot_ora_dotplot(res, title, save_path, top_n=20, fdr_thresh=0.25, style=None):
    """Plot ORA results as dotplot.

    Color encoding:
    - low FDR  -> blue
    - high FDR -> red
    """
    if res is None or len(res) == 0:
        return

    df = res.copy()
    df_sig = df[df['FDR'] <= fdr_thresh]
    df = df_sig.head(top_n) if len(df_sig) >= 5 else df.head(top_n)

    if len(df) == 0:
        return

    # Keep more significant pathways near the top
    df = df.sort_values('FDR', ascending=False)

    clean_terms = df['Term'].apply(lambda t: re.sub(r'\s*R-Hsa-\d+$', '', str(t)))
    y_labels = [wrap_label(t, 45) for t in clean_terms]

    x = df['GeneRatio'].values if 'GeneRatio' in df.columns else np.ones(len(df))
    fdr_raw = pd.to_numeric(df['FDR'], errors='coerce').fillna(fdr_thresh).values
    sizes = df['OverlapK'].values if 'OverlapK' in df.columns else np.ones(len(df)) * 5

    vmax = max(float(np.nanmax(fdr_raw)), float(fdr_thresh))
    if vmax <= 0:
        vmax = float(fdr_thresh) if fdr_thresh > 0 else 1.0

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        x,
        range(len(df)),
        s=sizes**1.3 * 30,
        c=fdr_raw,
        cmap='coolwarm',   # low=blue, high=red
        alpha=0.90,
        vmin=0.0,
        vmax=vmax,
        edgecolors='black',
        linewidths=0.3
    )

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.set_xlabel('Gene Ratio', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label('FDR', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_gsea_nes(res, title, save_path, top_n=25, fdr_thresh=0.25, style=None):
    if res is None or len(res) == 0:
        return

    df = res.copy()

    if 'nes' not in df.columns:
        for col in ['NES', 'nes']:
            if col in df.columns:
                df['nes'] = pd.to_numeric(df[col], errors='coerce')
                break

    if 'fdr' not in df.columns:
        for col in ['FDR q-val', 'fdr', 'FDR']:
            if col in df.columns:
                df['fdr'] = pd.to_numeric(df[col], errors='coerce')
                break

    if 'nes' not in df.columns:
        return

    df['nes'] = pd.to_numeric(df['nes'], errors='coerce')
    if 'fdr' in df.columns:
        df['fdr'] = pd.to_numeric(df['fdr'], errors='coerce').fillna(1.0)
    else:
        df['fdr'] = 1.0

    if 'Term' in df.columns:
        names = df['Term'].astype(str).values
    else:
        names = df.index.astype(str)

    df = df.assign(_name=names)
    df = df.dropna(subset=['nes'])

    if len(df) == 0:
        return

    df_sig = df[df['fdr'] <= fdr_thresh]

    if len(df_sig) >= 10:
        n_each = max(1, top_n // 2)
        df_pos = df_sig[df_sig['nes'] > 0].nlargest(n_each, 'nes')
        df_neg = df_sig[df_sig['nes'] < 0].nsmallest(n_each, 'nes')
        df_plot = pd.concat([df_pos, df_neg], axis=0)
    else:
        df = df.assign(abs_nes=df['nes'].abs())
        df_plot = df.nlargest(top_n, 'abs_nes')

    df_plot = df_plot.drop_duplicates(subset=['_name'])
    df_plot = df_plot.sort_values('nes', ascending=True)

    if len(df_plot) == 0:
        return

    def clean_pathway(name):
        name = str(name).replace('_', ' ')
        for prefix in ['HALLMARK ', 'KEGG ', 'REACTOME ', 'GO ', 'PID ']:
            name = name.replace(prefix, '')
        name = re.sub(r'\s*R-Hsa-\d+$', '', name)
        return name.title()

    y_labels = [clean_pathway(t) for t in df_plot['_name'].tolist()]
    nes = df_plot['nes'].to_numpy(dtype=float)
    fdr_vals = df_plot['fdr'].to_numpy(dtype=float)

    from .utils import get_plot_style
    style = get_plot_style(None) if style is None else style

    bar_colors = [style.get('risk') if n > 0 else style.get('protective') for n in nes]
    bar_alphas = [0.95 if f <= fdr_thresh else 0.55 for f in fdr_vals]

    max_label_len = max(len(str(x)) for x in y_labels) if len(y_labels) > 0 else 20
    fig_w = min(18, max(11, 9 + max_label_len * 0.07))
    fig_h = max(6, 0.38 * len(df_plot) + 1.5)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    y_pos = np.arange(len(df_plot))
    ax.barh(y_pos, nes, color=bar_colors, alpha=bar_alphas, edgecolor='none', height=0.82)

    n_min = float(np.min(nes))
    n_max = float(np.max(nes))
    span = max(n_max - n_min, 1.0)
    left_pad = max(0.18, 0.10 * span)
    right_pad = max(0.18, 0.10 * span)
    ax.set_xlim(n_min - left_pad, n_max + right_pad)

    inner_pad = max(0.03, 0.02 * span)
    outer_pad = max(0.05, 0.03 * span)

    for i, n_val in enumerate(nes):
        if n_val >= 0:
            if n_val > outer_pad * 2:
                x_text = n_val - inner_pad
                ha = 'right'
            else:
                x_text = n_val + outer_pad
                ha = 'left'
        else:
            if abs(n_val) > outer_pad * 2:
                x_text = n_val + inner_pad
                ha = 'left'
            else:
                x_text = n_val - outer_pad
                ha = 'right'

        ax.text(
            x_text, i, f'{n_val:.3f}',
            va='center', ha=ha, fontsize=7.5, color='#444444'
        )

    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlabel('Normalized Enrichment Score (NES)', fontsize=11)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.tick_params(axis='y', pad=4)
    ax.grid(False, axis='y')
    ax.grid(True, axis='x', linestyle='--', alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    legend_elements = [
        mpatches.Patch(color=style.get('risk'), label='Risk (NES > 0)'),
        mpatches.Patch(color=style.get('protective'), label='Protective (NES < 0)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    n_sig_fdr = int((fdr_vals <= fdr_thresh).sum())
    ax.text(
        0.98, 0.02, f'FDR < {fdr_thresh}: {n_sig_fdr}',
        transform=ax.transAxes,
        ha='right', va='bottom', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='gray', alpha=0.8)
    )

    fig.subplots_adjust(left=min(0.62, max(0.28, 0.20 + max_label_len * 0.006)), right=0.96, top=0.92, bottom=0.10)

    plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


# =============================================================================
# Main Analysis Function
# =============================================================================
def _write_pathway_index(pathway_dir: str, tag: str, results: Dict) -> str:
    """Write pathway_index.json listing all generated files for notebook discovery.

    This allows notebooks to `glob` or read the index instead of hardcoding paths.
    """
    import glob as _glob
    from datetime import datetime

    index = {
        'schema_version': '1.0',
        'tag': tag,
        'pathway_dir': pathway_dir,
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'plots': {},
        'tables': {},
        'data': {},
    }

    # Discover all generated plots
    for ext in ('*.png', '*.pdf'):
        for fpath in sorted(_glob.glob(os.path.join(pathway_dir, ext))):
            fname = os.path.basename(fpath)
            key = os.path.splitext(fname)[0]
            cat = 'ora' if 'ORA' in fname else ('gsea' if 'GSEA' in fname else 'other')
            index['plots'][key] = {'path': fpath, 'category': cat}
    # Also check GSEA sub-dirs
    for fpath in sorted(_glob.glob(os.path.join(pathway_dir, 'GSEA', '*', '*.png'))):
        fname = os.path.basename(fpath)
        key = 'GSEA_' + os.path.splitext(fname)[0]
        index['plots'][key] = {'path': fpath, 'category': 'gsea'}

    # Tables / data files
    for ext in ('*.csv', '*.xlsx'):
        for fpath in sorted(_glob.glob(os.path.join(pathway_dir, ext))):
            fname = os.path.basename(fpath)
            key = os.path.splitext(fname)[0]
            index['tables'][key] = fpath
    for fpath in sorted(_glob.glob(os.path.join(pathway_dir, '*.json'))):
        fname = os.path.basename(fpath)
        if fname != 'pathway_index.json':
            key = os.path.splitext(fname)[0]
            index['data'][key] = fpath

    # ORA/GSEA result counts
    index['n_ora_results'] = len(results.get('ora', {}))
    index['n_gsea_results'] = len(results.get('gsea', {}))
    index['n_total_plots'] = len(index['plots'])

    index_path = os.path.join(pathway_dir, 'pathway_index.json')
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2, default=str)
    print(f"  Pathway index: {index_path} ({index['n_total_plots']} plots)")
    return index_path


def run_pathway_analysis(
    cfg,
    gene_importance_path=None,
    tag='full',
    gene_col='gene_name',
    score_col='mean_attr',
    top_n_ora=50,
    nperm=1000,
    libraries=None,
    skip_ora=False,
    skip_gsea=False
):
    """
 Run complete pathway enrichment analysis
 
 Parameters
 ----------
 cfg: Config
 Configuration object with output directories
 gene_importance_path: str, optional
 Path to gene importance CSV (default: cfg.GENE_IMPORTANCE_DIR/gene_importance_agg_{tag}.csv)
 tag: str
 Analysis tag for file naming
 gene_col: str
 Column name for gene symbols
 score_col: str
 Column name for importance scores
 top_n_ora: int
 Number of top genes for ORA
 nperm: int
 Number of permutations for GSEA
 libraries: list, optional
 Gene set libraries to use (default: Reactome_2022, MSigDB_Hallmark_2020)
 skip_ora: bool
 Skip ORA analysis
 skip_gsea: bool
 Skip GSEA analysis
 
 Returns
 -------
 dict: Results dictionary with ORA and GSEA results
 """
    if not HAS_GSEAPY:
        print("ERROR: gseapy not installed. Install with: pip install gseapy>=1.1.3")
        return None
    
    if libraries is None:
        libraries = ['Reactome_2022', 'MSigDB_Hallmark_2020']

    # fail-fast checks
    if hasattr(cfg, 'validate'):
        cfg.validate('pathway')
    
    # Setup directories
    pathway_dir = cfg.get_pathway_dir(tag) if hasattr(cfg, 'get_pathway_dir') else os.path.join(getattr(cfg, 'RESULTS_DIR', 'results'), 'pathway_analysis', str(tag))
    os.makedirs(pathway_dir, exist_ok=True)
    
    # Load gene importance
    if gene_importance_path is None:
        # Preferred: let Config resolve a known gene-importance artifact
        if hasattr(cfg, 'find_gene_importance_file'):
            gene_importance_path = cfg.find_gene_importance_file(tag)
            if gene_importance_path is None and tag != 'full':
                gene_importance_path = cfg.find_gene_importance_file('full')

        # Fallback: try EXPLAIN_DIR / GENE_IMPORTANCE_DIR with alternative names
        if gene_importance_path is None:
            gene_importance_dir = getattr(cfg, 'GENE_IMPORTANCE_DIR', cfg.EXPLAIN_DIR)
            
            # Strongly prefer signed score file for pathway direction analysis.
            # abs-only file will produce all-positive scores → only "increasing risk" pathways.
            signed_path = os.path.join(gene_importance_dir, 'gene_importance_signed.csv')
            abs_path = os.path.join(gene_importance_dir, 'gene_importance_abs.csv')
            
            if os.path.exists(signed_path):
                gene_importance_path = signed_path
                print(f"  [Pathway] Using signed importance: {signed_path}")
            else:
                # Signed file not found — try alternative names
                alt_candidates = [
                    os.path.join(gene_importance_dir, f'gene_importance_agg_{tag}.csv'),
                    os.path.join(gene_importance_dir, f'gene_importance_{tag}.csv'),
                    os.path.join(gene_importance_dir, 'gene_importance_agg.csv'),
                    os.path.join(gene_importance_dir, 'gene_importance.csv'),
                    os.path.join(gene_importance_dir, f'top_genes_expression_{tag}.csv'),
                    os.path.join(gene_importance_dir, f'top_genes_mutation_{tag}.csv'),
                    os.path.join(gene_importance_dir, 'top_genes_expression.csv'),
                    os.path.join(gene_importance_dir, 'top_genes_mutation.csv'),
                ]
                for c in alt_candidates:
                    if os.path.exists(c):
                        gene_importance_path = c
                        break
                
                # If we resolved to the abs file, issue hard warning
                if gene_importance_path and os.path.abspath(gene_importance_path) == os.path.abspath(abs_path):
                    print("\n  [ERROR] Pathway analysis resolved to gene_importance_abs.csv (magnitude-only).")
                    print("  This will produce ONLY 'increasing risk' pathways with no protective direction.")
                    print("  Please re-run explain module to generate gene_importance_signed.csv.")
                    print("  Proceeding with abs scores — all enrichment labels will be 'Important' (not Risk/Protective).\n")
                elif gene_importance_path is None:
                    print(f"\n  [ERROR] No gene importance file found in {gene_importance_dir}")
                    print("  Run explainability pipeline first: python -m mmrf.main_pipeline --explain")
                    return None

    
    if not os.path.exists(gene_importance_path):
        print(f"ERROR: Gene importance file not found: {gene_importance_path}")
        return None
    
    print("=" * 70)
    print("PATHWAY ENRICHMENT ANALYSIS")
    print("=" * 70)
    
    from .utils import compute_file_sha256, get_plot_style
    from datetime import datetime
    style = get_plot_style(cfg)

    # Auto-detect columns if necessary
    # Prioritize 'signed_score' to ensure pathway direction is preserved
    tried = []
    for gc, sc in [
        (gene_col, score_col),
        ('gene_name', 'signed_score'),
        ('gene', 'signed_score'),
        ('gene_name', 'score'),
        ('gene', 'score'),
        ('gene', 'importance'),
        ('gene', 'mean_attr'),
        ('gene_name', 'importance'),
        ('hugo', 'score'),
        ('hugo', 'mean_attr'),
        ('symbol', 'score'),
    ]:
        try:
            df, rnk = load_gene_importance(gene_importance_path, gc, sc)
            gene_col, score_col = gc, sc
            break
        except Exception as e:
            tried.append(f'{gc}/{sc}: {e}')
    else:
        print('ERROR: failed to parse gene importance file columns.')
        for t in tried[:5]:
            print(' -', t)
        return None
    print(f"\nLoaded {len(df)} genes")
    print(f"Score range: [{rnk.min():.6f}, {rnk.max():.6f}]")
    print(f"Positive (risk): {(rnk > 0).sum()}, Negative (protective): {(rnk < 0).sum()}")
    
    # Detect all-non-negative scores (magnitude-only) and warn
    all_nonneg = (rnk >= 0).all()
    if all_nonneg:
        print("\n  [WARNING] All gene scores are non-negative (magnitude-only).")
        print("  This likely means signed attribution was lost upstream.")
        print("  ORA/GSEA direction labels will be 'Important' instead of 'Risk/Protective'.")
        print("  Recommendation: use gene_importance_signed.csv from explain module.")
    
    # Save ranking
    rnk_path = os.path.join(pathway_dir, f'gene_ranking_{tag}.csv')
    pd.DataFrame({'gene': rnk.index, 'score': rnk.values}).to_csv(rnk_path, index=False)

    # Provenance summary
    summary_path = os.path.join(pathway_dir, 'summary.json')
    summary = {
        'tag': tag,
        'gene_importance_path': gene_importance_path,
        'gene_importance_sha256': compute_file_sha256(gene_importance_path),
        'gene_col': gene_col,
        'score_col': score_col,
        'n_genes': int(len(df)),
        'top_n_ora': int(top_n_ora),
        'nperm_gsea': int(nperm),
        'libraries': list(libraries),
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'outputs': {
            'ranking_csv': os.path.basename(rnk_path),
        },
    }
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    results = {'ora': {}, 'gsea': {}}
    
    # ORA Analysis
    if not skip_ora:
        print("\n" + "=" * 70)
        print("ORA ANALYSIS")
        print("=" * 70)
        
        risk_genes = df[df['score'] > 0].nlargest(top_n_ora, 'score')['gene'].tolist()
        prot_genes = df[df['score'] < 0].nsmallest(top_n_ora, 'score')['gene'].tolist()
        
        # Adapt labeling based on whether signed scores are available
        if all_nonneg:
            risk_label = 'Top Important'
            prot_label = None  # No protective side possible
        else:
            risk_label = 'Risk'
            prot_label = 'Protective'
        
        for lib in libraries:
            print(f"\n[{lib}]")
            
            # Risk / Top genes
            if len(risk_genes) >= 5:
                print(f"  {risk_label} genes (n={len(risk_genes)})...")
                res = run_ora(risk_genes, lib)
                if res is not None:
                    results['ora'][f'risk_{lib}'] = res
                    save_path = os.path.join(pathway_dir, f'ORA_risk_{lib}_{tag}.png')
                    plot_ora_dotplot(res, f'ORA: {risk_label} Genes - {lib}', save_path, style=style)
            
            # Protective genes (only if signed scores available)
            if prot_label and len(prot_genes) >= 5:
                print(f"  {prot_label} genes (n={len(prot_genes)})...")
                res = run_ora(prot_genes, lib)
                if res is not None:
                    results['ora'][f'protective_{lib}'] = res
                    save_path = os.path.join(pathway_dir, f'ORA_protective_{lib}_{tag}.png')
                    plot_ora_dotplot(res, f'ORA: {prot_label} Genes - {lib}', save_path, style=style)
            elif not prot_label:
                # All-nonneg: also run ORA on bottom-ranked genes for comparison
                bottom_genes = df.nsmallest(top_n_ora, 'score')['gene'].tolist()
                if len(bottom_genes) >= 5:
                    print(f"  Bottom Important genes (n={len(bottom_genes)})...")
                    res = run_ora(bottom_genes, lib)
                    if res is not None:
                        results['ora'][f'bottom_{lib}'] = res
                        save_path = os.path.join(pathway_dir, f'ORA_bottom_{lib}_{tag}.png')
                        plot_ora_dotplot(res, f'ORA: Bottom Important Genes - {lib}', save_path, style=style)
    
    # GSEA Analysis
    if not skip_gsea:
        print("\n" + "=" * 70)
        print("PRE-RANKED GSEA")
        print("=" * 70)
        
        for lib in libraries:
            print(f"\n[{lib}]")
            gsea_dir = os.path.join(pathway_dir, 'GSEA', lib)
            pre, res = run_gsea(rnk, lib, gsea_dir, nperm=nperm)
            
            if res is not None:
                results['gsea'][lib] = res
                
                # Top pathways
                top_pos = res[res['nes'] > 0].nlargest(3, 'nes')
                top_neg = res[res['nes'] < 0].nsmallest(3, 'nes')
                
                print(f"  Top risk: {top_pos.index[0] if len(top_pos) > 0 else 'N/A'}")
                print(f"  Top protective: {top_neg.index[0] if len(top_neg) > 0 else 'N/A'}")
                
                save_path = os.path.join(pathway_dir, f'GSEA_{lib}_{tag}.png')
                plot_gsea_nes(res, f'Pre-ranked GSEA: {lib}', save_path, style=style)
    
    # Save results to Excel
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    
    xlsx_path = os.path.join(pathway_dir, f'pathway_results_{tag}.xlsx')
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        for key, res in results['ora'].items():
            res.to_excel(writer, sheet_name=f'ORA_{key}'[:31], index=False)
        for key, res in results['gsea'].items():
            # Handle case where Term is both index and column
            res_save = res.copy()
            if res_save.index.name == 'Term' or 'Term' in res_save.columns:
                res_save = res_save.reset_index(drop=True)
            else:
                res_save = res_save.reset_index()
            res_save.to_excel(writer, sheet_name=f'GSEA_{key}'[:31], index=False)
    print(f"  Saved: {xlsx_path}")
    
    # MM-relevant summary
    mm_terms = []
    for lib, res in results['gsea'].items():
        for term, row in res.iterrows():
            cat = classify_pathway(term)
            if cat != 'other':
                mm_terms.append({
                    'Term': term, 'NES': row['nes'], 'FDR': row['fdr'],
                    'Category': cat, 'Library': lib,
                    'Direction': 'Risk' if row['nes'] > 0 else 'Protective'
                })
    
    if mm_terms:
        mm_df = pd.DataFrame(mm_terms).sort_values('FDR')
        mm_path = os.path.join(pathway_dir, f'mm_relevant_pathways_{tag}.csv')
        mm_df.to_csv(mm_path, index=False)
        print(f"  Saved: {mm_path}")
        print(f"\n  Found {len(mm_df)} MM-relevant pathways")
    
    print("\n" + "=" * 70)
    print("PATHWAY ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {pathway_dir}")
    
    # Write pathway_index.json listing all generated files
    _write_pathway_index(pathway_dir, tag, results)
    
    return results

# =============================================================================
# Threshold Calculation
# =============================================================================

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path

try:
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False
    print("Warning: lifelines not installed. Some features unavailable.")


from .risk import ThresholdCalculator, RiskStratifier  # noqa: E402
def compute_optimal_thresholds(cfg, train_predictions_path: str = None,
                                output_dir: str = None) -> 'ThresholdCalculator':
    """
    Compute optimal thresholds from TRAINING predictions.
    
    Data leak prevention: thresholds are fit ONLY on train predictions.
    
    Args:
        cfg: Configuration object
        train_predictions_path: Path to training predictions CSV
        output_dir: Directory to save thresholds (unused, uses contract path)
    
    Returns:
        Fitted ThresholdCalculator
    """
    from .risk import ThresholdCalculator as _TC
    
    print("\n" + "=" * 70)
    print("COMPUTING OPTIMAL RISK THRESHOLDS")
    print("=" * 70)
    
    # Use contract path
    if train_predictions_path is None:
        train_predictions_path = cfg.get_predictions_path('train')
    
    # Load predictions
    if not os.path.exists(train_predictions_path):
        raise FileNotFoundError(f"Training predictions not found: {train_predictions_path}")
    
    predictions_df = pd.read_csv(train_predictions_path)
    print(f"  Loaded {len(predictions_df)} training predictions")
    
    # Fit calculator
    calc = _TC(cfg, method='optimal')
    calc.fit(predictions_df, t_landmarks=cfg.PRIMARY_LANDMARKS)
    
    # Save to contract path
    threshold_path = cfg.get_optimal_thresholds_path()
    calc.save(threshold_path)
    
    print("\n" + "=" * 70)
    print("THRESHOLD COMPUTATION COMPLETE")
    print("=" * 70)
    
    return calc


def save_benchmark_models_for_external(cfg, device='cuda', t_list=None):
    sd = os.path.join(cfg.OUTPUT_DIR, 'benchmark_models')
    if os.path.exists(os.path.join(sd, 'feature_metadata.json')): return sd
    return sd


if __name__ == '__main__':
    # Demo usage
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=str, required=True,
                        help='Path to predictions CSV')
    parser.add_argument('--output', type=str, default='.',
                        help='Output directory')
    parser.add_argument('--method', type=str, default='optimal',
                        choices=['optimal', 'event_rate', 'median', 'fixed_percentile'])
    args = parser.parse_args()
    
    predictions = pd.read_csv(args.predictions)
    calc = ThresholdCalculator(method=args.method)
    calc.fit(predictions)
    calc.save(os.path.join(args.output, f'thresholds_{args.method}.json'))
