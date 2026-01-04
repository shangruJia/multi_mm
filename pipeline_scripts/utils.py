# -*- coding: utf-8 -*-
"""
Utils - Core utilities for MM Survival

Contains:
- Reproducibility (set_seed)
- Early stopping
- Loss functions (CombinedLoss)
- Evaluation metrics (C-index, TD-AUC, binary metrics)
- Risk score calculation (BreslowEstimator, RiskScoreCalculator)
- Modality dropout
"""

import os
import math
import random
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import average_precision_score, brier_score_loss
from lifelines.utils import concordance_index
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv

from config import Config
from pycox.models.loss import CoxPHLoss as PycoxCoxPHLoss


# ==================== Reproducibility ====================

def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== Early Stopping ====================

class EarlyStopping:
    """Early stopping handler"""
    def __init__(self, patience: int = 20, min_delta: float = 0.0, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = -math.inf if mode == 'max' else math.inf
        self.counter = 0

    def __call__(self, value: float) -> bool:
        improved = (value > self.best + self.min_delta) if self.mode == 'max' else \
                   (value < self.best - self.min_delta)
        
        if improved:
            self.best = value
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


# ==================== Loss Functions ====================

class CombinedLoss(nn.Module):
    """
    Combined Cox + Binary loss with comprehensive NaN prevention
    """
    def __init__(self, cox_weight: float = 1.0, binary_weight: float = 0.0):
        super().__init__()
        self.cox = PycoxCoxPHLoss()
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.cox_weight = cox_weight
        self.binary_weight = binary_weight
        
        self.hazard_clip = 100.0
        self.loss_clip = 100.0
        self.epsilon = 1e-8
        self.min_time_std = 1e-6
        self.min_events = 1
        
    def forward(self, outputs, batch):
        return self.__call__(outputs, batch)

    def _validate_batch_for_cox(self, os_days, os_status):
        """Validate if batch is suitable for Cox loss computation"""
        time_std = torch.std(os_days)
        if time_std < self.min_time_std:
            return False, f"No time variation (std={time_std:.6f})"
        
        n_events = torch.sum(os_status)
        if n_events < self.min_events:
            return False, f"Insufficient events ({n_events})"
        
        unique_times = torch.unique(os_days)
        if len(unique_times) < 2:
            return False, f"Only {len(unique_times)} unique time point(s)"
        
        return True, "Valid"

    def __call__(self, outputs, batch):
        hazards = outputs['cox_hazard'].squeeze(-1)
        logits = outputs['binary_logit'].squeeze(-1)
        
        os_days = batch['os_days'].float()
        os_status = batch['os_status'].float()
        b_label = batch['binary_label'].float()
        b_mask = batch['binary_mask'].float()

        if torch.isnan(hazards).any() or torch.isinf(hazards).any():
            hazards = torch.nan_to_num(hazards, nan=0.0, posinf=self.hazard_clip, neginf=-self.hazard_clip)
        
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
        
        hazards = torch.clamp(hazards, -self.hazard_clip, self.hazard_clip)
        logits = torch.clamp(logits, -10.0, 10.0)
        
        cox_loss = hazards.sum() * 0.0
        cox_skipped = True
        skip_reason = "Not computed"
        
        is_valid, reason = self._validate_batch_for_cox(os_days, os_status)
        
        if not is_valid:
            skip_reason = reason
        else:
            try:
                cox_loss = self.cox(hazards, os_days, os_status)
                
                if torch.isnan(cox_loss) or torch.isinf(cox_loss):
                    cox_loss = hazards.sum() * 0.0
                    skip_reason = "NaN/Inf output"
                else:
                    cox_loss = torch.clamp(cox_loss, 0.0, self.loss_clip)
                    cox_skipped = False
                    skip_reason = None
                    
            except Exception as e:
                cox_loss = hazards.sum() * 0.0
                skip_reason = str(e)
        
        b_loss = logits.sum() * 0.0
        
        try:
            b_all = self.bce(logits, b_label)
            
            if b_mask.sum() > 0:
                b_loss = (b_all * b_mask).sum() / (b_mask.sum() + self.epsilon)
            
            if torch.isnan(b_loss) or torch.isinf(b_loss):
                b_loss = logits.sum() * 0.0
            else:
                b_loss = torch.clamp(b_loss, 0.0, self.loss_clip)
                
        except Exception:
            b_loss = logits.sum() * 0.0
        
        total = self.cox_weight * cox_loss + self.binary_weight * b_loss
        
        if torch.isnan(total) or torch.isinf(total):
            total = hazards.sum() * 0.0 + logits.sum() * 0.0
        
        return total, {
            'total_loss': float(total.detach().cpu().item()),
            'cox_loss': float(cox_loss.detach().cpu().item()),
            'binary_loss': float(b_loss.detach().cpu().item()),
            'cox_skipped': cox_skipped,
            'cox_skip_reason': skip_reason
        }


# ==================== Breslow Estimator ====================

class BreslowEstimator:
    """Breslow estimator for baseline cumulative hazard"""
    
    def __init__(self):
        self.baseline_hazard_ = None
        self.baseline_cumulative_hazard_ = None
        self.unique_times_ = None
        self.mean_hazard_ = 0.0
    
    def fit(self, log_hazards: np.ndarray, times: np.ndarray, events: np.ndarray):
        """Fit Breslow estimator on training data"""
        log_hazards = np.asarray(log_hazards).flatten()
        times = np.asarray(times).flatten()
        events = np.asarray(events).flatten().astype(bool)
        
        self.mean_hazard_ = np.mean(log_hazards)
        centered_hazards = log_hazards - self.mean_hazard_
        
        event_times = np.unique(times[events])
        event_times = np.sort(event_times)
        
        self.unique_times_ = event_times
        self.baseline_hazard_ = np.zeros(len(event_times))
        
        exp_hazards = np.exp(centered_hazards)
        
        for i, t in enumerate(event_times):
            d_t = np.sum((times == t) & events)
            at_risk = times >= t
            risk_sum = np.sum(exp_hazards[at_risk])
            
            if risk_sum > 0:
                self.baseline_hazard_[i] = d_t / risk_sum
            else:
                self.baseline_hazard_[i] = 0.0
        
        self.baseline_cumulative_hazard_ = np.cumsum(self.baseline_hazard_)
        
        return self
    
    def get_cumulative_hazard_at_time(self, t: float) -> float:
        """Get baseline cumulative hazard H_0(t)"""
        if self.unique_times_ is None or len(self.unique_times_) == 0:
            return 0.0
        
        idx = np.searchsorted(self.unique_times_, t, side='right') - 1
        if idx < 0:
            return 0.0
        return self.baseline_cumulative_hazard_[idx]
    
    def predict_survival_at_time(self, log_hazards: np.ndarray, t: float) -> np.ndarray:
        """Predict survival probability S(t|x) = exp(-H_0(t) * exp(h))"""
        log_hazards = np.asarray(log_hazards).flatten()
        centered_hazards = log_hazards - self.mean_hazard_
        
        H0_t = self.get_cumulative_hazard_at_time(t)
        survival_prob = np.exp(-H0_t * np.exp(centered_hazards))
        survival_prob = np.clip(survival_prob, 0.0, 1.0)
        
        return survival_prob
    
    def predict_risk_at_time(self, log_hazards: np.ndarray, t: float) -> np.ndarray:
        """Predict risk score at time t: risk(t) = 1 - S(t)"""
        survival_prob = self.predict_survival_at_time(log_hazards, t)
        return 1.0 - survival_prob


# ==================== Risk Score Calculator ====================

class RiskScoreCalculator:
    """
    Computes interpretable risk scores from Cox log-hazards.
    
    Modes:
    - 'breslow': Absolute risk = 1 - S(t*) using Breslow baseline hazard
    - 'median_centered': Relative risk = sigmoid(lp - median_lp_train)
    """
    
    def __init__(self, mode: str = 'breslow', eval_time: float = 730.0):
        assert mode in ['breslow', 'median_centered']
        self.mode = mode
        self.eval_time = eval_time
        self.breslow_ = None
        self.median_lp_ = None
        self._is_fitted = False
    
    def fit(self, log_hazards: np.ndarray, times: np.ndarray = None, events: np.ndarray = None):
        """Fit calculator on training data"""
        log_hazards = np.asarray(log_hazards).flatten()
        
        if self.mode == 'breslow':
            if times is None or events is None:
                raise ValueError("times and events required for 'breslow' mode")
            
            self.breslow_ = BreslowEstimator()
            self.breslow_.fit(log_hazards, times, events)
            
        elif self.mode == 'median_centered':
            self.median_lp_ = np.median(log_hazards)
        
        self._is_fitted = True
        return self
    
    def transform(self, log_hazards: np.ndarray) -> np.ndarray:
        """Transform log-hazards to risk scores"""
        if not self._is_fitted:
            raise RuntimeError("RiskScoreCalculator not fitted. Call fit() first.")
        
        log_hazards = np.asarray(log_hazards).flatten()
        
        if self.mode == 'breslow':
            risk_scores = self.breslow_.predict_risk_at_time(log_hazards, self.eval_time)
        elif self.mode == 'median_centered':
            centered = log_hazards - self.median_lp_
            risk_scores = 1.0 / (1.0 + np.exp(-centered))
        
        return risk_scores
    
    def fit_transform(self, log_hazards: np.ndarray, times: np.ndarray = None, 
                      events: np.ndarray = None) -> np.ndarray:
        """Fit and transform in one step"""
        self.fit(log_hazards, times, events)
        return self.transform(log_hazards)
    
    def get_threshold_interpretation(self) -> str:
        """Get interpretation of 0.5 threshold"""
        if self.mode == 'breslow':
            return f"risk=0.5 means '50% probability of event by {self.eval_time} days'"
        else:
            return "risk=0.5 means 'at median risk of training population'"
    
    def save(self, path: str):
        """Save fitted calculator to file"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'mode': self.mode,
                'eval_time': self.eval_time,
                'breslow': self.breslow_,
                'median_lp': self.median_lp_,
                'is_fitted': self._is_fitted
            }, f)
    
    @classmethod
    def load(cls, path: str) -> 'RiskScoreCalculator':
        """Load fitted calculator from file"""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        calc = cls(mode=data['mode'], eval_time=data['eval_time'])
        calc.breslow_ = data['breslow']
        calc.median_lp_ = data['median_lp']
        calc._is_fitted = data['is_fitted']
        return calc


# ==================== Evaluation Metrics ====================

def compute_c_index(hazards: np.ndarray, os_days: np.ndarray, os_status: np.ndarray) -> float:
    """Compute C-index using lifelines"""
    try:
        c = concordance_index(
            event_times=np.asarray(os_days).reshape(-1),
            predicted_scores=-np.asarray(hazards).reshape(-1),
            event_observed=np.asarray(os_status).reshape(-1)
        )
        return 0.0 if (np.isnan(c) or np.isinf(c)) else float(c)
    except Exception:
        return 0.0


def compute_ipcw_time_dependent_auc(
    hazards: np.ndarray,
    os_days: np.ndarray,
    os_status: np.ndarray,
    time_points: list,
    train_os_days: np.ndarray = None,
    train_os_status: np.ndarray = None,
) -> dict:
    """IPCW time-dependent AUC"""
    def _key(t):
        t = float(t)
        if abs(t - 365.0) < 1e-6: return "ipcw_auc_1y"
        if abs(t - 730.0) < 1e-6: return "ipcw_auc_2y"
        return f"ipcw_auc_{int(round(t))}d"

    results = {_key(t): float('nan') for t in time_points}

    try:
        hz = np.asarray(hazards, dtype=float).reshape(-1)
        tt = np.asarray(os_days, dtype=float).reshape(-1)
        ev = (np.asarray(os_status).astype(int).reshape(-1) == 1)
    except Exception:
        return results

    valid = np.isfinite(hz) & np.isfinite(tt) & (tt > 0)
    if valid.sum() < 2:
        return results
    hz, tt, ev = hz[valid], tt[valid], ev[valid]

    if hz.shape[0] != tt.shape[0] or hz.shape[0] != ev.shape[0]:
        return results

    try:
        y_eval = Surv.from_arrays(event=ev.astype(bool), time=tt.astype(float))
    except Exception:
        return results

    y_cens = None
    
    if train_os_days is not None and train_os_status is not None:
        try:
            tr_t = np.asarray(train_os_days, dtype=float).reshape(-1)
            tr_ev = (np.asarray(train_os_status).astype(int).reshape(-1) == 1)
            tr_valid = np.isfinite(tr_t) & (tr_t > 0)
            tr_t, tr_ev = tr_t[tr_valid], tr_ev[tr_valid]
            
            n_events = tr_ev.sum()
            n_censored = (~tr_ev).sum()
            
            if tr_t.size >= 10 and n_events >= 2 and n_censored >= 2:
                y_cens = Surv.from_arrays(event=tr_ev.astype(bool), time=tr_t.astype(float))
        except Exception:
            pass
    
    if y_cens is None:
        y_cens = y_eval
    
    for t in time_points:
        key = _key(t)
        try:
            auc_arr, _ = cumulative_dynamic_auc(
                y_cens, y_eval,
                hz.astype(float).reshape(-1),
                np.array([float(t)], dtype=float)
            )
            results[key] = float(auc_arr[0])
        except Exception:
            results[key] = float('nan')

    return results


def compute_binary_metrics(prob: np.ndarray, label: np.ndarray) -> dict:
    """Binary classification metrics (AUPRC and Brier)"""
    prob = np.asarray(prob).astype(float).reshape(-1)
    label = np.asarray(label).astype(int).reshape(-1)

    try:
        auprc = float(average_precision_score(label, prob))
    except Exception:
        auprc = float('nan')

    try:
        brier = float(brier_score_loss(label, prob))
    except Exception:
        brier = float('nan')

    return {'auprc': auprc, 'brier': brier}


@torch.no_grad()
def evaluate_model(
    model: nn.Module, 
    dataloader, 
    device: torch.device,
    cfg=None,
    train_dataset=None,
    threshold: float = 0.5,
    split: str = "val",
    use_raw_outcomes: bool = True,
) -> dict:
    """
    Evaluate model with CONSISTENT time/event pairs.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation
        device: Device to use
        cfg: Config instance
        train_dataset: Training dataset for IPCW calculation and Breslow fitting
        threshold: Binary classification threshold (unused)
        split: 'train', 'val', or 'test'
        use_raw_outcomes: If True, use raw (uncensored) outcomes for evaluation
    
    When DISABLE_BINARY_LOSS=True, uses Breslow-calibrated risk scores for 
    AUPRC/Brier instead of untrained binary head output.
    """
    if cfg is None:
        cfg = Config()
    
    model.eval()
    all_cox_hazards, all_probs = [], []
    all_os_days, all_os_status = [], []
    all_binary_labels, all_binary_masks = [], []

    for batch in dataloader:
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) 
                 for k, v in batch.items()}
        outputs = model(batch)

        all_cox_hazards.append(outputs['cox_hazard'].detach().cpu().numpy().reshape(-1))
        all_probs.append(outputs['binary_prob'].detach().cpu().numpy().reshape(-1))
        
        if use_raw_outcomes:
            all_os_days.append(batch['os_days_raw'].detach().cpu().numpy().reshape(-1))
            if 'os_status_raw' in batch:
                all_os_status.append(batch['os_status_raw'].detach().cpu().numpy().reshape(-1))
            else:
                all_os_status.append(batch['os_status'].detach().cpu().numpy().reshape(-1))
        else:
            all_os_days.append(batch['os_days'].detach().cpu().numpy().reshape(-1))
            all_os_status.append(batch['os_status'].detach().cpu().numpy().reshape(-1))
            
        all_binary_labels.append(batch['binary_label'].detach().cpu().numpy().reshape(-1))
        all_binary_masks.append(batch['binary_mask'].detach().cpu().numpy().astype(bool).reshape(-1))

    all_cox_hazards = np.concatenate(all_cox_hazards)
    all_probs = np.concatenate(all_probs)
    all_os_days = np.concatenate(all_os_days)
    all_os_status = np.concatenate(all_os_status)
    all_binary_labels = np.concatenate(all_binary_labels)
    all_binary_masks = np.concatenate(all_binary_masks)

    # C-index
    c_index = compute_c_index(all_cox_hazards, all_os_days, all_os_status)

    # TD-AUC
    td_auc = {'ipcw_auc_2y': np.nan}
    
    time_points = getattr(cfg, 'TD_AUC_TIME_POINTS', [730])
    eval_td_auc_during_train = getattr(cfg, 'EVAL_TD_AUC_DURING_TRAIN', False)
    
    should_eval_tdauc = (
        (split in ['val', 'test']) or
        (split == 'train' and eval_td_auc_during_train)
    )
    
    if should_eval_tdauc and all_os_days.size > 0:
        train_days = None
        train_status = None
        
        if train_dataset is not None:
            if use_raw_outcomes and hasattr(train_dataset, 'os_days_raw'):
                train_days = train_dataset.os_days_raw
                train_status = train_dataset.os_status_raw
            else:
                train_days = train_dataset.os_days
                train_status = train_dataset.os_status
        
        td_auc = compute_ipcw_time_dependent_auc(
            all_cox_hazards, all_os_days, all_os_status,
            time_points=time_points,
            train_os_days=train_days,
            train_os_status=train_status
        )

    # Binary metrics (AUPRC and Brier)
    metrics_bin = {'auprc': float('nan'), 'brier': float('nan')}
    
    if all_binary_masks.sum() > 0:
        bm = all_binary_masks
        
        # Determine which probabilities to use for binary metrics
        use_cox_risk = getattr(cfg, 'DISABLE_BINARY_LOSS', False)
        
        if use_cox_risk and train_dataset is not None:
            # Cox-only mode: use Breslow-calibrated risk scores
            eval_time = getattr(cfg, 'BINARY_TIME_HORIZON', 730.0)
            risk_mode = getattr(cfg, 'EVAL_RISK_MODE', 'breslow')
            
            # Fit RiskScoreCalculator on training data
            train_loader_temp = torch.utils.data.DataLoader(
                train_dataset, batch_size=64, shuffle=False
            )
            train_hazards = []
            with torch.no_grad():
                for batch in train_loader_temp:
                    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                             for k, v in batch.items()}
                    outputs = model(batch)
                    train_hazards.append(outputs['cox_hazard'].cpu().numpy())
            train_hazards = np.concatenate(train_hazards).flatten()
            
            if use_raw_outcomes and hasattr(train_dataset, 'os_days_raw'):
                train_times = train_dataset.os_days_raw
                train_events = train_dataset.os_status_raw
            else:
                train_times = train_dataset.os_days
                train_events = train_dataset.os_status
            
            calculator = RiskScoreCalculator(mode=risk_mode, eval_time=eval_time)
            calculator.fit(train_hazards, train_times, train_events)
            risk_scores = calculator.transform(all_cox_hazards)
            
            # Use risk_scores for binary metrics
            probs_for_binary = risk_scores[bm]
        else:
            # Standard mode: use binary head output
            probs_for_binary = all_probs[bm]
        
        metrics_bin = compute_binary_metrics(probs_for_binary, all_binary_labels[bm])

    return {'c_index': c_index, **td_auc, **metrics_bin}


# ==================== Modality Dropout ====================

class ModalityDropout:
    """
    Modality dropout for multi-modal learning.
    
    Randomly drops modalities during training to prevent over-reliance
    on dominant modalities.
    """
    
    def __init__(
        self,
        dropout_prob: float = 0.3,
        mode: str = 'single',
        droppable_modalities: list = None
    ):
        assert 0.0 <= dropout_prob <= 1.0
        assert mode in ['single', 'multiple']
        
        self.dropout_prob = dropout_prob
        self.mode = mode
        
        if droppable_modalities is None:
            self.droppable_modalities = ['image', 'clinical', 'labs']
        else:
            self.droppable_modalities = list(droppable_modalities)
        
        self._is_active = len(self.droppable_modalities) > 1
        if not self._is_active:
            print(f"[ModalityDropout] Only {len(self.droppable_modalities)} droppable modality, dropout disabled")
        
        self.dropout_counts = {mod: 0 for mod in self.droppable_modalities}
        self.total_applications = 0
    
    def apply(self, batch: dict, training: bool = True):
        """Apply modality dropout to batch"""
        dropout_mask = {mod: False for mod in self.droppable_modalities}
        
        if not self._is_active or not training:
            return batch, dropout_mask
        
        if random.random() > self.dropout_prob:
            return batch, dropout_mask
        
        if self.mode == 'single':
            modalities_to_drop = [random.choice(self.droppable_modalities)]
        else:
            max_to_drop = len(self.droppable_modalities) - 1
            if max_to_drop < 1:
                return batch, dropout_mask
            n_to_drop = random.randint(1, max_to_drop)
            modalities_to_drop = random.sample(self.droppable_modalities, n_to_drop)
        
        dropout_mask = {mod: (mod in modalities_to_drop) for mod in self.droppable_modalities}
        
        modified_batch = batch.copy()
        
        for modality in modalities_to_drop:
            if modality == 'image' and 'image' in batch:
                modified_batch['image'] = torch.zeros_like(batch['image'])
            elif modality == 'clinical' and 'clinical_features' in batch:
                modified_batch['clinical_features'] = torch.zeros_like(batch['clinical_features'])
            elif modality == 'labs' and 'lab_values' in batch:
                modified_batch['lab_values'] = torch.zeros_like(batch['lab_values'])
                if 'lab_mask' in batch:
                    modified_batch['lab_mask'] = torch.zeros_like(batch['lab_mask'])
                if 'lab_seq_mask' in batch:
                    modified_batch['lab_seq_mask'] = torch.zeros_like(batch['lab_seq_mask'])
        
        self.total_applications += 1
        for mod in modalities_to_drop:
            self.dropout_counts[mod] += 1
        
        return modified_batch, dropout_mask
    
    def is_active(self) -> bool:
        return self._is_active
    
    def get_statistics(self) -> dict:
        if self.total_applications == 0:
            return {mod: 0.0 for mod in self.droppable_modalities}
        return {mod: count / self.total_applications 
                for mod, count in self.dropout_counts.items()}
    
    def reset_statistics(self):
        self.dropout_counts = {mod: 0 for mod in self.droppable_modalities}
        self.total_applications = 0


def create_modality_dropout(cfg):
    """Create modality dropout from configuration"""
    droppable = []
    if cfg.USE_IMAGE and cfg.ALLOW_DROP_IMAGE:
        droppable.append('image')
    if cfg.USE_CLINICAL and cfg.ALLOW_DROP_CLINICAL:
        droppable.append('clinical')
    if cfg.USE_LABS and cfg.ALLOW_DROP_LABS:
        droppable.append('labs')
    
    if len(droppable) <= 1:
        print(f"[ModalityDropout] Only {len(droppable)} droppable modality - dropout disabled")
        return None
    
    dropout = ModalityDropout(
        dropout_prob=cfg.MODALITY_DROPOUT_PROB,
        mode=cfg.MODALITY_DROPOUT_MODE,
        droppable_modalities=droppable
    )
    
    print(f"[ModalityDropout] Created: prob={cfg.MODALITY_DROPOUT_PROB}, mode={cfg.MODALITY_DROPOUT_MODE}")
    print(f"  Droppable modalities: {droppable}")
    
    return dropout
