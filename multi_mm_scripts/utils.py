# -*- coding: utf-8 -*-
"""
Utility Functions for Dynamic-t Survival Analysis

Contains:
- Loss functions (CoxPHLoss)
- Metric computation (C-index, AUC, Brier score)
- Data utilities (normalization, checkpoints)
- Breslow estimator, Kaplan-Meier estimator
- Risk stratification, early stopping, schedulers
"""


import os
import json
import pickle
import random
import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import torch
import torch.nn as nn


# ==================== Random Seed ====================

def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int):
    """Initialize random seed for each DataLoader worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


# ==================== Runtime Assertions ====================

def assert_t_fixed_batch(t_month: torch.Tensor, context: str = "") -> None:
    """
 Assert that all samples in batch have the same t_month.

 This is CRITICAL for Cox loss - risk sets must be homogeneous.
 """
    if t_month.numel() == 0:
        return

    t_min = t_month.min().item()
    t_max = t_month.max().item()

    assert t_min == t_max, (
        f"t-fixed batch violation {context}: "
        f"t_month range [{t_min}, {t_max}] should be uniform. "
        f"Mixed-t batches violate Cox proportional hazards assumptions."
    )


def assert_positive_residual(os_days: torch.Tensor, context: str = "") -> None:
    """
 Assert that all residual times (os_days) are positive.
 """
    if os_days.numel() == 0:
        return

    min_os = os_days.min().item()

    assert min_os > 0, (
        f"Non-positive residual time {context}: "
        f"min(os_days)={min_os}. "
        f"Samples with residual<=0 should have been filtered out."
    )


# ==================== Cox Loss ====================

class CoxPHLoss(nn.Module):
    """Cox Partial Likelihood Loss (Negative Log Partial Likelihood)."""

    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, hazard: torch.Tensor, time: torch.Tensor,
                event: torch.Tensor, validate_batch: bool = True) -> torch.Tensor:
        """
 Compute Cox partial likelihood loss.

 Added handling for 0-dim tensors (single sample batches).
 """
        # Ensure tensors are at least 1-dimensional
        if hazard.dim() == 0:
            hazard = hazard.unsqueeze(0)
        if time.dim() == 0:
            time = time.unsqueeze(0)
        if event.dim() == 0:
            event = event.unsqueeze(0)

        # Skip batch if only 1 sample (need pairs for Cox loss)
        if hazard.size(0) < 2:
            return torch.tensor(0.0, device=hazard.device, requires_grad=True)

        if validate_batch:
            assert_positive_residual(time, "in CoxPHLoss")

        order = torch.argsort(time, descending=True)
        hazard = hazard[order]
        event = event[order]

        exp_hazard = torch.exp(hazard)
        log_cumsum = torch.log(torch.cumsum(exp_hazard, dim=0) + self.eps)

        uncensored_likelihood = hazard - log_cumsum
        censored_likelihood = uncensored_likelihood * event

        n_events = event.sum()
        if n_events == 0:
            return torch.tensor(0.0, device=hazard.device, requires_grad=True)

        return -censored_likelihood.sum() / n_events


class StratifiedCoxPHLoss(nn.Module):
    """Stratified Cox Partial Likelihood Loss."""

    def __init__(self,
                 weighting: str = 'events',
                 min_events_per_stratum: int = 1,
                 eps: float = 1e-7):
        super().__init__()
        self.weighting = weighting
        self.min_events = min_events_per_stratum
        self.eps = eps
        self.cox_loss = CoxPHLoss(eps=eps)

    def forward(self,
                hazard: torch.Tensor,
                time: torch.Tensor,
                event: torch.Tensor,
                strata: torch.Tensor) -> torch.Tensor:
        """Compute stratified Cox loss."""
        hazard = hazard.squeeze()
        time = time.squeeze()
        event = event.squeeze()
        strata = strata.squeeze()

        unique_strata = torch.unique(strata)

        losses = []
        weights = []

        for s in unique_strata:
            mask = (strata == s)
            n_samples = mask.sum().item()
            n_events = event[mask].sum().item()

            if n_events < self.min_events:
                continue

            loss_s = self.cox_loss(
                hazard[mask], time[mask], event[mask], validate_batch=False
            )

            if torch.isnan(loss_s) or torch.isinf(loss_s):
                continue

            losses.append(loss_s)

            if self.weighting == 'equal':
                w = 1.0
            elif self.weighting == 'events':
                w = n_events
            elif self.weighting == 'samples':
                w = n_samples
            else:
                w = 1.0

            weights.append(w)

        if len(losses) == 0:
            return torch.tensor(0.0, device=hazard.device, requires_grad=True)

        losses = torch.stack(losses)
        weights = torch.tensor(weights, device=hazard.device, dtype=torch.float32)
        weights = weights / weights.sum()

        return (losses * weights).sum()


# ==================== Discrete Hazard Loss ====================

class DiscreteHazardLoss(nn.Module):
    """
 Discrete-time Logistic Hazard Loss (Nnet-survival style).

 For each sample:
 - Before event: bins have label=0, participate in loss
 - At event bin: label=1, participates in loss
 - After censor: bins are masked out

 Loss is binary cross-entropy per bin, optionally with focal weighting.

 Args:
 num_bins: Number of discrete time bins
 bin_size_days: Size of each bin in days (default 30 for monthly)
 use_focal: Use focal loss for class imbalance
 focal_gamma: Focusing parameter for focal loss
 focal_alpha: Class weight for positive class in focal loss
 pos_weight: Weight for positive class in standard BCE
 label_smoothing: Label smoothing factor (0.0 = no smoothing)
 reduction: 'mean' or 'sum'
 """

    def __init__(
        self,
        num_bins: int = 12,
        bin_size_days: int = 30,
        use_focal: bool = False,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.75,
        pos_weight: float = 1.0,
        label_smoothing: float = 0.0,
        smoothness_reg: float = 0.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.num_bins = num_bins
        self.bin_size_days = bin_size_days
        self.use_focal = use_focal
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing
        self.smoothness_reg = smoothness_reg
        self.reduction = reduction

    def forward(
        self,
        hazard_logits: torch.Tensor,
        time: torch.Tensor,
        event: torch.Tensor,
        t_month: Optional[torch.Tensor] = None,
        validate_batch: bool = True
    ) -> torch.Tensor:
        """
 Compute discrete hazard loss.

 Args:
 hazard_logits: [B, K] logits for each bin
 time: [B] residual survival time in days (time from t_month to event/censor)
 event: [B] event indicator (1=event, 0=censored)
 t_month: [B] optional, prediction timepoint (used for assertions)
 validate_batch: Whether to validate inputs

 Returns:
 Scalar loss tensor
 """
        batch_size = hazard_logits.size(0)
        device = hazard_logits.device

        # Ensure correct shapes
        if hazard_logits.dim() == 1:
            hazard_logits = hazard_logits.unsqueeze(0)

        time = time.view(-1).float()
        event = event.view(-1).float()

        # Convert time to bin index
        time_bins = (time / self.bin_size_days).long()
        time_bins = time_bins.clamp(0, self.num_bins - 1)

        # Create target labels and mask
        labels = torch.zeros(batch_size, self.num_bins, device=device)
        mask = torch.zeros(batch_size, self.num_bins, device=device)

        for i in range(batch_size):
            event_bin = time_bins[i].item()
            is_event = event[i].item() > 0.5

            if is_event:
                # Event occurred: bins 0 to event_bin participate
                mask[i, :event_bin + 1] = 1.0
                labels[i, event_bin] = 1.0
            else:
                # Censored: bins 0 to censor_bin participate with label=0
                mask[i, :event_bin + 1] = 1.0

        # Apply label smoothing
        if self.label_smoothing > 0:
            labels = labels * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Compute loss
        if self.use_focal:
            loss = self._focal_loss(hazard_logits, labels, mask)
        else:
            loss = self._bce_loss(hazard_logits, labels, mask)

        # Add smoothness regularization
        if self.smoothness_reg > 0:
            hazard_probs = torch.sigmoid(hazard_logits)
            smoothness_loss = ((hazard_probs[:, 1:] - hazard_probs[:, :-1]) ** 2).mean()
            loss = loss + self.smoothness_reg * smoothness_loss

        return loss

    def _bce_loss(self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Binary cross-entropy loss with masking."""
        import torch.nn.functional as F
        bce = F.binary_cross_entropy_with_logits(
            logits, labels,
            pos_weight=torch.tensor([self.pos_weight], device=logits.device),
            reduction='none'
        )
        masked_loss = bce * mask
        if self.reduction == 'mean':
            return masked_loss.sum() / mask.sum().clamp(min=1)
        return masked_loss.sum()

    def _focal_loss(self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Focal loss with masking."""
        import torch.nn.functional as F
        probs = torch.sigmoid(logits)
        pt = labels * probs + (1 - labels) * (1 - probs)
        focal_weight = (1 - pt) ** self.focal_gamma
        alpha_weight = labels * self.focal_alpha + (1 - labels) * (1 - self.focal_alpha)
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        focal = alpha_weight * focal_weight * bce
        masked_loss = focal * mask
        if self.reduction == 'mean':
            return masked_loss.sum() / mask.sum().clamp(min=1)
        return masked_loss.sum()


def create_survival_loss(cfg) -> nn.Module:
    """
 Factory function to create appropriate loss based on config.

 Args:
 cfg: Configuration object with SURVIVAL_HEAD_TYPE

 Returns:
 Loss module (CoxPHLoss or DiscreteHazardLoss)
 """
    head_type = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower()

    if head_type == 'discrete':
        dh_cfg = getattr(cfg, 'DISCRETE_HAZARD', None)
        if dh_cfg is None:
            return DiscreteHazardLoss()

        K = dh_cfg.get_num_bins()
        return DiscreteHazardLoss(
            num_bins=K,
            bin_size_days=dh_cfg.BIN_SIZE_DAYS,
            use_focal=dh_cfg.USE_FOCAL_LOSS,
            focal_gamma=dh_cfg.FOCAL_GAMMA,
            focal_alpha=dh_cfg.FOCAL_ALPHA,
            pos_weight=dh_cfg.POS_WEIGHT,
            label_smoothing=dh_cfg.LABEL_SMOOTHING,
            smoothness_reg=dh_cfg.HAZARD_SMOOTHNESS_REG
        )
    else:
        return CoxPHLoss()


# ==================== Survival Criterion (Unified Wrapper) ====================

class SurvivalCriterion(nn.Module):
    """
    Unified loss wrapper that dispatches to CoxPHLoss or DiscreteHazardLoss
    based on cfg.SURVIVAL_HEAD_TYPE.

    Usage:
        criterion = SurvivalCriterion(cfg)
        loss = criterion(outputs, durations_days, events)

    The criterion reads the correct field from outputs dict:
    - Cox:      outputs['risk_score'] -> CoxPHLoss
    - Discrete: outputs['hazard_logits'] -> DiscreteHazardLoss

    Optionally adds auxiliary 1y binary loss if cfg.DISCRETE_HAZARD.AUX_1Y_HEAD is True.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._is_discrete = cfg.is_discrete_head()
        self._inner = create_survival_loss(cfg)

        # Auxiliary 1y head config
        self._aux_1y = (
            self._is_discrete and
            getattr(cfg.DISCRETE_HAZARD, 'AUX_1Y_HEAD', False)
        )
        self._aux_1y_weight = getattr(cfg.DISCRETE_HAZARD, 'AUX_1Y_WEIGHT', 0.3) if self._aux_1y else 0.0

    def forward(self, outputs_or_hazard, durations_days, events, **kwargs):
        """
        Args:
            outputs_or_hazard: Either a dict (model outputs) or tensor (hazard).
                If dict, dispatches based on head type.
                If tensor, treated as hazard/risk_score.
            durations_days: [B] residual survival time in days
            events: [B] event indicator (1=event, 0=censored)

        Returns:
            loss: scalar tensor
            (also stores self.last_aux_loss for logging)
        """
        self.last_aux_loss = 0.0

        if isinstance(outputs_or_hazard, dict):
            outputs = outputs_or_hazard
            if self._is_discrete:
                assert 'hazard_logits' in outputs, (
                    "Discrete head requires 'hazard_logits' in model outputs"
                )
                hazard_logits = outputs['hazard_logits']
                assert hazard_logits.dim() == 2, (
                    f"hazard_logits must be [B, K], got {hazard_logits.shape}"
                )
                main_loss = self._inner(hazard_logits, durations_days, events, **kwargs)

                # Auxiliary 1y binary classification loss
                if self._aux_1y and 'aux_1y_logit' in outputs:
                    aux_loss = self._compute_aux_1y_loss(
                        outputs['aux_1y_logit'], durations_days, events
                    )
                    self.last_aux_loss = aux_loss.item()
                    return main_loss + self._aux_1y_weight * aux_loss

                return main_loss
            else:
                hazard = outputs['risk_score'].squeeze()
                return self._inner(hazard, durations_days, events, **kwargs)
        else:
            # Raw tensor passed directly
            return self._inner(outputs_or_hazard, durations_days, events, **kwargs)

    def _compute_aux_1y_loss(self, aux_logit, durations_days, events):
        """Binary CE loss for I(event within 365 days).

        Target: 1 if event=1 AND duration <= 365, else 0.
        Only includes samples where we can definitively assign the label:
          - event=1 and duration <= 365 → label=1
          - event=1 and duration > 365 → label=0 (died after 1y)
          - event=0 and duration > 365 → label=0 (survived past 1y, censored)
          - event=0 and duration <= 365 → EXCLUDE (censored before 1y, unknown)
        """
        import torch.nn.functional as F

        durations = durations_days.view(-1).float()
        evts = events.view(-1).float()
        logit = aux_logit.view(-1)

        # Build label and mask
        label_1y = ((evts > 0.5) & (durations <= 365.0)).float()
        # Exclude: censored before 365d (ambiguous)
        known = (evts > 0.5) | (durations > 365.0)

        if known.sum() < 1:
            return torch.tensor(0.0, device=aux_logit.device, requires_grad=True)

        loss = F.binary_cross_entropy_with_logits(
            logit[known], label_1y[known], reduction='mean'
        )
        return loss


# ==================== Integrated Brier Score ====================

def compute_integrated_brier_score(
    survival_pred: 'np.ndarray',
    times_grid: 'np.ndarray',
    durations: 'np.ndarray',
    events: 'np.ndarray',
    t_max: float = None,
) -> float:
    """
    Compute Integrated Brier Score (IBS) via trapezoidal integration of
    per-timepoint Brier scores.

    Args:
        survival_pred: [n_samples, n_times] predicted survival probabilities
        times_grid: [n_times] time points corresponding to columns
        durations: [n_samples] observed durations in days
        events: [n_samples] event indicators
        t_max: upper integration limit (default: max of times_grid)

    Returns:
        IBS value (lower is better)
    """
    import numpy as np

    n_samples, n_times = survival_pred.shape
    assert len(times_grid) == n_times

    if t_max is None:
        t_max = times_grid[-1]

    # Fit IPCW censoring distribution (KM on censoring)
    censor_km = KaplanMeierEstimator()
    censor_km.fit(durations, 1 - events)  # flip events for censoring

    brier_scores = []
    valid_times = []

    for j in range(n_times):
        t = times_grid[j]
        if t > t_max:
            break

        s_pred = survival_pred[:, j]

        # Brier score at time t (simplified IPCW)
        bs = 0.0
        n_valid = 0

        for i in range(n_samples):
            G_ti = max(censor_km.get_survival_prob(min(durations[i], t))[0], 1e-8)

            if durations[i] <= t and events[i] == 1:
                # Event before t: should have predicted low survival
                G_ti_inv = 1.0 / max(censor_km.get_survival_prob(durations[i])[0], 1e-8)
                bs += (s_pred[i] ** 2) * G_ti_inv
                n_valid += 1
            elif durations[i] > t:
                # Still alive at t: should have predicted high survival
                G_t_inv = 1.0 / max(censor_km.get_survival_prob(t)[0], 1e-8)
                bs += ((1.0 - s_pred[i]) ** 2) * G_t_inv
                n_valid += 1

        if n_valid > 0:
            brier_scores.append(bs / n_valid)
            valid_times.append(t)

    if len(brier_scores) < 2:
        return float('nan')

    # Trapezoidal integration
    brier_scores = np.array(brier_scores)
    valid_times = np.array(valid_times)
    ibs = np.trapz(brier_scores, valid_times) / (valid_times[-1] - valid_times[0])

    return float(ibs)


# ==================== Discrete Hazard Utilities ====================

class KaplanMeierEstimator:
    """Kaplan-Meier estimator for survival/censoring distribution."""

    def __init__(self):
        self.unique_times_ = None
        self.survival_ = None
        self.is_fitted_ = False

    def fit(self, time: np.ndarray, event: np.ndarray) -> 'KaplanMeierEstimator':
        """Fit Kaplan-Meier estimator."""
        time = np.asarray(time).flatten()
        event = np.asarray(event).flatten()

        unique_times = np.sort(np.unique(time))
        survival = np.ones(len(unique_times))

        for i, t in enumerate(unique_times):
            n_at_risk = (time >= t).sum()
            n_events = ((time == t) & (event == 1)).sum()

            if n_at_risk > 0:
                hazard = n_events / n_at_risk
                if i == 0:
                    survival[i] = 1 - hazard
                else:
                    survival[i] = survival[i-1] * (1 - hazard)
            else:
                survival[i] = survival[i-1] if i > 0 else 1.0

        self.unique_times_ = unique_times
        self.survival_ = survival
        self.is_fitted_ = True

        return self

    def get_survival_prob(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """Get survival probability at time t."""
        if not self.is_fitted_:
            raise RuntimeError("KaplanMeierEstimator not fitted")

        t = np.atleast_1d(np.asarray(t))
        result = np.ones(len(t))

        for i, ti in enumerate(t):
            if ti < self.unique_times_[0]:
                result[i] = 1.0
            else:
                idx = np.searchsorted(self.unique_times_, ti, side='right') - 1
                idx = max(0, min(idx, len(self.survival_) - 1))
                result[i] = self.survival_[idx]

        return result


# ==================== Breslow Estimator ====================

class BreslowEstimator:
    """Breslow Estimator for baseline cumulative hazard."""

    def __init__(self):
        self.baseline_hazard_ = None
        self.baseline_cumhazard_ = None
        self.baseline_survival_ = None
        self.unique_times_ = None
        self.is_fitted_ = False
        self.fitted_ = False

        self.train_hazard_stats_ = None
        self.train_risk_distribution_ = {}
        self.train_n_samples_ = 0
        self.train_n_events_ = 0
        self.t_month_ = None

    def fit(self, hazard: np.ndarray, time: np.ndarray, event: np.ndarray,
            store_distribution: bool = True,
            horizons: Optional[List[float]] = None,
            t_month: Optional[int] = None,
            store_values: bool = False) -> 'BreslowEstimator':
        """Fit Breslow estimator on training data."""
        hazard = np.asarray(hazard).flatten()
        time = np.asarray(time).flatten()
        event = np.asarray(event).flatten().astype(int)

        self.t_month_ = t_month

        self.train_n_samples_ = len(hazard)
        self.train_n_events_ = int(event.sum())
        self.train_hazard_stats_ = {
            'mean': float(np.mean(hazard)),
            'std': float(np.std(hazard)),
            'median': float(np.median(hazard)),
            'min': float(np.min(hazard)),
            'max': float(np.max(hazard))
        }

        event_times = time[event == 1]
        if len(event_times) == 0:
            raise ValueError("No events in training data")

        unique_times = np.sort(np.unique(event_times))
        self.unique_times_ = unique_times

        exp_hazard = np.exp(hazard)
        baseline_hazard = np.zeros(len(unique_times))

        for i, t in enumerate(unique_times):
            at_risk = time >= t
            risk_sum = exp_hazard[at_risk].sum()
            events_at_t = ((time == t) & (event == 1)).sum()

            if risk_sum > 0:
                baseline_hazard[i] = events_at_t / risk_sum

        self.baseline_hazard_ = baseline_hazard
        self.baseline_cumhazard_ = np.cumsum(baseline_hazard)
        self.baseline_survival_ = np.exp(-self.baseline_cumhazard_)
        self.is_fitted_ = True
        self.fitted_ = True

        if store_distribution:
            horizons = horizons or [365.0, 730.0]
            q_grid = np.arange(0, 101, 1)
            for h in horizons:
                risks = self.get_risk_scores(hazard, h)
                dist = {
                    'percentiles': np.percentile(risks, [10, 25, 50, 75, 90]).tolist(),
                    'mean': float(np.mean(risks)),
                    'std': float(np.std(risks)),
                    'min': float(np.min(risks)),
                    'max': float(np.max(risks)),
                    'quantile_grid_p': q_grid.tolist(),
                    'quantile_grid_v': np.percentile(risks, q_grid).tolist(),
                }
                if store_values:
                    dist['values'] = risks.tolist()
                self.train_risk_distribution_[h] = dist

        return self

    def get_cumulative_hazard(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """Get baseline cumulative hazard at time t."""
        if not self.is_fitted_:
            raise RuntimeError("BreslowEstimator not fitted")

        t = np.atleast_1d(np.asarray(t))
        result = np.zeros(len(t))

        for i, ti in enumerate(t):
            if ti < self.unique_times_[0]:
                result[i] = 0.0
            else:
                idx = np.searchsorted(self.unique_times_, ti, side='right') - 1
                idx = max(0, min(idx, len(self.baseline_cumhazard_) - 1))
                result[i] = self.baseline_cumhazard_[idx]

        return result

    def get_survival_prob(self, hazard: Union[float, np.ndarray],
                          horizon: float) -> np.ndarray:
        """Get survival probability at horizon for given log-hazard."""
        hazard = np.atleast_1d(np.asarray(hazard))
        H0 = self.get_cumulative_hazard(horizon)[0]
        return np.exp(-H0 * np.exp(hazard))

    def get_risk_scores(self, hazard: Union[float, np.ndarray],
                        horizon: float) -> np.ndarray:
        """Get normalized risk scores (0-1 range)."""
        return 1.0 - self.get_survival_prob(hazard, horizon)

    def get_percentile(self, hazard: Union[float, np.ndarray],
                       horizon: float) -> np.ndarray:
        """Get risk percentile relative to training distribution."""
        if horizon not in self.train_risk_distribution_:
            raise ValueError(f"Horizon {horizon} not in stored distribution")

        risk = np.atleast_1d(self.get_risk_scores(hazard, horizon))
        dist = self.train_risk_distribution_[horizon]

        if isinstance(dist, dict) and 'values' in dist and dist['values'] is not None:
            train_risks = np.array(dist['values'], dtype=float)
            percentiles = np.zeros(len(risk), dtype=float)
            for i, r in enumerate(risk):
                percentiles[i] = (train_risks < r).mean() * 100.0
            return percentiles

        qv = None
        qp = None
        if isinstance(dist, dict):
            qv = dist.get('quantile_grid_v')
            qp = dist.get('quantile_grid_p')
        if qv is None or qp is None:
            coarse = dist.get('percentiles') if isinstance(dist, dict) else None
            if coarse is None:
                raise ValueError(f"No percentile support stored for horizon {horizon}")
            qp = np.array([10, 25, 50, 75, 90], dtype=float)
            qv = np.array(coarse, dtype=float)
        else:
            qp = np.array(qp, dtype=float)
            qv = np.array(qv, dtype=float)

        qv = np.maximum.accumulate(qv)

        percentiles = np.zeros(len(risk), dtype=float)
        for i, r in enumerate(risk):
            idx = np.searchsorted(qv, r, side='right') - 1
            if idx < 0:
                percentiles[i] = float(qp[0])
            elif idx >= len(qp) - 1:
                percentiles[i] = float(qp[-1])
            else:
                x0, x1 = float(qv[idx]), float(qv[idx + 1])
                y0, y1 = float(qp[idx]), float(qp[idx + 1])
                if x1 <= x0 + 1e-12:
                    percentiles[i] = y1
                else:
                    percentiles[i] = y0 + (r - x0) * (y1 - y0) / (x1 - x0)
        return percentiles

    def save(self, path: str):
        """Save to pickle file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        data = {
            'unique_times': self.unique_times_,
            'baseline_hazard': self.baseline_hazard_,
            'baseline_cumhazard': self.baseline_cumhazard_,
            'baseline_survival': self.baseline_survival_,
            'train_hazard_stats': self.train_hazard_stats_,
            'train_risk_distribution': self.train_risk_distribution_,
            'train_n_samples': self.train_n_samples_,
            'train_n_events': self.train_n_events_,
            't_month': self.t_month_,
            '_version': 4
        }

        with open(path, 'wb') as f:
            pickle.dump(data, f)

        t_str = f" (t={self.t_month_}m)" if self.t_month_ is not None else ""
        print(f"  Saved BreslowEstimator{t_str} to {path}")

    @classmethod
    def load(cls, path: str) -> 'BreslowEstimator':
        """Load from pickle file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        estimator = cls()
        estimator.unique_times_ = data['unique_times']
        estimator.baseline_hazard_ = data['baseline_hazard']
        estimator.baseline_cumhazard_ = data['baseline_cumhazard']
        estimator.baseline_survival_ = data['baseline_survival']
        estimator.train_hazard_stats_ = data.get('train_hazard_stats')
        estimator.train_risk_distribution_ = data.get('train_risk_distribution', {})
        estimator.train_n_samples_ = data.get('train_n_samples', 0)
        estimator.train_n_events_ = data.get('train_n_events', 0)
        estimator.t_month_ = data.get('t_month')
        estimator.is_fitted_ = True
        estimator.fitted_ = True

        t_str = f" (t={estimator.t_month_}m)" if estimator.t_month_ is not None else ""
        print(f"  Loaded BreslowEstimator{t_str} from {path}")

        return estimator


# ==================== Unified Risk Stratifier ====================
# Re-exported from mmrf.risk.

# ==================== Split Management ====================

# ==================== Metrics ====================

def compute_c_index(hazard: np.ndarray, time: np.ndarray,
                    event: np.ndarray) -> float:
    """Compute concordance index."""
    hazard = np.asarray(hazard).flatten()
    time = np.asarray(time).flatten()
    event = np.asarray(event).flatten()

    n = len(hazard)
    concordant = 0
    discordant = 0
    tied = 0

    for i in range(n):
        if event[i] == 0:
            continue

        for j in range(n):
            if i == j:
                continue
            if time[i] < time[j]:
                if hazard[i] > hazard[j]:
                    concordant += 1
                elif hazard[i] < hazard[j]:
                    discordant += 1
                else:
                    tied += 1

    total = concordant + discordant + tied
    if total == 0:
        return np.nan

    return (concordant + 0.5 * tied) / total


def compute_c_index_counts(hazard: np.ndarray, time: np.ndarray,
                           event: np.ndarray) -> Dict[str, float]:
    """
 Compute C-index with concordant/discordant/tied counts.

 This function returns the raw counts needed for comparable pairs weighted
 aggregation across multiple landmarks.

 Args:
 hazard: Array of log-hazard predictions
 time: Array of residual times
 event: Array of event indicators

 Returns:
 Dict with:
 - 'concordant': Number of concordant pairs
 - 'discordant': Number of discordant pairs
 - 'tied': Number of tied pairs
 - 'numerator': concordant + 0.5 * tied
 - 'denominator': total permissible pairs
 - 'c_index': The C-index value
 """
    hazard = np.asarray(hazard).flatten()
    time = np.asarray(time).flatten()
    event = np.asarray(event).flatten()

    n = len(hazard)
    concordant = 0
    discordant = 0
    tied = 0

    for i in range(n):
        if event[i] == 0:
            continue

        for j in range(n):
            if i == j:
                continue
            if time[i] < time[j]:
                if hazard[i] > hazard[j]:
                    concordant += 1
                elif hazard[i] < hazard[j]:
                    discordant += 1
                else:
                    tied += 1

    total = concordant + discordant + tied
    numerator = concordant + 0.5 * tied

    if total == 0:
        c_index = np.nan
    else:
        c_index = numerator / total

    return {
        'concordant': concordant,
        'discordant': discordant,
        'tied': tied,
        'numerator': numerator,
        'denominator': total,
        'c_index': float(c_index)
    }


def compute_c_index_overall(counts_list: List[Dict[str, float]]) -> float:
    """
 Compute overall C-index from multiple landmark counts.

 This implements the comparable pairs weighted aggregation:
 C_overall = sum(numerator_t) / sum(denominator_t)

 This is more stable than mean(C_t) because it weights by the number
 of comparable pairs, reducing the influence of landmarks with few events.

 Args:
 counts_list: List of dicts from compute_c_index_counts()

 Returns:
 Overall C-index
 """
    total_numerator = 0.0
    total_denominator = 0.0

    for counts in counts_list:
        total_numerator += counts['numerator']
        total_denominator += counts['denominator']

    if total_denominator == 0:
        return np.nan

    return total_numerator / total_denominator


def bootstrap_c_index_ci(risk_scores, time, event, n_boot: int = 200,
                         ci: float = 0.95, seed: int = 42):
    """Bootstrap CI for Harrell's C-index.

    Returns (point, lower, upper). Returns NaN bounds when the sample is too
    small (n < 10 or events < 3) or too few bootstrap replicates are valid.
    """
    risk_scores = np.asarray(risk_scores).flatten()
    time = np.asarray(time).flatten()
    event = np.asarray(event).flatten()
    alpha = (1 - ci) / 2
    n = len(risk_scores)
    point = compute_c_index(risk_scores, time, event)
    if n < 10 or event.sum() < 3:
        return point, np.nan, np.nan
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        e = event[idx]
        if e.sum() < 2:
            continue
        c = compute_c_index(risk_scores[idx], time[idx], e)
        if not np.isnan(c):
            boots.append(c)
    if len(boots) < 20:
        return point, np.nan, np.nan
    return (point,
            float(np.percentile(boots, alpha * 100)),
            float(np.percentile(boots, (1 - alpha) * 100)))


def bootstrap_metric_ci(scores, time, event, metric_fn, n_boot: int = 200,
                        ci: float = 0.95, seed: int = 42):
    """Bootstrap CI for an arbitrary metric_fn(scores, time, event) -> float.

    metric_fn must be self-contained (e.g. refit any censoring distribution on
    the resampled data) so that resampling is statistically valid.
    """
    scores = np.asarray(scores).flatten()
    time = np.asarray(time).flatten()
    event = np.asarray(event).flatten()
    alpha = (1 - ci) / 2
    n = len(scores)
    point = metric_fn(scores, time, event)
    if n < 10 or event.sum() < 3 or point is None or np.isnan(point):
        return point, np.nan, np.nan
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        v = metric_fn(scores[idx], time[idx], event[idx])
        if v is not None and not np.isnan(v):
            boots.append(v)
    if len(boots) < 20:
        return point, np.nan, np.nan
    return (point,
            float(np.percentile(boots, alpha * 100)),
            float(np.percentile(boots, (1 - alpha) * 100)))


def compute_time_dependent_auc(hazard: np.ndarray, time: np.ndarray,
                               event: np.ndarray, horizon: float,
                               censoring_dist: Optional[KaplanMeierEstimator] = None) -> float:
    """Compute time-dependent AUC with IPCW correction.

    controls now include time==horizon & event==0 (admin censoring).
    Returns np.nan instead of 0.5 when cases or controls are empty.
    """
    hazard = np.asarray(hazard).flatten()
    time = np.asarray(time).flatten()
    event = np.asarray(event).flatten()

    cases = (time <= horizon) & (event == 1)
    # Controls: survived past horizon, OR admin-censored exactly at horizon
    controls = (time > horizon) | ((time >= horizon) & (event == 0))

    n_cases = cases.sum()
    n_controls = controls.sum()

    if n_cases == 0 or n_controls == 0:
        return np.nan

    if censoring_dist is not None:
        case_weights = 1.0 / np.maximum(censoring_dist.get_survival_prob(time[cases]), 0.01)
        # get_survival_prob returns array even for scalar input, extract scalar
        G_at_horizon = censoring_dist.get_survival_prob(horizon)
        if isinstance(G_at_horizon, np.ndarray):
            G_at_horizon = float(G_at_horizon[0]) if len(G_at_horizon) > 0 else 0.5
        control_weights = 1.0 / max(G_at_horizon, 0.01)
    else:
        case_weights = np.ones(n_cases)
        control_weights = 1.0

    case_hazards = hazard[cases]
    control_hazards = hazard[controls]

    numerator = 0.0
    denominator = 0.0

    for i, h_case in enumerate(case_hazards):
        w_case = case_weights[i]
        for h_control in control_hazards:
            w = w_case * control_weights
            denominator += w
            if h_case > h_control:
                numerator += w
            elif h_case == h_control:
                numerator += 0.5 * w

    if denominator == 0:
        return np.nan

    result = numerator / denominator
    # Ensure scalar return
    if isinstance(result, np.ndarray):
        result = float(result.flat[0])
    return float(result)


def compute_time_dependent_auc_ipcw(hazard: np.ndarray, time: np.ndarray,
                                   event: np.ndarray, horizon: float,
                                   censoring_dist: Optional['KaplanMeierEstimator'] = None) -> float:
    """Alias for compute_time_dependent_auc."""
    return compute_time_dependent_auc(hazard, time, event, horizon, censoring_dist)


# ==================== IPCW Brier Score ====================

def compute_brier_score_ipcw(
    surv_prob: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
    censoring_dist: Optional['KaplanMeierEstimator'] = None,
    eps: float = 0.01
) -> float:
    """
 Compute IPCW Brier Score at time tau (Graf et al. 1999).
 """
    surv_prob = np.asarray(surv_prob).flatten()
    time = np.asarray(time).flatten()
    event = np.asarray(event).flatten()

    n = len(surv_prob)
    if n == 0:
        return np.nan

    if np.any(surv_prob < 0) or np.any(surv_prob > 1):
        surv_prob = np.clip(surv_prob, 0, 1)

    case_mask = (time <= tau) & (event == 1)
    control_mask = (time > tau) | ((time >= tau) & (event == 0))

    if censoring_dist is not None:
        case_weights = np.ones(n)
        if case_mask.sum() > 0:
            G_at_event = censoring_dist.get_survival_prob(time[case_mask])
            case_weights[case_mask] = 1.0 / np.maximum(G_at_event, eps)

        control_weights = np.ones(n)
        if control_mask.sum() > 0:
            G_at_tau = censoring_dist.get_survival_prob(tau)
            if isinstance(G_at_tau, np.ndarray):
                G_at_tau = G_at_tau[0] if len(G_at_tau) > 0 else 0.5
            control_weights[control_mask] = 1.0 / np.maximum(G_at_tau, eps)
    else:
        case_weights = np.ones(n)
        control_weights = np.ones(n)

    case_contribution = case_mask.astype(float) * (surv_prob ** 2) * case_weights
    control_contribution = control_mask.astype(float) * ((1 - surv_prob) ** 2) * control_weights

    total_contribution = case_contribution + control_contribution

    total_weight = (case_mask.astype(float) * case_weights +
                    control_mask.astype(float) * control_weights)

    if total_weight.sum() == 0:
        return np.nan

    brier_score = total_contribution.sum() / total_weight.sum()

    return float(brier_score)


def compute_brier_score_with_breslow(
    log_hazard: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
    breslow: 'BreslowEstimator',
    censoring_dist: Optional['KaplanMeierEstimator'] = None,
    eps: float = 0.01
) -> float:
    """
 Convenience wrapper: Compute IPCW Brier Score from log-hazard using Breslow estimator.
 """
    if not breslow.is_fitted_:
        raise ValueError("BreslowEstimator must be fitted before computing Brier Score")

    surv_prob = breslow.get_survival_prob(log_hazard, tau)

    return compute_brier_score_ipcw(surv_prob, time, event, tau, censoring_dist, eps)


def fit_censoring_km(time: np.ndarray, event: np.ndarray) -> 'KaplanMeierEstimator':
    """
 Fit Kaplan-Meier estimator for censoring distribution G(t) = P(C > t).
 """
    censoring_indicator = 1 - np.asarray(event).flatten()
    km = KaplanMeierEstimator()
    km.fit(time, censoring_indicator)
    return km


# ==================== Bin-Stratified Metrics ====================

def _split_t_bins(
    t_months: np.ndarray,
    bins: Optional[Tuple[Tuple[int, int], ...]] = None
) -> Dict[int, np.ndarray]:
    """
 Split samples by t value into bins.

 Args:
 t_months: Array of t_month values for each sample
 bins: Tuple of (t_min, t_max) tuples defining bin boundaries (inclusive).
 Must be provided explicitly (fail-fast to prevent silent defaults).

 Returns:
 Dict mapping bin_idx -> boolean mask array
 """
    if bins is None:
        raise ValueError(
            "_split_t_bins: `bins` must be provided explicitly from cfg.PATIENT_POOLED.BINS_MONTHS. "
            "No default to prevent silent caliber drift."
        )
    t_months = np.asarray(t_months).flatten()
    masks = {}

    for bin_idx, (t_min, t_max) in enumerate(bins):
        masks[bin_idx] = (t_months >= t_min) & (t_months <= t_max)

    return masks


def compute_bin_weighted_metrics(
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    t_months: np.ndarray,
    bins: Optional[Tuple[Tuple[int, int], ...]] = None,
    min_events: int = 2
) -> Dict[str, Any]:
    """
    Compute bin-stratified C-index with T-STRATIFIED aggregation.

    For each bin, compute C-index PER unique t separately,
    then aggregate using comparable pairs: sum(numerator_t) / sum(denominator_t).
    This avoids cross-t comparison bias.

    overall_weighted uses CONCORDANCE-PAIR weighting (sum_num / sum_den across
    all bins) to be consistent with landmark aggregation. Patient-weighted
    average is returned separately as overall_patient_weighted.

    Args:
        risk_scores: Array of risk scores (log-hazard or similar)
        times: Array of residual survival times
        events: Array of event indicators
        t_months: Array of t_month values for each sample
        bins: Tuple of (t_min, t_max) tuples defining bin boundaries.
              Must be provided explicitly.
        min_events: Minimum events required per bin for valid C-index

    Returns:
        Dict with:
        - 'overall_weighted': Concordance-pair-weighted C-index (primary ES metric)
        - 'overall_patient_weighted': Patient-weighted average C-index (secondary)
        - 'per_bin': List of per-bin results (n, n_events, c_index, numerator, denominator)
        - 'bin_names': List of bin names
    """
    if bins is None:
        raise ValueError("bins must be provided explicitly from cfg.PATIENT_POOLED.BINS_MONTHS")

    risk_scores = np.asarray(risk_scores).flatten()
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()
    t_months = np.asarray(t_months).flatten()

    bin_masks = _split_t_bins(t_months, bins)

    per_bin = []
    # For concordance-pair-weighted overall
    global_num = 0.0
    global_den = 0.0
    # For patient-weighted overall (secondary)
    valid_c_n = []

    for bin_idx in range(len(bins)):
        mask = bin_masks[bin_idx]
        n = int(mask.sum())

        if n < 5:
            per_bin.append({
                'bin_idx': bin_idx,
                'n': n,
                'n_events': 0,
                'c_index': np.nan,
                'numerator': 0.0,
                'denominator': 0.0,
                'status': 'too_few_samples'
            })
            continue

        scores_bin = risk_scores[mask]
        times_bin = times[mask]
        events_bin = events[mask]
        t_months_bin = t_months[mask]
        n_events = int(events_bin.sum())

        if n_events < min_events:
            per_bin.append({
                'bin_idx': bin_idx,
                'n': n,
                'n_events': n_events,
                'c_index': np.nan,
                'numerator': 0.0,
                'denominator': 0.0,
                'status': 'too_few_events'
            })
            continue

        # T-stratified C-index: per unique t, then aggregate by comparable pairs
        unique_ts = np.unique(t_months_bin)
        total_num = 0.0
        total_den = 0.0

        for t_val in unique_ts:
            t_mask = (t_months_bin == t_val)
            if t_mask.sum() < 2 or events_bin[t_mask].sum() < 1:
                continue
            counts = compute_c_index_counts(
                scores_bin[t_mask], times_bin[t_mask], events_bin[t_mask]
            )
            total_num += counts['numerator']
            total_den += counts['denominator']

        if total_den > 0:
            c_index = total_num / total_den
        else:
            c_index = np.nan

        per_bin.append({
            'bin_idx': bin_idx,
            'n': n,
            'n_events': n_events,
            'c_index': float(c_index) if not np.isnan(c_index) else np.nan,
            'numerator': total_num,
            'denominator': total_den,
            'status': 'ok'
        })

        # Accumulate for global concordance-pair-weighted
        global_num += total_num
        global_den += total_den

        if not np.isnan(c_index):
            valid_c_n.append((float(c_index), n))

    # PRIMARY: Concordance-pair-weighted overall (consistent with landmark aggregation)
    if global_den > 0:
        overall_weighted = global_num / global_den
    else:
        overall_weighted = np.nan

    # SECONDARY: Patient-weighted average
    if len(valid_c_n) == 0:
        overall_patient_weighted = np.nan
    else:
        total_n = sum(n for _, n in valid_c_n)
        overall_patient_weighted = sum(c * n for c, n in valid_c_n) / total_n if total_n > 0 else np.nan

    # Generate bin names
    bin_names = [f"{t_min}-{t_max}m" for t_min, t_max in bins]

    return {
        'overall_weighted': float(overall_weighted) if not np.isnan(overall_weighted) else np.nan,
        'overall_patient_weighted': float(overall_patient_weighted) if not np.isnan(overall_patient_weighted) else np.nan,
        'global_numerator': global_num,
        'global_denominator': global_den,
        'per_bin': per_bin,
        'bin_names': bin_names,
        'bins': bins
    }


def compute_auc_effective_samples(
    times: np.ndarray,
    events: np.ndarray,
    horizon: float
) -> Dict[str, int]:
    """
    Compute effective sample counts for IPCW AUC diagnostics.

    Returns n_case, n_control, n_excluded so you can tell when
    AUC is unreliable due to insufficient effective samples.
    """
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()

    n_case = int(((times <= horizon) & (events == 1)).sum())
    n_control = int((times > horizon).sum())
    n_excluded = int(((times <= horizon) & (events == 0)).sum())

    return {
        'n_case': n_case,
        'n_control': n_control,
        'n_excluded': n_excluded,
        'n_total': len(times),
        'auc_reliable': n_case >= 5 and n_control >= 5,
    }



def compute_auc_with_diagnostics(
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    horizon: float,
    censor_km,
    min_cases: int = 5,
    min_controls: int = 5,
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute IPCW AUC with effective sample diagnostics.

    Returns NaN when effective sample count is too low.

    Returns:
        (auc_value, diagnostics_dict)
    """
    eff = compute_auc_effective_samples(times, events, horizon)
    diag = dict(eff)

    if eff['n_case'] < min_cases or eff['n_control'] < min_controls:
        diag['auc'] = np.nan
        diag['reason'] = (
            f"insufficient effective samples: "
            f"n_case={eff['n_case']}, n_control={eff['n_control']}"
        )
        return np.nan, diag

    auc = compute_time_dependent_auc_ipcw(
        risk_scores, times, events, horizon, censor_km
    )
    diag['auc'] = float(auc)
    return float(auc), diag


# ==================== Early Stopping ====================

class EarlyStopping:
    """Early stopping with patience."""

    def __init__(self, patience: int = 20, mode: str = 'max',
                 min_delta: float = 1e-4, min_epoch: int = 0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.min_epoch = min_epoch
        self.best_score = None
        self.best_epoch = 0
        self.early_stop = False

    def __call__(self, score: float, epoch: int) -> bool:
        if score is None or (isinstance(score, float) and np.isnan(score)):
            return False

        if self.best_score is None or (isinstance(self.best_score, float) and np.isnan(self.best_score)):
            self.best_score = score
            self.best_epoch = epoch
            return True

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            return True
        else:
            if epoch >= self.min_epoch and (epoch - self.best_epoch) >= self.patience:
                self.early_stop = True
            return False


# ==================== Learning Rate Scheduler ====================

class WarmupCosineScheduler:
    """Cosine annealing with linear warmup."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int,
                 min_lr: float = 1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch: int):
        group_min_lrs = [min(self.min_lr, base_lr) for base_lr in self.base_lrs]

        if epoch < self.warmup_epochs:
            alpha = epoch / self.warmup_epochs
            lrs = [m + alpha * (lr - m) for lr, m in zip(self.base_lrs, group_min_lrs)]
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            alpha = 0.5 * (1 + np.cos(np.pi * progress))
            lrs = [m + alpha * (lr - m) for lr, m in zip(self.base_lrs, group_min_lrs)]

        for pg, lr in zip(self.optimizer.param_groups, lrs):
            pg['lr'] = lr

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]['lr']


# ==================== Normalization Stats ====================

class NormalizationStats:
    """Container for normalization statistics."""

    def __init__(self, lab_stats: Optional[Dict] = None,
                 age_scaler: Optional[Any] = None):
        self.lab_stats = lab_stats
        self.age_scaler = age_scaler

    def save(self, path: str):
        """Save to pickle file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        save_dict = {
            'lab_stats': self.lab_stats,
            'age_scaler': self.age_scaler,
            '_version': 4
        }

        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)

        print(f"  Saved NormalizationStats to {path}")

    @classmethod
    def load(cls, path: str) -> 'NormalizationStats':
        """Load from pickle file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            stats = cls(
                lab_stats=data.get('lab_stats'),
                age_scaler=data.get('age_scaler')
            )
        else:
            stats = cls()

        print(f"  Loaded NormalizationStats from {path}")
        return stats

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'lab_stats': self.lab_stats,
            'age_scaler': self.age_scaler
        }


def save_normalization_stats(cfg, lab_stats: Dict, age_scaler: Any) -> str:
    """Save normalization stats to config-specified path."""
    stats = NormalizationStats(lab_stats=lab_stats, age_scaler=age_scaler)
    path = cfg.get_normalization_stats_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    stats.save(path)
    return path


def load_normalization_stats(cfg) -> Tuple[Dict, Any]:
    """Load normalization stats from config-specified path."""
    path = cfg.get_normalization_stats_path()

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Normalization stats not found: {path}. "
            f"Run training first to generate these stats."
        )

    stats = NormalizationStats.load(path)
    return stats.lab_stats, stats.age_scaler


# ==================== Checkpoint Utilities ====================

def save_checkpoint(model, optimizer, epoch: int, metrics: Dict,
                    path: str, config=None, normalization_stats=None) -> None:
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    if config is not None:
        checkpoint['config'] = config.to_dict() if hasattr(config, 'to_dict') else None
    if normalization_stats is not None:
        if isinstance(normalization_stats, NormalizationStats):
            checkpoint['normalization_stats'] = normalization_stats.to_dict()
        elif hasattr(normalization_stats, 'to_dict'):
            checkpoint['normalization_stats'] = normalization_stats.to_dict()
        else:
            checkpoint['normalization_stats'] = normalization_stats

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    torch.save(checkpoint, path)


# ==================== Robust Checkpoint Loading ====================

def _strip_state_dict_prefix(state_dict: Dict[str, torch.Tensor], prefix: str = "module.") -> Dict[str, torch.Tensor]:
    """Strip a prefix (e.g., DataParallel's 'module.') from state_dict keys."""
    if not isinstance(state_dict, dict):
        return state_dict
    if not any(k.startswith(prefix) for k in state_dict.keys()):
        return state_dict
    return { (k[len(prefix):] if k.startswith(prefix) else k): v for k, v in state_dict.items() }

def _rebuild_output_head_if_needed(model: torch.nn.Module, state_dict: Dict[str, torch.Tensor], verbose: bool = True) -> bool:
    """
 Fix a common backwards-compat issue where `output_head` used to be an MLP (nn.Sequential)
 but is now a single nn.Linear (or vice-versa).

 Returns True if the model was modified.
 """
    if not hasattr(model, "output_head"):
        return False

    sd_keys = set(state_dict.keys())

    # Checkpoint has MLP head: output_head.0.*, output_head.3.*
    has_mlp = any(k.startswith("output_head.0.") for k in sd_keys) and any(k.startswith("output_head.3.") for k in sd_keys)
    # Checkpoint has linear head: output_head.weight/bias
    has_linear = ("output_head.weight" in sd_keys) and ("output_head.bias" in sd_keys)

    # Model expects what?
    model_sd_keys = set(model.state_dict().keys())
    model_expects_mlp = any(k.startswith("output_head.0.") for k in model_sd_keys) and any(k.startswith("output_head.3.") for k in model_sd_keys)
    model_expects_linear = ("output_head.weight" in model_sd_keys) and ("output_head.bias" in model_sd_keys)

    # Case A: ckpt MLP -> model Linear => rebuild model head to MLP
    if has_mlp and model_expects_linear:
        w0 = state_dict.get("output_head.0.weight", None)
        b0 = state_dict.get("output_head.0.bias", None)
        w3 = state_dict.get("output_head.3.weight", None)
        b3 = state_dict.get("output_head.3.bias", None)
        if w0 is None or b0 is None or w3 is None or b3 is None:
            return False

        hidden, in_features = w0.shape
        out_features, hidden2 = w3.shape
        if hidden2 != hidden:
            # Unexpected; do not try to guess
            return False

        if verbose:
            print(f"[utils] Detected checkpoint with MLP output_head (in={in_features}, hidden={hidden}, out={out_features}). "
                  f"Rebuilding model.output_head to match checkpoint.")
        # Dropout is stateless and disabled in eval; p does not affect loading.
        model.output_head = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(p=0.0),
            nn.Linear(hidden, out_features),
        )
        return True

    # Case B: ckpt Linear -> model MLP => rebuild model head to Linear
    if has_linear and model_expects_mlp:
        w = state_dict.get("output_head.weight", None)
        b = state_dict.get("output_head.bias", None)
        if w is None or b is None:
            return False
        out_features, in_features = w.shape
        if verbose:
            print(f"[utils] Detected checkpoint with Linear output_head (in={in_features}, out={out_features}). "
                  f"Rebuilding model.output_head to match checkpoint.")
        model.output_head = nn.Linear(in_features, out_features)
        return True

    return False

def smart_load_state_dict(
    model: torch.nn.Module,
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
 Load a state_dict with backward-compat fixes.
 - Strips DataParallel prefix ('module.')
 - Rebuilds `output_head` if checkpoint/model disagree on Linear vs MLP naming

 Returns a dict with keys: status, missing_keys, unexpected_keys.
 """
    if state_dict is None:
        raise ValueError("state_dict is None")

    state_dict = _strip_state_dict_prefix(state_dict, prefix="module.")

    # First attempt
    try:
        incompatible = model.load_state_dict(state_dict, strict=strict)
        # In recent PyTorch, strict=True returns None; strict=False returns _IncompatibleKeys
        if incompatible is None:
            return {"status": "ok", "missing_keys": [], "unexpected_keys": []}
        return {"status": "ok", "missing_keys": list(incompatible.missing_keys), "unexpected_keys": list(incompatible.unexpected_keys)}
    except RuntimeError as e:
        # Try rebuilding common incompatible modules (currently: output_head)
        changed = _rebuild_output_head_if_needed(model, state_dict, verbose=verbose)
        if changed:
            try:
                incompatible = model.load_state_dict(state_dict, strict=strict)
                if incompatible is None:
                    return {"status": "ok", "missing_keys": [], "unexpected_keys": []}
                return {"status": "ok", "missing_keys": list(incompatible.missing_keys), "unexpected_keys": list(incompatible.unexpected_keys)}
            except RuntimeError:
                # Fall through to non-strict
                pass

        if strict:
            # Last resort: non-strict load, but report
            incompatible = model.load_state_dict(state_dict, strict=False)
            if verbose:
                mk = list(getattr(incompatible, "missing_keys", []))
                uk = list(getattr(incompatible, "unexpected_keys", []))
                print("[utils][WARN] strict load failed; loaded with strict=False.")
                if mk:
                    print(f"[utils][WARN] Missing keys (first 20): {mk[:20]}")
                if uk:
                    print(f"[utils][WARN] Unexpected keys (first 20): {uk[:20]}")
            return {"status": "partial", "missing_keys": list(incompatible.missing_keys), "unexpected_keys": list(incompatible.unexpected_keys)}

        # If strict=False but still fails, re-raise
        raise

def load_checkpoint(path: str, model, optimizer=None, device: str = 'cuda', verbose: bool = True, strict: bool = True) -> Dict[str, Any]:
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if 'model_state_dict' not in checkpoint:
        raise KeyError(f"Invalid checkpoint (missing 'model_state_dict'): {path}")

    smart_load_state_dict(model, checkpoint['model_state_dict'], strict=strict, verbose=verbose)

    if optimizer is not None and 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict'] is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint


# ==================== Data Utilities ====================

def to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    """Move batch to device."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==================== Logging Utilities ====================

class MetricTracker:
    """Track and log metrics during training."""

    def __init__(self):
        self.history = {}

    def update(self, metrics: Dict[str, float], epoch: int):
        for name, value in metrics.items():
            if name not in self.history:
                self.history[name] = []
            self.history[name].append((epoch, value))

    def get_best(self, metric: str, mode: str = 'max') -> Tuple[int, float]:
        if metric not in self.history:
            return 0, 0.0

        epochs_values = self.history[metric]
        if mode == 'max':
            best_idx = np.argmax([v for _, v in epochs_values])
        else:
            best_idx = np.argmin([v for _, v in epochs_values])

        return epochs_values[best_idx]

    def to_dataframe(self):
        import pandas as pd

        all_epochs = set()
        for values in self.history.values():
            all_epochs.update(e for e, _ in values)

        rows = []
        for epoch in sorted(all_epochs):
            row = {'epoch': epoch}
            for name, values in self.history.items():
                for e, v in values:
                    if e == epoch:
                        row[name] = v
                        break
            rows.append(row)

        return pd.DataFrame(rows)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'MetricTracker':
        tracker = cls()
        with open(path, 'r') as f:
            tracker.history = json.load(f)
        return tracker


# ==================== Reproducibility / Plot Style Utilities ====================

def compute_file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    """Compute SHA256 of a file for provenance tracking."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def get_plot_style(cfg=None) -> Dict[str, str]:
    """Centralized color/style dictionary used across modules."""
    style = {
        'risk': '#C0392B',
        'protective': '#27AE60',
        'neutral': '#7F8C8D',
        'multimodal': '#16A085',
        'primary': '#2C3E50',
        'secondary': '#E74C3C',
        'tertiary': '#3498DB',
        'quaternary': '#9B59B6',
        'highlight': '#F39C12',
        'high_risk': '#C0392B',
        'low_risk': '#27AE60',
    }
    if cfg is None:
        return style
    cfg_style = getattr(cfg, 'PLOT_STYLE', None)
    if isinstance(cfg_style, dict):
        for k, v in cfg_style.items():
            if v is not None:
                style[k] = v
    return style


# ---------------------------------------------------------------------------
# GeneCoordinateMapper  (backward-compat alias)
# ---------------------------------------------------------------------------
class GeneCoordinateMapper:
    """Backward-compatible wrapper for DeepInsightGeneMapper from explain module."""

    def __init__(self, cfg=None, **kwargs):
        try:
            from .explain import DeepInsightGeneMapper
            self._inner = DeepInsightGeneMapper(cfg=cfg, **kwargs)
        except ImportError:
            raise ImportError(
                "GeneCoordinateMapper requires mmrf.explain.DeepInsightGeneMapper. "
                "Import DeepInsightGeneMapper directly from mmrf.explain instead."
            )

    def __getattr__(self, name):
        return getattr(self._inner, name)
