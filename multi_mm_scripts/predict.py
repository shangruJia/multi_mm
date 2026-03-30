# -*- coding: utf-8 -*-
"""
Prediction Module

Model inference and prediction utilities.

Usage:
 predictor = SurvivalPredictor.from_checkpoint(cfg, checkpoint_path, device)

 # Single patient prediction
 result = predictor.predict_single(patient_data, t_month=12)

 # Batch prediction
 results = predictor.predict_batch(dataloader)
"""

import os
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from .utils import (
    BreslowEstimator, NormalizationStats,
    load_checkpoint, to_device, load_normalization_stats
)
from .risk import load_thresholds as _load_thresholds_contract


@dataclass
class PredictionResult:
    """Single-sample prediction container.

 Supports arbitrary prediction horizons via dict fields while keeping
 Convenience fields for 1y/2y survival and risk.

 Added head_type and rank_score fields.
       For discrete head, log_hazard is set to NaN (not a log-hazard).
 """

    patient_id: str
    t_month: int
    t_days: float
    log_hazard: float  # Cox: true log-hazard; Discrete: NaN (use rank_score)
    rank_score: float = 0.0  # Monotonic risk score for ranking (both heads)
    head_type: str = 'cox'  # 'cox' or 'discrete'

    # Dynamic horizons (days -> value)
    survival_by_horizon: Dict[float, float] = field(default_factory=dict)
    risk_by_horizon: Dict[float, float] = field(default_factory=dict)
    risk_percentile_by_horizon: Dict[float, float] = field(default_factory=dict)

    # Populated when horizons include 1y/2y
    survival_1y: Optional[float] = None
    survival_2y: Optional[float] = None
    risk_1y: Optional[float] = None
    risk_2y: Optional[float] = None
    risk_percentile_1y: Optional[float] = None

    # Stratification
    risk_group: Optional[int] = None
    risk_label: Optional[str] = None

    # Outcomes (if available)
    os_days: Optional[float] = None
    os_status: Optional[float] = None

    def get_survival(self, horizon_days: float) -> Optional[float]:
        h = float(horizon_days)
        if h in self.survival_by_horizon:
            return self.survival_by_horizon.get(h)
        if abs(h - 365.0) < 1e-6:
            return self.survival_1y
        if abs(h - 730.0) < 1e-6:
            return self.survival_2y
        return None

    def get_risk(self, horizon_days: float) -> Optional[float]:
        h = float(horizon_days)
        if h in self.risk_by_horizon:
            return self.risk_by_horizon.get(h)
        if abs(h - 365.0) < 1e-6:
            return self.risk_1y
        if abs(h - 730.0) < 1e-6:
            return self.risk_2y
        return None

    def get_risk_percentile(self, horizon_days: float) -> Optional[float]:
        h = float(horizon_days)
        if h in self.risk_percentile_by_horizon:
            return self.risk_percentile_by_horizon.get(h)
        if abs(h - 365.0) < 1e-6:
            return self.risk_percentile_1y
        return None

    def to_dict(self, cfg: Optional['Config'] = None) -> Dict[str, Any]:
        base = {
            'patient_id': self.patient_id,
            't_month': self.t_month,
            't_days': self.t_days,
            'log_hazard': self.log_hazard,
            'rank_score': self.rank_score,
            'head_type': self.head_type,
            'risk_group': self.risk_group,
            'risk_label': self.risk_label,
            'os_days': self.os_days,
            'os_status': self.os_status,
        }

        # Add dynamic horizon columns if a Config is provided
        if cfg is not None and hasattr(cfg, 'HORIZONS_DAYS'):
            for h in sorted(list(cfg.HORIZONS_DAYS)):
                label = cfg.format_horizon_label(h) if hasattr(cfg, 'format_horizon_label') else str(int(round(float(h))))
                base[f'survival_{label}'] = self.get_survival(h)
                base[f'risk_{label}'] = self.get_risk(h)
                base[f'risk_pct_{label}'] = self.get_risk_percentile(h)

        # Convenience columns (always present)
        base['survival_1y'] = self.survival_1y
        base['survival_2y'] = self.survival_2y
        base['risk_1y'] = self.risk_1y
        base['risk_2y'] = self.risk_2y
        base['risk_percentile_1y'] = self.risk_percentile_1y

        return base


class SurvivalPredictor:
    """
 V5 Route B: Survival prediction with per-t Breslow support.

 Key features:
 - Loads per-t Breslow estimators automatically
 - Selects appropriate Breslow based on input t_month
 - Falls back to global Breslow if per-t not available
 """

    def __init__(self,
                 cfg: Config,
                 model: nn.Module,
                 breslow_estimators: Dict[Union[int, str], BreslowEstimator],
                 device: str = 'cuda'):
        """
 Args:
 cfg: Configuration object
 model: Trained model
 breslow_estimators: Dict mapping t_month to BreslowEstimator
 device: Device for inference
 """
        self.cfg = cfg
        self.model = model.to(device)
        self.model.eval()
        self.device = device

        # Per-t Breslow estimators
        self.breslow_estimators = breslow_estimators

        # Unified thresholds (optional, loaded from thresholds_unified.json)
        self.thresholds_by_t: Dict[int, float] = {}
        self.thresholds_meta: Dict[str, Any] = {}

        # Normalization stats (loaded in from_checkpoint)
        self.lab_stats: Optional[Dict] = None
        self.age_scaler = None

        # Global Breslow (fallback)
        primary_t = getattr(cfg, 'MONITOR_T_MONTH', None)
        self.breslow_global = None

        # Prefer explicitly saved global objects if present
        if 'global' in breslow_estimators:
            self.breslow_global = breslow_estimators.get('global')

        # Otherwise choose monitor t if available
        if self.breslow_global is None and primary_t is not None and primary_t in breslow_estimators:
            self.breslow_global = breslow_estimators[primary_t]

        # Otherwise choose first available per-t entry
        if self.breslow_global is None:
            available_ts = [t for t in breslow_estimators.keys() if isinstance(t, int)]
            if available_ts:
                self.breslow_global = breslow_estimators[sorted(available_ts)[0]]

        # Track head type
        self._is_discrete = cfg.is_discrete_head()

        print(f"\nSurvivalPredictor initialized:")
        print(f"  Head type: {cfg.SURVIVAL_HEAD_TYPE}")
        if self._is_discrete:
            print(f"  Discrete head: Breslow NOT used (survival from surv_curve)")
        else:
            print(f"  Per-t Breslow: {list(breslow_estimators.keys())}")
            print(f"  Global Breslow: {'Yes' if self.breslow_global else 'No'}")

    @classmethod
    def from_checkpoint(cls,
                        cfg: Config,
                        checkpoint_path: str,
                        device: str = 'cuda') -> 'SurvivalPredictor':
        """
 Load predictor from checkpoint.

 V5: Also loads per-t Breslow estimators.

 Args:
 cfg: Configuration
 checkpoint_path: Path to model checkpoint
 device: Device

 Returns:
 SurvivalPredictor instance
 """
        from .model import create_model

        # Create model
        model = create_model(cfg)

        # Load checkpoint
        ckpt = load_checkpoint(checkpoint_path, model, device=device)
        print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

        # Fail-fast validation for prediction stage
        if hasattr(cfg, 'validate'):
            cfg.validate('predict')

        # Load normalization stats (required for meaningful prediction)
        lab_stats, age_scaler = load_normalization_stats(cfg)

        # Load per-t Breslow estimators (optional but recommended for calibrated risk/probability)
        breslow_estimators = cls._load_per_t_breslow(cfg)

        predictor = cls(cfg, model, breslow_estimators, device=device)

        # Attach normalization stats (for external patient_data inference if needed)
        predictor.lab_stats = lab_stats
        predictor.age_scaler = age_scaler

        # Load unified thresholds (preferred)
        thresholds_by_t, thresholds_meta = cls._load_unified_thresholds(cfg)
        predictor.thresholds_by_t = thresholds_by_t
        predictor.thresholds_meta = thresholds_meta

        if getattr(getattr(cfg, 'RISK_STRATIFICATION', None), 'ENABLED', False) and not predictor.thresholds_by_t:
            print(f"  Warning: Risk stratification enabled but no thresholds found. "
                  f"Expected: {cfg.get_unified_thresholds_path()} or {cfg.get_optimal_thresholds_path()}")

        return predictor

    @staticmethod
    def _load_per_t_breslow(cfg: Config) -> Dict[Union[int, str], BreslowEstimator]:
        """
 V5 Route B: Load all per-t Breslow estimators.
 For discrete head, returns empty dict (Breslow not used).

 Returns:
 Dict mapping t_month to BreslowEstimator
 """
        # Discrete head: no Breslow needed
        if cfg.is_discrete_head():
            print("  [INFO] Discrete head: skipping Breslow loading (not needed)")
            return {}

        breslow_estimators = {}

        t_list = cfg.get_breslow_t_list(stage='predict')
        for t in t_list:
            path = cfg.get_breslow_path(t_month=t)
            if os.path.exists(path):
                try:
                    breslow = BreslowEstimator.load(path)
                    breslow_estimators[t] = breslow
                except Exception as e:
                    print(f"  Warning: Failed to load Breslow t={t}m: {e}")

        # Also try global Breslow
        global_path = cfg.get_breslow_path()
        if os.path.exists(global_path) and 'global' not in breslow_estimators:
            try:
                breslow = BreslowEstimator.load(global_path)
                breslow_estimators['global'] = breslow
            except Exception as e:
                print(f"  Warning: Failed to load global Breslow: {e}")

        return breslow_estimators

    @staticmethod
    @staticmethod
    def _load_unified_thresholds(cfg: Config) -> Tuple[Dict[int, float], Dict[str, Any]]:
        """
        Load thresholds with priority: optimal > unified.
        Uses risk.load_thresholds for backward-compatible parsing.

        Returns:
            (thresholds_by_t, meta)
        """
        thresholds_by_t: Dict[int, float] = {}
        meta: Dict[str, Any] = {}

        # Priority 1: optimal thresholds (from analysis stage)
        if hasattr(cfg, 'get_optimal_thresholds_path'):
            opt_path = cfg.get_optimal_thresholds_path()
            if os.path.exists(opt_path):
                try:
                    thresholds_by_t, meta, _ = _load_thresholds_contract(opt_path)
                    if thresholds_by_t:
                        print(f"  Loaded optimal thresholds from {opt_path}")
                        return thresholds_by_t, meta
                except Exception as e:
                    print(f"  Warning: Failed to read optimal thresholds: {opt_path}: {e}")

        # Priority 2: unified thresholds (from training stage)
        if hasattr(cfg, 'get_unified_thresholds_path'):
            uni_path = cfg.get_unified_thresholds_path()
            if os.path.exists(uni_path):
                try:
                    thresholds_by_t, meta, _ = _load_thresholds_contract(uni_path)
                    if thresholds_by_t:
                        print(f"  Loaded unified thresholds from {uni_path}")
                        return thresholds_by_t, meta
                except Exception as e:
                    print(f"  Warning: Failed to read unified thresholds: {uni_path}: {e}")

        return thresholds_by_t, meta

    def _get_threshold_for_t(self, t_month: int) -> Optional[float]:
        """Get threshold for given t_month from unified thresholds."""
        if not self.thresholds_by_t:
            return None
        if t_month in self.thresholds_by_t:
            return float(self.thresholds_by_t[t_month])
        # Nearest t as fallback
        available_ts = sorted(self.thresholds_by_t.keys())
        nearest_t = min(available_ts, key=lambda t: abs(t - t_month))
        return float(self.thresholds_by_t[nearest_t])

    def _score_for_stratification(self, result: PredictionResult) -> float:
        """Choose which score to use for risk grouping based on config / threshold meta.

 If score_type indicates probability/risk, this function uses the horizon specified
 in thresholds_meta (if present) or cfg.PRIMARY_HORIZON_DAYS.

 For discrete head, defaults to rank_score (not log_hazard which is NaN).
 """
        # Prefer meta score_type if present (to avoid mismatch)
        score_type = None
        if isinstance(self.thresholds_meta, dict):
            score_type = self.thresholds_meta.get('score_type') or self.thresholds_meta.get('SCORE_TYPE')
        if not score_type and hasattr(self.cfg, 'RISK_STRATIFICATION'):
            score_type = getattr(self.cfg.RISK_STRATIFICATION, 'SCORE_TYPE', None)

        # Default fallback: use rank_score (works for both heads)
        if score_type is None:
            return float(result.rank_score)

        st = str(score_type).lower()
        if st in ('exp_hazard', 'exp_eta', 'exp'):
            if result.head_type == 'discrete':
                return float(result.rank_score)  # exp(log_hazard) not meaningful for discrete
            return float(np.exp(result.log_hazard))

        # Probability/risk score at a specific horizon
        if st in ('p_2y', 'prob_2y', 'risk_2y', 'p', 'prob', 'risk') or st.startswith('p_'):
            horizon_days = None
            if isinstance(self.thresholds_meta, dict):
                horizon_days = self.thresholds_meta.get('horizon_days')
            if horizon_days is None and hasattr(self.cfg, 'PRIMARY_HORIZON_DAYS'):
                horizon_days = getattr(self.cfg, 'PRIMARY_HORIZON_DAYS', 730.0)

            # Parse patterns like p_730d / p_1y
            if st.startswith('p_') and horizon_days is None:
                m = re.match(r"p_(\d+)d", st)
                if m:
                    horizon_days = float(m.group(1))
                else:
                    m2 = re.match(r"p_(\d+)y", st)
                    if m2:
                        horizon_days = float(m2.group(1)) * 365.0

            horizon_days = float(horizon_days) if horizon_days is not None else 730.0
            v = result.get_risk(horizon_days)
            return float(v) if v is not None else float(result.rank_score)

        # default: rank_score (safe for both heads)
        return float(result.rank_score)

    def _get_breslow_for_t(self, t_month: int) -> Optional[BreslowEstimator]:
        """
 V5 Route B: Get appropriate Breslow for given t_month.

 Priority:
 1. Exact match for t_month
 2. Nearest t_month in estimators
 3. Global Breslow

 Args:
 t_month: Prediction time point

 Returns:
 BreslowEstimator or None
 """
        # Exact match
        if t_month in self.breslow_estimators:
            return self.breslow_estimators[t_month]

        # Nearest match
        available_ts = [t for t in self.breslow_estimators.keys() if isinstance(t, int)]
        if available_ts:
            nearest_t = min(available_ts, key=lambda t: abs(t - t_month))
            return self.breslow_estimators[nearest_t]

        # Global fallback
        if 'global' in self.breslow_estimators:
            return self.breslow_estimators['global']

        return self.breslow_global

    def _ensure_batch_dim(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure tensors represent a single-sample batch with a leading batch dimension.

 This is mainly used for external inference (predict_for_patient / predict_single),
 where inputs may be unbatched (e.g., [T, L] instead of [B, T, L]).
 """
        out: Dict[str, Any] = dict(batch)

        for k, v in list(out.items()):
            if not isinstance(v, torch.Tensor):
                continue

            # Scalars -> [1]
            if v.dim() == 0:
                out[k] = v.unsqueeze(0)
                continue

            # Common single-sample shapes -> add batch dim
            if k in ('lab_values', 'lab_mask') and v.dim() == 2:
                out[k] = v.unsqueeze(0)
                continue
            if k in ('drug_usage',) and v.dim() == 2:
                out[k] = v.unsqueeze(0)
                continue
            if k in ('image',) and v.dim() == 3:
                out[k] = v.unsqueeze(0)
                continue

            # 1D vectors / masks -> [1, ...]
            if v.dim() == 1 and k not in ('patient_id',):
                out[k] = v.unsqueeze(0)
                continue

        # Force masks to boolean where appropriate
        for mk in ('lab_attn_mask', 'drug_attn_mask', 'window_mask'):
            if mk in out and isinstance(out[mk], torch.Tensor):
                out[mk] = out[mk].bool()

        return out

    @torch.no_grad()
    def predict_single(self,
                       batch: Dict[str, torch.Tensor],
                       t_month: Optional[int] = None) -> PredictionResult:
        """
 Make prediction for a single patient.

 V5: Uses per-t Breslow for accurate calibration.

 Args:
 batch: Patient data dict (single sample)
 t_month: Override t_month for Breslow selection

 Returns:
 PredictionResult
 """
        # Ensure batch dimension
        batch = self._ensure_batch_dim(batch)

        batch = to_device(batch, self.device)

        # Forward pass
        output = self.model(batch)
        if self._is_discrete:
            rank_score_val = float(output['risk_score'].cpu().numpy().flatten()[0])
            log_hazard_val = float('nan')  # Not a log-hazard for discrete head
        else:
            log_hazard_val = float(output['risk_score'].cpu().numpy().flatten()[0])
            rank_score_val = log_hazard_val  # For Cox, rank_score == log_hazard

        # Get t_month
        if t_month is None:
            t_month = int(batch.get('t_month', torch.tensor([12])).cpu().numpy().flatten()[0])

        t_days = float(t_month * self.cfg.TIME_BIN_SIZE_DAYS)

        # Get patient ID
        patient_id = batch.get('patient_id', ['unknown'])[0]
        if isinstance(patient_id, torch.Tensor):
            patient_id = str(patient_id.item())

        # Create result
        result = PredictionResult(
            patient_id=patient_id,
            t_month=t_month,
            t_days=t_days,
            log_hazard=log_hazard_val,
            rank_score=rank_score_val,
            head_type='discrete' if self._is_discrete else 'cox',
        )

        if self._is_discrete:
            # Discrete head: extract survival via bin interpolation ()
            surv_curve = output.get('surv_curve', output.get('surv_prob'))
            if surv_curve is not None:
                surv_np = surv_curve[0].cpu().numpy()  # [K]
                K_bins = len(surv_np)
                bin_size = float(self.cfg.DISCRETE_HAZARD.BIN_SIZE_DAYS)
                # Derive per-bin hazard probs
                hazard_probs_np = np.zeros(K_bins)
                for kb in range(K_bins):
                    s_prev = 1.0 if kb == 0 else surv_np[kb - 1]
                    if s_prev > 1e-8:
                        hazard_probs_np[kb] = 1.0 - surv_np[kb] / s_prev
                    else:
                        hazard_probs_np[kb] = 0.0

                horizons = list(getattr(self.cfg, 'HORIZONS_DAYS', [365.0, 730.0]))
                for h_day in horizons:
                    h_day = float(h_day)
                    max_edge = bin_size * K_bins
                    if h_day >= max_edge:
                        s = float(surv_np[-1])
                    else:
                        q = h_day / bin_size
                        if abs(q - round(q)) < 1e-8 and q > 0:
                            k = int(round(q)) - 1
                            frac = 1.0
                        else:
                            k = int(h_day // bin_size)
                            frac = (h_day - k * bin_size) / bin_size
                        s_prev = 1.0 if k == 0 else float(surv_np[k - 1])
                        one_minus_p = max(1.0 - hazard_probs_np[k], 1e-8)
                        s = s_prev * (one_minus_p ** frac)
                    r = 1.0 - s
                    result.survival_by_horizon[h_day] = s
                    result.risk_by_horizon[h_day] = r
                    if abs(h_day - 365.0) < 1e-6:
                        result.survival_1y = s
                        result.risk_1y = r
                    if abs(h_day - 730.0) < 1e-6:
                        result.survival_2y = s
                        result.risk_2y = r
        else:
            # Cox head: Use per-t Breslow
            breslow = self._get_breslow_for_t(t_month)
            if breslow is not None and breslow.is_fitted_:
                horizons = list(getattr(self.cfg, 'HORIZONS_DAYS', [365.0, 730.0]))
                for h in horizons:
                    h = float(h)
                    s = float(breslow.get_survival_prob(log_hazard_val, h)[0])
                    r = float(breslow.get_risk_scores(log_hazard_val, h)[0])
                    result.survival_by_horizon[h] = s
                    result.risk_by_horizon[h] = r

                    # Convenience fields
                    if abs(h - 365.0) < 1e-6:
                        result.survival_1y = s
                        result.risk_1y = r
                    if abs(h - 730.0) < 1e-6:
                        result.survival_2y = s
                        result.risk_2y = r

                    # Percentile (if distribution supports it)
                    try:
                        pct = float(breslow.get_percentile(log_hazard_val, h)[0])
                        result.risk_percentile_by_horizon[h] = pct
                        if abs(h - 365.0) < 1e-6:
                            result.risk_percentile_1y = pct
                    except Exception:
                        pass

        # Risk stratification (prefer unified frozen thresholds)
        score_for_group = self._score_for_stratification(result)
        thr = self._get_threshold_for_t(t_month)

        if thr is not None:
            result.risk_group = int((score_for_group >= thr))
            # Label
            if hasattr(self.cfg, 'RISK_STRATIFICATION'):
                low = getattr(self.cfg.RISK_STRATIFICATION, 'LOW_RISK_LABEL', 'Low Risk')
                high = getattr(self.cfg.RISK_STRATIFICATION, 'HIGH_RISK_LABEL', 'High Risk')
                result.risk_label = high if result.risk_group == 1 else low
            else:
                result.risk_label = 'High Risk' if result.risk_group == 1 else 'Low Risk'

        # Original outcomes
        if 'os_days' in batch:
            result.os_days = float(batch['os_days'].cpu().numpy().flatten()[0])
        if 'os_status' in batch:
            result.os_status = float(batch['os_status'].cpu().numpy().flatten()[0])

        return result

    @torch.no_grad()
    def predict_batch(self,
                      dataloader: DataLoader,
                      use_per_t_breslow: bool = True) -> List[PredictionResult]:
        """
 Make predictions for a batch of patients.

 V5: Optionally uses per-t Breslow for each sample.

 Args:
 dataloader: DataLoader with patient data
 use_per_t_breslow: Whether to use per-t Breslow (V5)

 Returns:
 List of PredictionResult
 """
        results = []

        for batch in dataloader:
            batch = to_device(batch, self.device)

            # Forward pass
            output = self.model(batch)
            risk_scores = output['risk_score'].cpu().numpy().flatten()

            # Get t_months
            t_months = batch.get('t_month', torch.zeros(len(risk_scores)))
            t_months = t_months.cpu().numpy().flatten()

            # Get patient IDs
            patient_ids = batch.get('patient_id', [f'patient_{i}' for i in range(len(risk_scores))])

            # Get outcomes
            os_days = batch.get('os_days', torch.zeros(len(risk_scores))).cpu().numpy().flatten()
            os_status = batch.get('os_status', torch.zeros(len(risk_scores))).cpu().numpy().flatten()

            # Get surv_curve for discrete head (batch level)
            surv_curve_batch = None
            if self._is_discrete:
                sc = output.get('surv_curve', output.get('surv_prob'))
                if sc is not None:
                    surv_curve_batch = sc.cpu().numpy()  # [B, K]

            # Process each sample
            for i in range(len(risk_scores)):
                t_month = int(t_months[i])
                rank_score_val = float(risk_scores[i])
                if self._is_discrete:
                    log_hazard_val = float('nan')
                else:
                    log_hazard_val = rank_score_val

                result = PredictionResult(
                    patient_id=str(patient_ids[i]) if not isinstance(patient_ids[i], str) else patient_ids[i],
                    t_month=t_month,
                    t_days=float(t_month * self.cfg.TIME_BIN_SIZE_DAYS),
                    log_hazard=log_hazard_val,
                    rank_score=rank_score_val,
                    head_type='discrete' if self._is_discrete else 'cox',
                    os_days=float(os_days[i]),
                    os_status=float(os_status[i])
                )

                if self._is_discrete and surv_curve_batch is not None:
                    # Discrete: extract survival via bin interpolation ()
                    surv_np = surv_curve_batch[i]  # [K]
                    K_bins = len(surv_np)
                    bin_size = float(self.cfg.DISCRETE_HAZARD.BIN_SIZE_DAYS)
                    # Derive per-bin hazard probs from surv_curve
                    # surv_curve[k] = prod_{j<=k}(1-p_j)
                    # So (1-p_k) = surv_curve[k] / surv_curve[k-1]
                    hazard_probs_np = np.zeros(K_bins)
                    for kb in range(K_bins):
                        s_prev = 1.0 if kb == 0 else surv_np[kb - 1]
                        if s_prev > 1e-8:
                            hazard_probs_np[kb] = 1.0 - surv_np[kb] / s_prev
                        else:
                            hazard_probs_np[kb] = 0.0

                    horizons = list(getattr(self.cfg, 'HORIZONS_DAYS', [365.0, 730.0]))
                    for h_day in horizons:
                        h_day = float(h_day)
                        max_edge = bin_size * K_bins
                        if h_day >= max_edge:
                            s = float(surv_np[-1])
                        else:
                            q = h_day / bin_size
                            if abs(q - round(q)) < 1e-8 and q > 0:
                                k = int(round(q)) - 1
                                frac = 1.0
                            else:
                                k = int(h_day // bin_size)
                                frac = (h_day - k * bin_size) / bin_size
                            s_prev = 1.0 if k == 0 else float(surv_np[k - 1])
                            one_minus_p = max(1.0 - hazard_probs_np[k], 1e-8)
                            s = s_prev * (one_minus_p ** frac)
                        r = 1.0 - s
                        result.survival_by_horizon[h_day] = s
                        result.risk_by_horizon[h_day] = r
                        if abs(h_day - 365.0) < 1e-6:
                            result.survival_1y = s
                            result.risk_1y = r
                        if abs(h_day - 730.0) < 1e-6:
                            result.survival_2y = s
                            result.risk_2y = r
                else:
                    # Cox: Use per-t Breslow
                    if use_per_t_breslow:
                        breslow = self._get_breslow_for_t(t_month)
                    else:
                        breslow = self.breslow_global
                    if breslow is not None and breslow.is_fitted_:
                        horizons = list(getattr(self.cfg, 'HORIZONS_DAYS', [365.0, 730.0]))
                        for h in horizons:
                            h = float(h)
                            s = float(breslow.get_survival_prob(log_hazard_val, h)[0])
                            r = float(breslow.get_risk_scores(log_hazard_val, h)[0])
                            result.survival_by_horizon[h] = s
                            result.risk_by_horizon[h] = r
                            if abs(h - 365.0) < 1e-6:
                                result.survival_1y = s
                                result.risk_1y = r
                            if abs(h - 730.0) < 1e-6:
                                result.survival_2y = s
                                result.risk_2y = r

                            # Percentile (if distribution supports it)
                            try:
                                pct = float(breslow.get_percentile(log_hazard_val, h)[0])
                                result.risk_percentile_by_horizon[h] = pct
                                if abs(h - 365.0) < 1e-6:
                                    result.risk_percentile_1y = pct
                            except Exception:
                                pass

                # Risk stratification (prefer unified frozen thresholds)
                score_for_group = self._score_for_stratification(result)
                thr = self._get_threshold_for_t(t_month)

                if thr is not None:
                    result.risk_group = int((score_for_group >= thr))
                    if hasattr(self.cfg, 'RISK_STRATIFICATION'):
                        low = getattr(self.cfg.RISK_STRATIFICATION, 'LOW_RISK_LABEL', 'Low Risk')
                        high = getattr(self.cfg.RISK_STRATIFICATION, 'HIGH_RISK_LABEL', 'High Risk')
                        result.risk_label = high if result.risk_group == 1 else low
                    else:
                        result.risk_label = 'High Risk' if result.risk_group == 1 else 'Low Risk'

                results.append(result)

        return results

    def predict_for_patient(self,
                            patient_data: Dict[str, np.ndarray],
                            t_months: Optional[List[int]] = None) -> List[PredictionResult]:
        """
 Make predictions for a single patient at multiple time points.

 Args:
 patient_data: Dict with patient features
 t_months: List of t values to predict at (default: MONITOR_T_LIST)

 Returns:
 List of PredictionResult, one per t
 """
        if t_months is None:
            t_months = self.cfg.MONITOR_T_LIST

        results = []

        for t in t_months:
            # Create batch with specific t
            batch = self._create_batch_for_t(patient_data, t)
            result = self.predict_single(batch, t_month=t)
            results.append(result)

        return results

    def _create_batch_for_t(self,
                            patient_data: Dict[str, np.ndarray],
                            t_month: int) -> Dict[str, torch.Tensor]:
        """Create a *single-sample* batch dict for a specific t value.

 This mirrors DynamicSurvivalDataset masking semantics:
 - window_mask: bool [T], where bins < t_month
 - time_mask/drug_mask: float [T] (backward-compat)
 - lab_attn_mask/drug_attn_mask: bool [T], controlled by cfg.MISSING_DATA.*_ATTEND_EMPTY_BINS

 Notes:
 This utility is intended for external inference only (not training).
 It expects patient_data to already be normalized using the same stats as training.
 """
        T = int(self.cfg.NUM_TIME_BINS)
        t_month = int(t_month)

        window_mask = (np.arange(T) < t_month)  # [T] bool

        batch: Dict[str, torch.Tensor] = {}

        # -------------------- Image --------------------
        if 'image' in patient_data and patient_data['image'] is not None:
            img = patient_data['image']
            # Accept either CHW or HWC; prefer CHW for the model
            if img.ndim == 3 and img.shape[-1] in (1, 2, 3, 4) and img.shape[0] not in (1, 2, 3, 4):
                img = img.transpose(2, 0, 1)
            batch['image'] = torch.from_numpy(img).float()
        if 'image_mask' in patient_data and patient_data['image_mask'] is not None:
            batch['image_mask'] = torch.tensor(patient_data['image_mask'], dtype=torch.float32)

        # -------------------- Demographics --------------------
        if 'demographics' in patient_data and patient_data['demographics'] is not None:
            batch['demographics'] = torch.from_numpy(patient_data['demographics']).float()

        md = getattr(self.cfg, 'MISSING_DATA', None)

        # -------------------- Labs --------------------
        if 'lab_values' in patient_data and patient_data['lab_values'] is not None:
            lab_values = np.asarray(patient_data['lab_values'], dtype=np.float32)
            # Ensure [T, L]
            if lab_values.ndim == 2 and lab_values.shape[0] != T and lab_values.shape[1] == T:
                lab_values = lab_values.T
            assert lab_values.shape[0] == T, f"lab_values first dim must be T={T}, got {lab_values.shape}"

            L = int(lab_values.shape[1])
            lab_values = lab_values.copy()
            lab_values[~window_mask] = 0.0
            batch['lab_values'] = torch.from_numpy(lab_values)

            if 'lab_mask' in patient_data and patient_data['lab_mask'] is not None:
                lab_mask = np.asarray(patient_data['lab_mask'], dtype=np.float32)
                if lab_mask.ndim == 2 and lab_mask.shape[0] != T and lab_mask.shape[1] == T:
                    lab_mask = lab_mask.T
                assert lab_mask.shape == lab_values.shape, f"lab_mask shape mismatch: {lab_mask.shape} vs {lab_values.shape}"
                lab_mask = lab_mask.copy()
                lab_mask[~window_mask] = 0.0
            else:
                # Infer mask from finite values
                lab_mask = np.isfinite(lab_values).astype(np.float32)

            batch['lab_mask'] = torch.from_numpy(lab_mask)

            lab_obs_mask = (lab_mask.sum(axis=-1) > 0)  # [T] bool
            batch['lab_obs_mask'] = torch.from_numpy(lab_obs_mask.astype(np.float32))

            attend_empty = True if md is None else bool(getattr(md, 'LAB_ATTEND_EMPTY_BINS', True))
            lab_attn_mask = window_mask.copy() if attend_empty else (window_mask & lab_obs_mask)
            batch['lab_attn_mask'] = torch.from_numpy(lab_attn_mask.astype(bool))

            # Optional features (safe defaults for inference)
            lab_density = (lab_mask.sum(axis=-1) / max(1, L)).astype(np.float32)
            lab_density[~window_mask] = 0.0
            batch['lab_density'] = torch.from_numpy(lab_density)

            lab_any = lab_obs_mask.astype(np.float32)
            lab_any[~window_mask] = 0.0
            batch['lab_any'] = torch.from_numpy(lab_any)

        # -------------------- Drugs --------------------
        if 'drug_usage' in patient_data and patient_data['drug_usage'] is not None:
            drug_usage = np.asarray(patient_data['drug_usage'], dtype=np.float32)
            # Ensure [T, D]
            if drug_usage.ndim == 2 and drug_usage.shape[0] != T and drug_usage.shape[1] == T:
                drug_usage = drug_usage.T
            assert drug_usage.shape[0] == T, f"drug_usage first dim must be T={T}, got {drug_usage.shape}"

            D = int(drug_usage.shape[1])
            drug_usage = drug_usage.copy()
            drug_usage[~window_mask] = 0.0
            batch['drug_usage'] = torch.from_numpy(drug_usage)

            drug_obs_mask = (drug_usage.sum(axis=-1) > 0)  # [T] bool
            batch['drug_obs_mask'] = torch.from_numpy(drug_obs_mask.astype(np.float32))

            attend_empty = True if md is None else bool(getattr(md, 'DRUG_ATTEND_EMPTY_BINS', True))
            drug_attn_mask = window_mask.copy() if attend_empty else (window_mask & drug_obs_mask)
            batch['drug_attn_mask'] = torch.from_numpy(drug_attn_mask.astype(bool))

            drug_density = (drug_usage.sum(axis=-1) / max(1, D)).astype(np.float32)
            drug_density[~window_mask] = 0.0
            batch['drug_density'] = torch.from_numpy(drug_density)

            drug_any = drug_obs_mask.astype(np.float32)
            drug_any[~window_mask] = 0.0
            batch['drug_any'] = torch.from_numpy(drug_any)

        # -------------------- Masks + Time --------------------
        batch['window_mask'] = torch.from_numpy(window_mask.astype(bool))
        batch['time_mask'] = torch.from_numpy(window_mask.astype(np.float32))
        batch['drug_mask'] = torch.from_numpy(window_mask.astype(np.float32))

        batch['t_month'] = torch.tensor(t_month, dtype=torch.long)
        batch['t_days'] = torch.tensor(float(t_month * self.cfg.TIME_BIN_SIZE_DAYS), dtype=torch.float32)

        return batch


def create_predictor(cfg: Config, device: str = 'cuda') -> SurvivalPredictor:
    """
 Convenience function to create predictor from config.

 Args:
 cfg: Configuration
 device: Device

 Returns:
 SurvivalPredictor
 """
    checkpoint_path = cfg.get_best_model_path()

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    return SurvivalPredictor.from_checkpoint(cfg, checkpoint_path, device)


# ==================== Evaluation Functions ====================

def evaluate_predictions(results: List[PredictionResult]) -> Dict[str, float]:
    """
 Compute evaluation metrics from predictions.

 Args:
 results: List of PredictionResult

 Returns:
 Dict of metrics
 """
    from .utils import compute_c_index, compute_time_dependent_auc

    # Filter results with valid outcomes
    valid_results = [r for r in results if r.os_days is not None and r.os_status is not None]

    if not valid_results:
        return {}

    # Use rank_score for ranking (works for both cox and discrete heads)
    rank_scores = np.array([r.rank_score for r in valid_results])
    os_days = np.array([r.os_days for r in valid_results])
    os_status = np.array([r.os_status for r in valid_results])

    metrics = {
        'c_index': compute_c_index(rank_scores, os_days, os_status),
        'n_samples': len(valid_results),
        'n_events': int(os_status.sum())
    }

    # Per-t metrics
    t_months = np.array([r.t_month for r in valid_results])
    unique_ts = np.unique(t_months)

    for t in unique_ts:
        mask = t_months == t
        if mask.sum() > 10:
            metrics[f'c_index_t{t}'] = compute_c_index(
                rank_scores[mask],
                os_days[mask],
                os_status[mask]
            )

    return metrics


# ==================== Entry Point ====================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run predictions')
    parser.add_argument('--max_t', type=int, default=18)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--out_csv', type=str, default=None,
                        help='Optional path to save predictions CSV')
    parser.add_argument('--require_breslow', action='store_true',
                        help='Fail if Breslow estimators are missing')
    parser.add_argument('--require_thresholds', action='store_true',
                        help='Fail if thresholds are missing when stratification is enabled')

    args = parser.parse_args()

    # Create config
    cfg = Config(landmark_months=args.max_t, dynamic_mode=True)
    cfg.DEVICE = args.device
    if hasattr(cfg, 'create_dirs'):
        cfg.create_dirs()

    # Create predictor
    predictor = create_predictor(cfg, args.device)
    # Optional dependency requirements
    if args.require_breslow and predictor.breslow_global is None and not predictor.breslow_estimators:
        raise FileNotFoundError('Breslow estimators required but none were loaded')
    if args.require_thresholds and getattr(getattr(cfg,'RISK_STRATIFICATION',None),'ENABLED',False):
        if not predictor.thresholds_by_t:
            raise FileNotFoundError('Thresholds required but none were loaded')

    # Create eval loader
    from .dataset import create_eval_loader
    loader = create_eval_loader(cfg, split=args.split)

    # Run predictions
    results = predictor.predict_batch(loader)
    # Save predictions
    out_csv = args.out_csv
    if out_csv is None:
        out_csv = cfg.get_predictions_path(split=args.split)
    try:
        import csv
        with open(out_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            horizons = list(getattr(cfg, 'HORIZONS_DAYS', [365.0, 730.0]))
            horizon_labels = [cfg.format_horizon_label(h) if hasattr(cfg, 'format_horizon_label') else str(int(round(float(h)))) for h in horizons]
            header = ['patient_id', 't_month', 'rank_score', 'log_hazard']
            for lab in horizon_labels:
                header.append(f'survival_{lab}')
            for lab in horizon_labels:
                header.append(f'risk_{lab}')
            # Optional percentiles
            for lab in horizon_labels:
                header.append(f'risk_pct_{lab}')
            header += ['risk_group','risk_label','os_days','os_status']
            writer.writerow(header)
            for r in results:
                row = [r.patient_id, r.t_month, r.rank_score, r.log_hazard]
                for h in horizons:
                    row.append(r.get_survival(h))
                for h in horizons:
                    row.append(r.get_risk(h))
                for h in horizons:
                    row.append(r.get_risk_percentile(h))
                row += [r.risk_group, r.risk_label, r.os_days, r.os_status]
                writer.writerow(row)
        print(f"\nSaved predictions: {out_csv}")
    except Exception as e:
        print(f"Warning: failed to save predictions CSV: {e}")

    # Evaluate
    metrics = evaluate_predictions(results)

    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
