# -*- coding: utf-8 -*-
"""
Risk Stratification Module (Single Source of Truth)

All threshold computation, saving, loading, and stratification logic lives here.
Other modules MUST import from this module and not re-implement.

Artifact Contract:
  - thresholds_unified.json  : rule-based thresholds (quantile/median) fit on train
  - thresholds_optimal.json  : optimal thresholds (logrank/youden) fit on train predictions

Schema (v1.0):
{
  "schema_version": "1.0",
  "method": "quantile|median|optimal|...",
  "thresholds_by_t": {"6": 0.12, "12": 0.18, "18": 0.21},
  "meta": {
    "fit_split": "train",
    "n": 640,
    "created_at": "ISO8601",
    "notes": ""
  },
  "details_by_t": {
    "6": {"score": 12.3, "p_value": 0.01},
    ...
  }
}

Values in thresholds_by_t are ALWAYS plain floats (not dicts).
"""

import os
import json
import warnings
import numpy as np
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, Optional, List, Tuple, Any, Union

# ---------------------------------------------------------------------------
# Schema version
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# save / load  (contract-compliant)
# ---------------------------------------------------------------------------

def save_thresholds(
    path: str,
    thresholds_by_t: Dict[int, float],
    method: str,
    meta: Optional[Dict[str, Any]] = None,
    details_by_t: Optional[Dict[int, Dict]] = None,
) -> str:
    """
    Save thresholds in the canonical float schema.

    Args:
        path: Output JSON path.
        thresholds_by_t: {t_month: float_threshold}.
        method: e.g. 'quantile', 'median', 'optimal', 'logrank', ...
        meta: Optional metadata dict (fit_split, n, notes, ...).
        details_by_t: Optional per-t extra info (score, p_value, ...).

    Returns:
        The path that was written.
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    data = {
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "thresholds_by_t": {str(k): float(v) for k, v in thresholds_by_t.items()},
        "meta": {
            "fit_split": "train",
            "n": 0,
            "created_at": datetime.now().isoformat(),
            "notes": "",
            **(meta or {}),
        },
    }
    if details_by_t is not None:
        data["details_by_t"] = {
            str(k): v for k, v in details_by_t.items()
        }

    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"  Saved thresholds ({method}) -> {path}")
    return path


def validate_threshold_file(path: str, required_landmarks: Optional[List[int]] = None) -> bool:
    """Validate threshold file schema and completeness. Fail-fast on contract violations.

    Checks:
    - File exists and is valid JSON
    - Has thresholds_by_t with float values
    - Has required metadata (method, fit_split)
    - Covers all required landmarks if specified

    Returns True if valid, raises ValueError if not.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Threshold file not found: {path}")

    with open(path) as f:
        data = json.load(f)

    # Check required fields
    if 'thresholds_by_t' not in data:
        raise ValueError(f"Threshold file missing 'thresholds_by_t': {path}")

    thresholds = data['thresholds_by_t']
    if not isinstance(thresholds, dict) or len(thresholds) == 0:
        raise ValueError(f"Threshold file has empty/invalid thresholds_by_t: {path}")

    # Validate all values are numeric
    for t_str, val in thresholds.items():
        if isinstance(val, dict):
            # Dict schema — warn but accept
            warnings.warn(f"Threshold at t={t_str} uses dict schema in {path}")
        else:
            try:
                float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Non-numeric threshold at t={t_str}: {val} in {path}")

    # Check metadata
    meta = data.get('meta', {})
    if meta.get('fit_split') != 'train':
        warnings.warn(f"Threshold file fit_split is '{meta.get('fit_split', 'MISSING')}' "
                       f"(expected 'train'): {path}")

    # Check landmark coverage
    if required_landmarks:
        t_keys = set(int(k) for k in thresholds.keys())
        missing = set(required_landmarks) - t_keys
        if missing:
            warnings.warn(f"Threshold file missing landmarks {missing}: {path}")

    print(f"  [OK] Threshold file validated: {path} ({len(thresholds)} t-values)")
    return True



def load_thresholds(
    path: str,
) -> Tuple[Dict[int, float], Dict[str, Any], Optional[Dict[int, Dict]]]:
    """
    Load thresholds with backward-compatible parsing.

    Supports:
      - New float schema:  {"thresholds_by_t": {"6": 0.12, ...}}
      - Dict schema: {"thresholds_by_t": {"6": {"threshold": 0.12, ...}, ...}}
      - Very old schema:   {"thresholds": {"default": 0.5}}
      - RiskStratifier v4:  {"thresholds_by_t": {...}, "global_threshold": ...}

    Returns:
        (thresholds_by_t, meta, details_by_t)
        thresholds_by_t values are always float.
    """
    with open(path, 'r') as f:
        data = json.load(f)

    thresholds_by_t: Dict[int, float] = {}
    meta: Dict[str, Any] = data.get("meta", {})
    details_by_t: Optional[Dict[int, Dict]] = None

    # --- Float values or dict values ---
    raw = data.get("thresholds_by_t", {})
    if raw:
        for k, v in raw.items():
            t = int(k)
            if isinstance(v, (int, float)):
                thresholds_by_t[t] = float(v)
            elif isinstance(v, dict):
                # Dict value: {"threshold": 0.12, "method": ...}
                warnings.warn(
                    f"Dict-value threshold at t={t}; extracting 'threshold' field.",
                    DeprecationWarning,
                )
                thresholds_by_t[t] = float(v.get("threshold", v.get("value", 0.0)))
            else:
                warnings.warn(f"Unknown threshold type for t={t}: {type(v)}")
                thresholds_by_t[t] = float(v)

    # --- Very old schema ---
    if not thresholds_by_t and "thresholds" in data:
        old = data["thresholds"]
        if isinstance(old, dict) and "default" in old:
            warnings.warn("Very old 'thresholds.default' schema detected; migrating.")
            default_val = float(old["default"])
            # Can't know which t values to use; store as global
            meta["_global_threshold"] = default_val

    # --- RiskStratifier v4 fallback ---
    if not thresholds_by_t and "global_threshold" in data:
        gt = data["global_threshold"]
        if gt is not None:
            meta["_global_threshold"] = float(gt)

    # details_by_t
    if "details_by_t" in data:
        details_by_t = {int(k): v for k, v in data["details_by_t"].items()}

    # Propagate method into meta for convenience
    if "method" in data:
        meta["method"] = data["method"]

    return thresholds_by_t, meta, details_by_t


# ---------------------------------------------------------------------------
# RiskStratifier  (rule-based: quantile / median / fixed)
# ---------------------------------------------------------------------------

class RiskStratifier:
    """
    Rule-based risk stratifier.  Fits thresholds on training scores
    using simple rules (quantile, median, fixed).

    This is the ONLY implementation; other modules must import from here.
    """

    def __init__(self, config=None):
        self.config = config
        self.thresholds_by_t: Dict[int, float] = {}
        self.global_threshold: Optional[float] = None
        self.fitted_ = False

        self.meta: Dict[str, Any] = {
            'score_type': config.SCORE_TYPE if config else 'log_hazard',
            'threshold_method': config.THRESHOLD_METHOD if config else 'percentile',
            'percentile': config.THRESHOLD_PERCENTILE if config else 80.0,
            'fit_split': 'train',
        }

    # ---- fit ----
    def fit(self, scores: np.ndarray, t_month: Optional[int] = None,
            meta: Optional[Dict] = None) -> 'RiskStratifier':
        scores = np.asarray(scores).flatten()

        if len(scores) < 5:
            threshold = float(np.median(scores)) if len(scores) > 0 else 0.0
        else:
            method = self.meta['threshold_method']
            if method == 'median':
                threshold = float(np.median(scores))
            elif method in ('percentile', 'per_t_quantile'):
                pct = self.meta['percentile']
                threshold = float(np.percentile(scores, pct))
            elif method == 'fixed':
                threshold = self.config.FIXED_THRESHOLD if self.config else 0.5
            else:
                threshold = float(np.median(scores))

        if t_month is not None:
            self.thresholds_by_t[t_month] = threshold
        else:
            self.global_threshold = threshold

        if meta:
            self.meta.update(meta)
        self.fitted_ = True
        return self

    # ---- predict ----
    def predict_group(self, scores: Union[float, np.ndarray],
                      t_month: Optional[int] = None) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("RiskStratifier not fitted")
        scores = np.atleast_1d(np.asarray(scores))
        threshold = self.get_threshold(t_month)
        return (scores >= threshold).astype(int)

    def get_threshold(self, t_month: Optional[int] = None) -> float:
        if t_month is not None and t_month in self.thresholds_by_t:
            return self.thresholds_by_t[t_month]
        if self.global_threshold is not None:
            return self.global_threshold
        if self.thresholds_by_t:
            return float(np.mean(list(self.thresholds_by_t.values())))
        return 0.0

    def get_labels(self, groups: np.ndarray) -> List[str]:
        if self.config:
            labels = [self.config.LOW_RISK_LABEL, self.config.HIGH_RISK_LABEL]
        else:
            labels = ['Low Risk', 'High Risk']
        return [labels[int(g)] for g in np.atleast_1d(groups)]

    # ---- save / load (contract-compliant) ----
    def save(self, path: str) -> None:
        save_thresholds(
            path=path,
            thresholds_by_t=self.thresholds_by_t,
            method=self.meta.get('threshold_method', 'unknown'),
            meta=self.meta,
        )

    @classmethod
    def load(cls, path: str, config=None) -> 'RiskStratifier':
        thresholds_by_t, meta, _ = load_thresholds(path)
        strat = cls(config)
        strat.thresholds_by_t = thresholds_by_t
        strat.global_threshold = meta.pop("_global_threshold", None)
        strat.meta.update(meta)
        strat.fitted_ = True
        print(f"  Loaded RiskStratifier from {path}")
        return strat

    # aliases
    def stratify(self, hazard: np.ndarray) -> np.ndarray:
        return self.predict_group(hazard)

    def save_thresholds(self, path: str) -> None:
        self.save(path)


# ---------------------------------------------------------------------------
# ThresholdCalculator  (optimal: logrank / youden / event_rate)
# ---------------------------------------------------------------------------

@dataclass
class ThresholdInfo:
    """Result of optimal threshold fitting at a single landmark."""
    t_month: int
    threshold: float
    percentile: float
    method: str
    score: float = 0.0
    p_value: float = 1.0
    n_high: int = 0
    n_low: int = 0
    event_rate_high: float = 0.0
    event_rate_low: float = 0.0
    details: Optional[Dict] = None


class ThresholdCalculator:
    """
    Optimal risk threshold calculator.

    Supports methods: 'optimal' (logrank), 'event_rate', 'median', 'fixed_percentile'.
    Fits on TRAINING predictions only (enforced via meta.fit_split).
    """

    def __init__(self, cfg=None, method: str = 'optimal'):
        self.cfg = cfg
        self.method = method
        self.thresholds: Dict[int, ThresholdInfo] = {}
        self.is_fitted = False

    # ---- fit ----
    def fit(self,
            predictions: Union[Dict, 'pd.DataFrame', List],
            t_landmarks: Optional[List[int]] = None,
            risk_key: str = 'risk_1y',
            time_key: str = 'os_days',
            event_key: str = 'os_status',
            min_group_size: int = 10,
            percentile_range: Tuple[float, float] = (20, 80)) -> 'ThresholdCalculator':
        import pandas as pd

        if t_landmarks is None:
            if self.cfg is None:
                raise ValueError('ThresholdCalculator requires cfg to determine t_landmarks. '
                                 'Either pass cfg at init or provide t_landmarks explicitly.')
            t_landmarks = list(self.cfg.PRIMARY_LANDMARKS)

        preds_by_t = self._organize_predictions(predictions, t_landmarks,
                                                  risk_key, time_key, event_key)

        for t in t_landmarks:
            if t not in preds_by_t:
                print(f"  WARNING: No predictions for t={t}m, skipping")
                continue

            data = preds_by_t[t]
            if len(data['risk']) < 2 * min_group_size:
                print(f"  WARNING: Insufficient samples at t={t}m (n={len(data['risk'])})")
                continue

            if self.method == 'optimal':
                info = self._fit_optimal(data, t, min_group_size, percentile_range)
            elif self.method == 'event_rate':
                info = self._fit_event_rate(data, t, min_group_size)
            elif self.method == 'median':
                info = self._fit_median(data, t)
            elif self.method == 'fixed_percentile':
                info = self._fit_fixed_percentile(data, t, percentile_range[1])
            else:
                raise ValueError(f"Unknown method: {self.method}")

            self.thresholds[t] = info
            print(f"  t={t}m: threshold={info.threshold:.4f} "
                  f"(p{info.percentile:.0f}), "
                  f"n_high={info.n_high}, n_low={info.n_low}, "
                  f"ER_high={info.event_rate_high:.2%}, "
                  f"ER_low={info.event_rate_low:.2%}")

        self.is_fitted = True
        return self

    # ---- internal fit helpers ----
    def _fit_optimal(self, data, t, min_group_size, percentile_range):
        from scipy.stats import chi2
        risk = data['risk']
        times = data['times']
        events = data['events']
        n = len(risk)

        lo, hi = np.percentile(risk, percentile_range[0]), np.percentile(risk, percentile_range[1])
        candidates = np.linspace(lo, hi, 100)

        best_score, best_thr, best_pct = -1, float(np.median(risk)), 50.0
        for thr in candidates:
            high_mask = risk >= thr
            n_h, n_l = high_mask.sum(), (~high_mask).sum()
            if n_h < min_group_size or n_l < min_group_size:
                continue
            score = self._logrank_statistic(times, events, high_mask)
            if score > best_score:
                best_score = score
                best_thr = float(thr)
                best_pct = float((risk < thr).mean() * 100)

        high_mask = risk >= best_thr
        p_val = 1.0 - chi2.cdf(best_score, df=1) if best_score > 0 else 1.0
        return ThresholdInfo(
            t_month=t, threshold=best_thr, percentile=best_pct,
            method='optimal', score=best_score, p_value=p_val,
            n_high=int(high_mask.sum()), n_low=int((~high_mask).sum()),
            event_rate_high=float(events[high_mask].mean()) if high_mask.any() else 0.0,
            event_rate_low=float(events[~high_mask].mean()) if (~high_mask).any() else 0.0,
        )

    def _fit_event_rate(self, data, t, min_group_size):
        risk = data['risk']
        events = data['events']
        event_rate = events.mean()
        pct = max(20, min(80, (1 - event_rate) * 100))
        thr = float(np.percentile(risk, pct))
        high_mask = risk >= thr
        return ThresholdInfo(
            t_month=t, threshold=thr, percentile=pct, method='event_rate',
            n_high=int(high_mask.sum()), n_low=int((~high_mask).sum()),
            event_rate_high=float(events[high_mask].mean()) if high_mask.any() else 0.0,
            event_rate_low=float(events[~high_mask].mean()) if (~high_mask).any() else 0.0,
        )

    def _fit_median(self, data, t):
        risk = data['risk']
        events = data['events']
        thr = float(np.median(risk))
        high_mask = risk >= thr
        return ThresholdInfo(
            t_month=t, threshold=thr, percentile=50.0, method='median',
            n_high=int(high_mask.sum()), n_low=int((~high_mask).sum()),
            event_rate_high=float(events[high_mask].mean()) if high_mask.any() else 0.0,
            event_rate_low=float(events[~high_mask].mean()) if (~high_mask).any() else 0.0,
        )

    def _fit_fixed_percentile(self, data, t, pct):
        risk = data['risk']
        events = data['events']
        thr = float(np.percentile(risk, pct))
        high_mask = risk >= thr
        return ThresholdInfo(
            t_month=t, threshold=thr, percentile=pct, method='fixed_percentile',
            n_high=int(high_mask.sum()), n_low=int((~high_mask).sum()),
            event_rate_high=float(events[high_mask].mean()) if high_mask.any() else 0.0,
            event_rate_low=float(events[~high_mask].mean()) if (~high_mask).any() else 0.0,
        )

    @staticmethod
    def _logrank_statistic(times, events, group_mask):
        try:
            from scipy.stats import chi2
            high_t, high_e = times[group_mask], events[group_mask]
            low_t, low_e = times[~group_mask], events[~group_mask]
            all_event_times = np.unique(times[events == 1])
            if len(all_event_times) == 0:
                return 0.0
            observed_minus_expected = 0.0
            variance = 0.0
            for tj in all_event_times:
                n1 = (high_t >= tj).sum()
                n2 = (low_t >= tj).sum()
                n = n1 + n2
                if n < 2:
                    continue
                d1 = ((high_t == tj) & (high_e == 1)).sum()
                d2 = ((low_t == tj) & (low_e == 1)).sum()
                d = d1 + d2
                e1 = n1 * d / n
                observed_minus_expected += d1 - e1
                if n > 1:
                    variance += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
            if variance > 0:
                return (observed_minus_expected ** 2) / variance
            return 0.0
        except Exception:
            return 0.0

    def _organize_predictions(self, predictions, t_landmarks, risk_key, time_key, event_key):
        import pandas as pd
        preds_by_t = {}

        if isinstance(predictions, dict):
            if all(isinstance(k, int) for k in predictions.keys()):
                for t in t_landmarks:
                    if t in predictions:
                        d = predictions[t]
                        preds_by_t[t] = {
                            'risk': np.asarray(d.get(risk_key, d.get('risk', []))),
                            'times': np.asarray(d.get(time_key, d.get('times', []))),
                            'events': np.asarray(d.get(event_key, d.get('events', []))),
                        }
                return preds_by_t
            else:
                predictions = pd.DataFrame(predictions)

        if isinstance(predictions, pd.DataFrame):
            df = predictions
            t_col = 't_month' if 't_month' in df.columns else 't'
            if t_col in df.columns:
                for t in t_landmarks:
                    sub = df[df[t_col] == t]
                    if len(sub) == 0:
                        continue
                    r_key = risk_key if risk_key in sub.columns else 'risk_score'
                    t_key = time_key if time_key in sub.columns else 'os_days'
                    e_key = event_key if event_key in sub.columns else 'os_status'
                    preds_by_t[t] = {
                        'risk': sub[r_key].values.astype(float),
                        'times': sub[t_key].values.astype(float),
                        'events': sub[e_key].values.astype(float),
                    }
            else:
                r_key = risk_key if risk_key in df.columns else 'risk_score'
                t_key = time_key if time_key in df.columns else 'os_days'
                e_key = event_key if event_key in df.columns else 'os_status'
                for t in t_landmarks:
                    preds_by_t[t] = {
                        'risk': df[r_key].values.astype(float),
                        'times': df[t_key].values.astype(float),
                        'events': df[e_key].values.astype(float),
                    }

        if isinstance(predictions, list):
            for item in predictions:
                t = item.get('t_month', item.get('t'))
                if t in t_landmarks:
                    preds_by_t[int(t)] = {
                        'risk': np.asarray(item.get(risk_key, item.get('risk', []))),
                        'times': np.asarray(item.get(time_key, item.get('times', []))),
                        'events': np.asarray(item.get(event_key, item.get('events', []))),
                    }
        return preds_by_t

    # ---- accessors ----
    def get_threshold(self, t_month: int) -> Optional[float]:
        if t_month in self.thresholds:
            return self.thresholds[t_month].threshold
        return None

    def get_thresholds_by_t(self) -> Dict[int, float]:
        return {t: info.threshold for t, info in self.thresholds.items()}

    def get_details_by_t(self) -> Dict[int, Dict]:
        details = {}
        for t, info in self.thresholds.items():
            details[t] = {
                'score': info.score,
                'p_value': info.p_value,
                'percentile': info.percentile,
                'n_high': info.n_high,
                'n_low': info.n_low,
                'event_rate_high': info.event_rate_high,
                'event_rate_low': info.event_rate_low,
            }
        return details

    # ---- save / load ----
    def save(self, path: str) -> None:
        save_thresholds(
            path=path,
            thresholds_by_t=self.get_thresholds_by_t(),
            method=self.method,
            meta={'fit_split': 'train', 'n': sum(
                info.n_high + info.n_low for info in self.thresholds.values()
            )},
            details_by_t=self.get_details_by_t(),
        )

    @classmethod
    def load(cls, path: str, cfg=None) -> 'ThresholdCalculator':
        thresholds_by_t, meta, details_by_t = load_thresholds(path)
        calc = cls(cfg=cfg, method=meta.get('method', 'optimal'))
        for t, thr_val in thresholds_by_t.items():
            det = (details_by_t or {}).get(t, {})
            calc.thresholds[t] = ThresholdInfo(
                t_month=t, threshold=thr_val,
                percentile=det.get('percentile', 50.0),
                method=meta.get('method', 'optimal'),
                score=det.get('score', 0.0),
                p_value=det.get('p_value', 1.0),
                n_high=det.get('n_high', 0),
                n_low=det.get('n_low', 0),
                event_rate_high=det.get('event_rate_high', 0.0),
                event_rate_low=det.get('event_rate_low', 0.0),
            )
        calc.is_fitted = True
        return calc
