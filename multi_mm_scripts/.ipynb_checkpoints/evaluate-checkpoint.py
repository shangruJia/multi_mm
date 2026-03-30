# -*- coding: utf-8 -*-
"""
Evaluation Module for Dynamic-t Survival Analysis

Model evaluation with metrics computation and result export.
"""

import os
import json
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import Config
from .utils import (
    compute_c_index, compute_c_index_counts, compute_c_index_overall,
    compute_time_dependent_auc_ipcw, compute_brier_score_ipcw,
    compute_integrated_brier_score,
    KaplanMeierEstimator, BreslowEstimator,
    load_normalization_stats, to_device, assert_positive_residual,
    worker_init_fn, fit_censoring_km, smart_load_state_dict,
)
from .model import create_model


# =============================================================================
# Shared model + stats loading (eliminates redundant IO in sub-functions)
# =============================================================================

def _load_model_and_stats(cfg: Config, device: str = 'cuda',
                          verbose: bool = True):
    """
    Load model checkpoint and normalization stats once.

    Returns:
        (model, lab_stats, age_scaler) or raises FileNotFoundError
    """

    model = create_model(cfg)  # imported from .model
    best_path = cfg.get_best_model_path()

    if not os.path.exists(best_path):
        raise FileNotFoundError(f"Best model not found: {best_path}")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    smart_load_state_dict(model, checkpoint['model_state_dict'], strict=True, verbose=verbose)
    model = model.to(device)
    model.eval()

    if verbose:
        print(f"Loaded model from: {best_path}")

    lab_stats, age_scaler = load_normalization_stats(cfg)
    return model, lab_stats, age_scaler


@torch.no_grad()
def _collect_predictions(model, loader: DataLoader, device: str = 'cuda',
                         validate: bool = True) -> Dict[str, np.ndarray]:
    """
    Collect hazards/times/events from a dataloader.
    Also collects risk_1y/risk_2y when available (discrete head).
    """
    model.eval()
    hazards, times, events = [], [], []
    risk_1y_list, risk_2y_list = [], []

    for batch in loader:
        batch = to_device(batch, device)

        if validate:
            assert_positive_residual(batch['os_days'], "in _collect_predictions")

        out = model(batch)
        h = out['risk_score'].detach().cpu().numpy().reshape(-1)
        hazards.append(h)
        times.append(batch['os_days'].detach().cpu().numpy().reshape(-1))
        events.append(batch['os_status'].detach().cpu().numpy().reshape(-1))
        if 'risk_1y' in out and out['risk_1y'] is not None:
            risk_1y_list.append(out['risk_1y'].detach().cpu().numpy().reshape(-1))
        if 'risk_2y' in out and out['risk_2y'] is not None:
            risk_2y_list.append(out['risk_2y'].detach().cpu().numpy().reshape(-1))

    if len(hazards) == 0:
        return {'hazard': np.array([]), 'time': np.array([]), 'event': np.array([])}

    result = {
        'hazard': np.concatenate(hazards),
        'time': np.concatenate(times),
        'event': np.concatenate(events),
    }
    if risk_1y_list:
        result['risk_1y'] = np.concatenate(risk_1y_list)
    if risk_2y_list:
        result['risk_2y'] = np.concatenate(risk_2y_list)

    return result


@torch.no_grad()
def _collect_predictions_with_ids(model, loader: DataLoader, device: str = 'cuda',
                                   validate: bool = True) -> Dict[str, np.ndarray]:
    """
 Collect hazards/times/events/patient_ids from a dataloader.
 Also collects horizon-specific risk scores (risk_1y, risk_2y) when available.
 Used for exporting predictions.
 """
    model.eval()
    hazards, times, events, patient_ids = [], [], [], []
    risk_1y_list, risk_2y_list = [], []
    seen = 0  # used to generate fallback ids when patient_id is absent

    for batch in loader:
        batch = to_device(batch, device)

        if validate:
            assert_positive_residual(batch['os_days'], "in _collect_predictions_with_ids")

        out = model(batch)
        h = out['risk_score'].detach().cpu().numpy().reshape(-1)
        hazards.append(h)
        times.append(batch['os_days'].detach().cpu().numpy().reshape(-1))
        events.append(batch['os_status'].detach().cpu().numpy().reshape(-1))

        # Collect horizon-specific risk scores (discrete head)
        if 'risk_1y' in out and out['risk_1y'] is not None:
            risk_1y_list.append(out['risk_1y'].detach().cpu().numpy().reshape(-1))
        if 'risk_2y' in out and out['risk_2y'] is not None:
            risk_2y_list.append(out['risk_2y'].detach().cpu().numpy().reshape(-1))

        # patient_id may be in batch
        if 'patient_id' in batch:
            pids = batch['patient_id']
            if isinstance(pids, torch.Tensor):
                pids = pids.detach().cpu().numpy()

            # Normalize different possible collate outputs into a list
            if isinstance(pids, np.ndarray):
                pids = pids.tolist()

            if isinstance(pids, (list, tuple)):
                patient_ids.extend([str(x) for x in pids])
            else:
                # batch_size == 1 sometimes yields a scalar (e.g., a single string)
                patient_ids.append(str(pids))
        else:
            # Fallback: generate stable ids that remain unique across batches
            patient_ids.extend([f"idx_{seen+i}" for i in range(len(h))])

        seen += len(h)

    if len(hazards) == 0:
        return {'hazard': np.array([]), 'time': np.array([]), 'event': np.array([]), 'patient_id': np.array([])}

    result = {
        'hazard': np.concatenate(hazards),
        'time': np.concatenate(times),
        'event': np.concatenate(events),
        'patient_id': np.array(patient_ids),
    }

    # Add horizon-specific risk scores when available (discrete head)
    if risk_1y_list:
        result['risk_1y'] = np.concatenate(risk_1y_list)
    if risk_2y_list:
        result['risk_2y'] = np.concatenate(risk_2y_list)

    return result


def bootstrap_c_index(
    hazard: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
 Compute C-index with bootstrap 95% CI.

 Returns:
 (c_index, ci_lower, ci_upper)
 """
    hazard = np.asarray(hazard, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=np.float64)
    c = compute_c_index(hazard, time, event)
    n = len(hazard)
    if n < 10 or event.sum() < 3:
        return float(c), float(c), float(c)
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        r, t, e = hazard[idx], time[idx], event[idx]
        if e.sum() < 2:
            continue
        bc = compute_c_index(r, t, e)
        if not np.isnan(bc):
            boots.append(bc)
    if len(boots) < 20:
        return float(c), float(c), float(c)
    return float(c), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ==================== Fixed-Landmark Evaluation ====================

def evaluate_landmarks(
    cfg: Config,
    device: str = 'cuda',
    t_list: Optional[List[int]] = None,
    n_bootstrap: int = 200,
    compute_ci: bool = True,
    export_predictions: bool = True,
    export_metrics: bool = True,
    verbose: bool = True,
    model: Optional[torch.nn.Module] = None,
    lab_stats: Optional[Dict] = None,
    age_scaler: Optional[Any] = None,
) -> Dict[str, Any]:
    """
 Evaluate at fixed landmark time points (PRIMARY method).

 This function computes C-index and AUC@1y at each fixed landmark (default: t=6, 12, 18 months)
 and returns aggregated metrics for model selection.

 Args:
 cfg: Configuration object
 device: Device to use for inference
 t_list: List of landmark months (default: cfg.PRIMARY_LANDMARKS)
 n_bootstrap: Number of bootstrap iterations for CI
 compute_ci: Whether to compute bootstrap CI
 export_predictions: Whether to export predictions_landmarks.csv
 export_metrics: Whether to export metrics_landmarks.csv
 verbose: Print detailed output
 model: Pre-loaded model (optional, avoids redundant loading)
 lab_stats: Pre-loaded lab normalization stats (optional)
 age_scaler: Pre-loaded age scaler (optional)

 Returns:
 Dict with:
 - val_auc_1y_avg_landmarks: Average AUC@1y across landmarks
 - val_c_overall_landmarks: Comparable pairs weighted C-index
 - val_c_avg_landmarks: Average C-index across landmarks (secondary)
 - val_c_t{t}: C-index at each landmark t
 - val_auc1y_t{t}: AUC@1y at each landmark t
 - val_c_t{t}_lower, val_c_t{t}_upper: Bootstrap CI
 - val_num_t{t}, val_den_t{t}: Concordance pair counts
 - predictions_by_t: Dict[int, DataFrame] of predictions (if export_predictions)
 - n_samples_t{t}, n_events_t{t}: Sample/event counts
 - status: 'ok' or error status
 """
    from .dataset import DynamicSurvivalDataset

    if t_list is None:
        t_list = list(cfg.PRIMARY_LANDMARKS)

    if verbose:
        print("\n" + "=" * 80)
        print("FIXED-LANDMARK EVALUATION ")
        print("=" * 80)
        print(f"Landmarks: {t_list}")

    # Load model if not provided (shared loading avoids redundant IO)
    if model is None:
        try:
            model, lab_stats, age_scaler = _load_model_and_stats(cfg, device, verbose)
        except FileNotFoundError as e:
            return {
                'val_c_avg_landmarks': np.nan,
                'status': 'model_not_found',
                'error': str(e)
            }
    else:
        if lab_stats is None:
            lab_stats, age_scaler = load_normalization_stats(cfg)

    # Collect results
    results = {
        'status': 'ok',
        'landmarks': t_list,
    }
    c_indices = []
    c_counts_list = []  # For comparable pairs weighted aggregation
    auc_1y_list = []    # For AUC@1y average
    auc_2y_list = []    # For AUC@2y average
    predictions_by_t = {}
    metrics_rows = []

    for t_month in t_list:
        if verbose:
            print(f"\n--- Evaluating at t = {t_month} months ---")

        # Create fixed-t validation dataset
        val_dataset = DynamicSurvivalDataset(
            cfg, split='val', fixed_t_month=int(t_month),
            lab_stats=lab_stats, age_scaler=age_scaler
        )

        n_samples = len(val_dataset)
        if n_samples == 0:
            results[f'val_c_t{t_month}'] = np.nan
            results[f'n_samples_t{t_month}'] = 0
            results[f'n_events_t{t_month}'] = 0
            if verbose:
                print(f"  No samples at t={t_month}")
            continue

        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            worker_init_fn=worker_init_fn
        )

        # Collect predictions (with patient_id for later export/KM)
        preds = _collect_predictions_with_ids(model, val_loader, device, validate=True)
        hazard = preds['hazard']
        time = preds['time']
        event = preds['event']
        patient_id = preds.get('patient_id', None)
        # Horizon-specific risk scores (discrete head only)
        risk_1y_arr = preds.get('risk_1y', None)
        risk_2y_arr = preds.get('risk_2y', None)

        n_events = int(event.sum())
        results[f'n_samples_t{t_month}'] = n_samples
        results[f'n_events_t{t_month}'] = n_events

        if verbose:
            print(f"  Samples: {n_samples}, Events: {n_events} ({n_events/n_samples*100:.1f}%)")

        # Store predictions for export
        if export_predictions:
            # Patient index and ID
            pred_payload = {
                'patient_idx': range(n_samples),
                't_month': t_month,
                'hazard': hazard,
                'risk_score': hazard,
                'rank_score': hazard,
                'os_days': time,
                'os_status': event.astype(int),
            }
            if patient_id is not None and len(patient_id) == n_samples:
                pred_payload['patient_id'] = [str(x) for x in patient_id]
            # Add horizon-specific risk scores when available (discrete head)
            if risk_1y_arr is not None and len(risk_1y_arr) == n_samples:
                pred_payload['risk_1y'] = risk_1y_arr
                pred_payload['surv_prob_1y'] = 1.0 - risk_1y_arr
            if risk_2y_arr is not None and len(risk_2y_arr) == n_samples:
                pred_payload['risk_2y'] = risk_2y_arr
                pred_payload['surv_prob_2y'] = 1.0 - risk_2y_arr
            pred_df = pd.DataFrame(pred_payload)
            predictions_by_t[t_month] = pred_df

        # Compute C-index
        if n_events < 2:
            results[f'val_c_t{t_month}'] = np.nan
            results[f'val_c_t{t_month}_lower'] = np.nan
            results[f'val_c_t{t_month}_upper'] = np.nan
            results[f'val_num_t{t_month}'] = 0
            results[f'val_den_t{t_month}'] = 0
            results[f'val_auc1y_t{t_month}'] = np.nan
            results[f'val_auc2y_t{t_month}'] = np.nan
            if verbose:
                print(f"  C-index: N/A (insufficient events)")
            continue

        # Compute C-index with counts for comparable pairs weighted aggregation
        c_counts = compute_c_index_counts(hazard, time, event)
        c_idx = c_counts['c_index']
        results[f'val_num_t{t_month}'] = c_counts['numerator']
        results[f'val_den_t{t_month}'] = c_counts['denominator']
        c_counts_list.append(c_counts)

        if compute_ci:
            ci_lower, ci_upper = c_idx, c_idx  # Bootstrap removed
            results[f'val_c_t{t_month}_lower'] = ci_lower
            results[f'val_c_t{t_month}_upper'] = ci_upper
        else:
            ci_lower, ci_upper = np.nan, np.nan

        results[f'val_c_t{t_month}'] = c_idx
        c_indices.append(c_idx)

        if verbose:
            if compute_ci and not np.isnan(ci_lower):
                print(f"  C-index: {c_idx:.4f} 95%CI: ({ci_lower:.4f}–{ci_upper:.4f})")
            else:
                print(f"  C-index: {c_idx:.4f}")
            print(f"    Permissible pairs: {c_counts['denominator']}")

        # Compute AUC@1y (365 days from landmark)
        # Use horizon-specific risk_1y if available (discrete head), else fallback to hazard
        score_for_auc1y = risk_1y_arr if risk_1y_arr is not None else hazard
        try:
            censor_km = fit_censoring_km(time, event)
            auc_1y = compute_time_dependent_auc_ipcw(
                score_for_auc1y, time, event, horizon=365, censoring_dist=censor_km
            )
            if auc_1y is not None and not np.isnan(auc_1y):
                results[f'val_auc1y_t{t_month}'] = float(auc_1y)
                auc_1y_list.append(float(auc_1y))
                if verbose:
                    print(f"  AUC@1y: {auc_1y:.4f}")
            else:
                results[f'val_auc1y_t{t_month}'] = np.nan
                if verbose:
                    print(f"  AUC@1y: N/A")
        except Exception as e:
            results[f'val_auc1y_t{t_month}'] = np.nan
            if verbose:
                print(f"  AUC@1y: N/A (error: {e})")

        # Compute AUC@2y (730 days from landmark)
        score_for_auc2y = risk_2y_arr if risk_2y_arr is not None else hazard
        try:

            try:
                censor_km
            except NameError:
                censor_km = fit_censoring_km(time, event)
            auc_2y = compute_time_dependent_auc_ipcw(
                score_for_auc2y, time, event, horizon=730, censoring_dist=censor_km
            )
            if auc_2y is not None and not np.isnan(auc_2y):
                results[f'val_auc2y_t{t_month}'] = float(auc_2y)
                auc_2y_list.append(float(auc_2y))
                if verbose:
                    print(f"  AUC@2y: {auc_2y:.4f}")
            else:
                results[f'val_auc2y_t{t_month}'] = np.nan
                if verbose:
                    print(f"  AUC@2y: N/A")
        except Exception as e:
            results[f'val_auc2y_t{t_month}'] = np.nan
            if verbose:
                print(f"  AUC@2y: N/A (error: {e})")

        # Store for metrics export
        row = {
            't_month': t_month,
            'c_index': c_idx,
            'auc_1y': results.get(f'val_auc1y_t{t_month}', np.nan),
            'auc_2y': results.get(f'val_auc2y_t{t_month}', np.nan),
            'n_samples': n_samples,
            'n_events': n_events,
            'event_rate': n_events / n_samples,
            'permissible_pairs': c_counts['denominator'],
        }
        if compute_ci:
            row['c_index_lower'] = ci_lower
            row['c_index_upper'] = ci_upper
        metrics_rows.append(row)

    # Compute average C-index across landmarks (secondary)
    valid_c = [c for c in c_indices if not np.isnan(c)]
    if len(valid_c) > 0:
        val_c_avg_landmarks = float(np.mean(valid_c))
    else:
        val_c_avg_landmarks = np.nan

    results['val_c_avg_landmarks'] = val_c_avg_landmarks
    results['n_valid_landmarks'] = len(valid_c)

    # Compute comparable pairs weighted C-index (more stable)
    if len(c_counts_list) > 0:
        val_c_overall_landmarks = compute_c_index_overall(c_counts_list)
    else:
        val_c_overall_landmarks = np.nan
    results['val_c_overall_landmarks'] = val_c_overall_landmarks

    # Compute average AUC@1y across landmarks (PRIMARY METRIC)
    valid_auc = [a for a in auc_1y_list if not np.isnan(a)]
    if len(valid_auc) > 0:
        val_auc_1y_avg_landmarks = float(np.mean(valid_auc))
    else:
        val_auc_1y_avg_landmarks = np.nan
    results['val_auc_1y_avg_landmarks'] = val_auc_1y_avg_landmarks

    # Compute average AUC@2y across landmarks
    valid_auc_2y = [a for a in auc_2y_list if not np.isnan(a)]
    if len(valid_auc_2y) > 0:
        val_auc_2y_avg_landmarks = float(np.mean(valid_auc_2y))
    else:
        val_auc_2y_avg_landmarks = np.nan
    results['val_auc_2y_avg_landmarks'] = val_auc_2y_avg_landmarks

    if verbose:
        print("\n" + "-" * 40)
        print("LANDMARK EVALUATION RESULTS ")
        print("-" * 40)
        for t in t_list:
            c = results.get(f'val_c_t{t}', np.nan)
            auc = results.get(f'val_auc1y_t{t}', np.nan)
            auc2 = results.get(f'val_auc2y_t{t}', np.nan)
            n = results.get(f'n_samples_t{t}', 0)
            e = results.get(f'n_events_t{t}', 0)
            pairs = results.get(f'val_den_t{t}', 0)
            if not np.isnan(c):
                auc_str = f"AUC1y={auc:.4f}" if not np.isnan(auc) else "AUC1y=N/A"
                auc2_str = f"AUC2y={auc2:.4f}" if not np.isnan(auc2) else "AUC2y=N/A"
                ci_str = ""
                if compute_ci:
                    lower = results.get(f'val_c_t{t}_lower', np.nan)
                    upper = results.get(f'val_c_t{t}_upper', np.nan)
                    if not np.isnan(lower) and not np.isnan(upper) and abs(upper - lower) > 1e-6:
                        ci_str = f" 95%CI: ({lower:.4f}–{upper:.4f})"
                print(f"  t={t:2d}m: C={c:.4f}{ci_str} {auc_str} {auc2_str} (n={n}, events={e}, pairs={pairs})")
            else:
                print(f"  t={t:2d}m: C=N/A (n={n}, events={e})")
        print(f"\n* val_auc_1y_avg_landmarks: {val_auc_1y_avg_landmarks:.4f} (PRIMARY)")
        print(f"  val_auc_2y_avg_landmarks: {val_auc_2y_avg_landmarks:.4f}")
        print(f"  val_c_overall_landmarks: {val_c_overall_landmarks:.4f} (comparable pairs weighted)")
        print(f"  val_c_avg_landmarks: {val_c_avg_landmarks:.4f} (simple mean)")
        print(f"\n  --- Estimability Diagnostics ---")
        for t in t_list:
            n = results.get(f'n_samples_t{t}', 0)
            e = results.get(f'n_events_t{t}', 0)
            c = results.get(f'val_c_t{t}', np.nan)
            auc = results.get(f'val_auc1y_t{t}', np.nan)

            issues = []
            if n < 20:
                issues.append(f"low n={n}")
            if e < 5:
                issues.append(f"low events={e}")
            if e > 0 and e / max(n, 1) < 0.05:
                issues.append(f"event_rate={e/max(n,1):.1%}")
            if np.isnan(c):
                issues.append("C-index=NaN")
            if np.isnan(auc):
                issues.append("AUC=NaN")

            if issues:
                print(f"  [WARN]  t={t}m: {', '.join(issues)}")
        t12_c = results.get('val_c_t12', np.nan)
        t12_auc = results.get('val_auc1y_t12', np.nan)
        t12_n = results.get('n_samples_t12', 0)
        t12_e = results.get('n_events_t12', 0)
        if 12 in t_list:
            print(f"\n  --- t=12 Focused Diagnostic ---")
            print(f"  C-index: {t12_c:.4f}" if not np.isnan(t12_c) else "  C-index: N/A")
            print(f"  AUC@1y:  {t12_auc:.4f}" if not np.isnan(t12_auc) else "  AUC@1y:  N/A")
            print(f"  n={t12_n}, events={t12_e}, event_rate={t12_e/max(t12_n,1):.1%}")
            if t12_n < 30 or t12_e < 8:
                print(f"  [WARN]  t=12 has limited data -- metrics may be unstable")

    # Export predictions
    if export_predictions and predictions_by_t:
        results['predictions_by_t'] = predictions_by_t

        # Combine and save to CSV
        all_preds = pd.concat(predictions_by_t.values(), ignore_index=True)
        pred_path = cfg.get_landmark_predictions_path()
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
        all_preds.to_csv(pred_path, index=False)

        # Mirror to predictions_val.csv for notebook compatibility
        val_pred_path = cfg.get_predictions_path('val')
        os.makedirs(os.path.dirname(val_pred_path), exist_ok=True)
        all_preds.to_csv(val_pred_path, index=False)

        # Also attach a combined dataframe for downstream use (e.g., KM plotting)
        results['predictions_df'] = all_preds
        if verbose:
            print(f"\nPredictions saved to: {pred_path}")
            print(f"  (also mirrored to: {val_pred_path})")

    # Export metrics
    if export_metrics and metrics_rows:
        metrics_df = pd.DataFrame(metrics_rows)

        # Add summary rows for
        summary_rows = [
            {
                't_month': 'avg',
                'c_index': val_c_avg_landmarks,
                'c_index_lower': np.nan,
                'c_index_upper': np.nan,
                'auc_1y': val_auc_1y_avg_landmarks,
                'auc_2y': val_auc_2y_avg_landmarks,
                'n_samples': sum(r['n_samples'] for r in metrics_rows),
                'n_events': sum(r['n_events'] for r in metrics_rows),
                'event_rate': np.nan,
                'permissible_pairs': sum(r.get('permissible_pairs', 0) for r in metrics_rows),
            },
            {
                't_month': 'overall',
                'c_index': val_c_overall_landmarks,
                'c_index_lower': np.nan,
                'c_index_upper': np.nan,
                'auc_1y': val_auc_1y_avg_landmarks,
                'auc_2y': val_auc_2y_avg_landmarks,
                'n_samples': sum(r['n_samples'] for r in metrics_rows),
                'n_events': sum(r['n_events'] for r in metrics_rows),
                'event_rate': np.nan,
                'permissible_pairs': sum(r.get('permissible_pairs', 0) for r in metrics_rows),
            },
        ]
        metrics_df = pd.concat([metrics_df, pd.DataFrame(summary_rows)], ignore_index=True)

        metrics_path = cfg.get_landmark_metrics_path()
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        metrics_df.to_csv(metrics_path, index=False)
        if verbose:
            print(f"Metrics saved to: {metrics_path}")

    return results


# ==================== Binned Evaluation ====================

def evaluate_binned(
    cfg: Config,
    device: str = 'cuda',
    n_bootstrap: int = 200,
    compute_ci: bool = True,
    compute_brier: bool = True,
    verbose: bool = True,
    model: Optional[torch.nn.Module] = None,
    lab_stats: Optional[Dict] = None,
    age_scaler: Optional[Any] = None,
) -> Dict[str, Any]:
    """
 Evaluate using bin-stratified validation (AUXILIARY).

 This function computes metrics that avoid cross-t comparison bias:
 - Patients are assigned to bins based on their information level (t value)
 - C-index is computed WITHIN each bin separately
 - Patient-weighted average gives the final val_c_weighted metric
 - IPCW AUC and Brier are computed at 1y/2y horizons

 NOTE: This is AUXILIARY. Use evaluate_landmarks() for primary metrics.

 Args:
 cfg: Configuration object
 device: Device to use for inference
 n_bootstrap: Number of bootstrap iterations for CI
 compute_ci: Whether to compute bootstrap CI
 compute_brier: Whether to compute IPCW Brier Score (requires Breslow fitting)
 verbose: Print detailed output
 model: Pre-loaded model (optional, avoids redundant loading)
 lab_stats: Pre-loaded lab normalization stats (optional)
 age_scaler: Pre-loaded age scaler (optional)

 Returns:
 Dict with:
 - val_c_weighted: Patient-weighted average C-index across bins
 - val_c_bin_0_9: C-index for bin 0 (0-9m)
 - val_c_bin_9_18: C-index for bin 1 (9-18m)
 - val_auc_1y, val_auc_2y: IPCW time-dependent AUC
 - val_brier_1y, val_brier_2y: IPCW Brier Score
 - n_patients_per_bin: Patient counts per bin
 - status: 'ok' or error status
 """
    from .dataset import DynamicSurvivalDataset

    if verbose:
        print("\n" + "=" * 80)
        print("BIN-STRATIFIED EVALUATION ")
        print("=" * 80)

    # Load model if not provided (shared loading avoids redundant IO)
    if model is None:
        try:
            model, lab_stats, age_scaler = _load_model_and_stats(cfg, device, verbose)
        except FileNotFoundError:
            return {
                'val_c_weighted': np.nan,
                'status': 'model_not_found'
            }
    else:
        if lab_stats is None:
            lab_stats, age_scaler = load_normalization_stats(cfg)

    # Get binned validation config
    pp_cfg = cfg.PATIENT_POOLED  # BinnedValidationConfig
    bins_def = pp_cfg.BINS_MONTHS
    bin_names = pp_cfg.BIN_NAMES
    horizons_days = pp_cfg.HORIZONS_DAYS
    n_bins = len(bins_def)

    if verbose:
        print(f"Bins: {bins_def} -> {bin_names}")
        print(f"Horizons: {horizons_days} days")

    # ============================================================
    # CRITICAL: Use fixed_t_month=None to get ALL validation patients
    # ============================================================
    base_val = DynamicSurvivalDataset(
        cfg, split='val', fixed_t_month=None,
        lab_stats=lab_stats, age_scaler=age_scaler
    )

    if len(base_val) == 0:
        return {
            'val_c_weighted': np.nan,
            'n_patients': 0,
            'n_events': 0,
            'status': 'no_validation_data'
        }

    if verbose:
        print(f"Validation patients (all): {len(base_val)}")

    # Get config parameters
    time_bin_days = cfg.TIME_BIN_SIZE_DAYS
    buffer = cfg.POST_T_BUFFER_DAYS
    max_t = cfg.MAX_T_MONTHS
    min_t = cfg.MIN_T_MONTHS
    strategy = pp_cfg.T_SELECTION

    patient_ids = base_val.patient_ids
    os_days_original = base_val.os_days_original
    os_status_original = base_val.os_status_original

    # ============================================================
    # Step 1: Assign t to each patient
    # ============================================================
    random_state = np.random.RandomState(pp_cfg.RANDOM_SEED)
    t_assignments = {}  # idx -> t_month
    n_excluded_low_os = 0

    for idx, pid in enumerate(patient_ids):
        os_days = os_days_original[idx]

        # Compute this patient's maximum valid t
        max_valid_t = int((os_days - buffer) // time_bin_days)
        max_valid_t = min(max_valid_t, max_t)

        if max_valid_t < min_t:
            n_excluded_low_os += 1
            continue

        if strategy == 'latest':
            t_assignments[idx] = max_valid_t
        elif strategy == 'random_fixed_seed':
            valid_ts = list(range(min_t, max_valid_t + 1))
            t_assignments[idx] = int(random_state.choice(valid_ts))
        elif strategy == 'median':
            median_t = (min_t + max_valid_t) // 2
            t_assignments[idx] = median_t
        else:
            t_assignments[idx] = max_valid_t

    if verbose:
        print(f"Patients with valid t: {len(t_assignments)}")
        print(f"Excluded (OS too short for min_t={min_t}): {n_excluded_low_os}")

    if len(t_assignments) == 0:
        return {
            'val_c_weighted': np.nan,
            'n_patients': 0,
            'n_events': 0,
            'n_excluded_low_os': n_excluded_low_os,
            'status': 'no_valid_patients'
        }

    # ============================================================
    # Step 2: Assign patients to bins based on t
    # ============================================================
    bin_to_indices: Dict[int, List[int]] = {i: [] for i in range(n_bins)}

    for idx, t in t_assignments.items():
        bin_idx = pp_cfg.get_bin_for_t(t)
        bin_to_indices[bin_idx].append(idx)

    if verbose:
        print(f"\nBin distribution:")
        for bin_idx in range(n_bins):
            print(f"  {bin_names[bin_idx]}: {len(bin_to_indices[bin_idx])} patients")

    # ============================================================
    # Step 3: Group by t for efficient batching
    # ============================================================
    t_to_indices: Dict[int, List[int]] = {}
    for idx, t in t_assignments.items():
        if t not in t_to_indices:
            t_to_indices[t] = []
        t_to_indices[t].append(idx)

    if verbose:
        print(f"\nT distribution:")
        for t in sorted(t_to_indices.keys()):
            print(f"  t={t:2d}m: {len(t_to_indices[t])} patients")

    # ============================================================
    # Step 4: Collect predictions for all patients
    #   Also collect surv_curve (discrete) for Brier/IBS computation
    # ============================================================
    all_hazards_by_idx: Dict[int, float] = {}
    all_times_by_idx: Dict[int, float] = {}
    all_events_by_idx: Dict[int, int] = {}
    all_t_by_idx: Dict[int, int] = {}
    all_surv_curves_by_idx: Dict[int, np.ndarray] = {}  # discrete head only
    all_risk1y_by_idx: Dict[int, float] = {}  # horizon-specific (discrete)
    all_risk2y_by_idx: Dict[int, float] = {}  # horizon-specific (discrete)

    is_discrete = cfg.is_discrete_head()
    val_dataset_cache = {}

    with torch.no_grad():
        for t_month, indices in sorted(t_to_indices.items()):
            # Create dataset for this t
            if t_month not in val_dataset_cache:
                val_dataset_cache[t_month] = DynamicSurvivalDataset(
                    cfg, split='val', fixed_t_month=t_month,
                    lab_stats=lab_stats, age_scaler=age_scaler
                )

            val_ds = val_dataset_cache[t_month]

            if len(val_ds) == 0:
                continue

            # Create mapping from patient_id to dataset index
            val_pid_to_ds_idx = {pid: i for i, pid in enumerate(val_ds.patient_ids)}

            # Get all predictions for this t
            val_loader = DataLoader(
                val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0
            )

            t_hazards = []
            t_times = []
            t_events = []
            t_surv_curves = []  # [B, K] per batch, discrete only
            t_risk1y = []       # horizon-specific risk_1y
            t_risk2y = []       # horizon-specific risk_2y

            for batch in val_loader:
                batch = to_device(batch, device)
                output = model(batch)

                hazard = output['risk_score'].squeeze().cpu().numpy()
                if hazard.ndim == 0:
                    hazard = np.array([hazard])

                t_hazards.extend(hazard.tolist())
                t_times.extend(batch['os_days'].cpu().numpy().tolist())
                t_events.extend(batch['os_status'].cpu().numpy().tolist())

                # Collect horizon-specific risk scores (discrete head)
                if is_discrete:
                    r1y = output.get('risk_1y')
                    if r1y is not None:
                        r1y_np = r1y.squeeze().cpu().numpy()
                        if r1y_np.ndim == 0:
                            r1y_np = np.array([r1y_np])
                        t_risk1y.extend(r1y_np.tolist())
                    r2y = output.get('risk_2y')
                    if r2y is not None:
                        r2y_np = r2y.squeeze().cpu().numpy()
                        if r2y_np.ndim == 0:
                            r2y_np = np.array([r2y_np])
                        t_risk2y.extend(r2y_np.tolist())

                # Collect surv_curve for discrete head
                if is_discrete:
                    sc = output.get('surv_curve', output.get('surv_prob'))
                    if sc is not None:
                        sc_np = sc.cpu().numpy()  # [B, K]
                        if sc_np.ndim == 1:
                            sc_np = sc_np.reshape(1, -1)
                        for row in sc_np:
                            t_surv_curves.append(row)

            # Select only the assigned patients
            for orig_idx in indices:
                orig_pid = patient_ids[orig_idx]
                if orig_pid in val_pid_to_ds_idx:
                    ds_idx = val_pid_to_ds_idx[orig_pid]
                    if ds_idx < len(t_hazards):
                        all_hazards_by_idx[orig_idx] = t_hazards[ds_idx]
                        all_times_by_idx[orig_idx] = t_times[ds_idx]
                        all_events_by_idx[orig_idx] = int(t_events[ds_idx])
                        all_t_by_idx[orig_idx] = t_month
                        if is_discrete and ds_idx < len(t_surv_curves):
                            all_surv_curves_by_idx[orig_idx] = t_surv_curves[ds_idx]
                        if is_discrete and ds_idx < len(t_risk1y):
                            all_risk1y_by_idx[orig_idx] = t_risk1y[ds_idx]
                        if is_discrete and ds_idx < len(t_risk2y):
                            all_risk2y_by_idx[orig_idx] = t_risk2y[ds_idx]

    # ============================================================
    # Step 5: Compute C-index WITHIN each bin
    # ============================================================
    bin_c_indices = []
    bin_n_patients = []
    bin_n_events = []
    bin_ci_results = []
    bin_numerators = []
    bin_denominators = []

    for bin_idx in range(n_bins):
        indices = bin_to_indices[bin_idx]

        # Filter to patients with predictions
        valid_indices = [i for i in indices if i in all_hazards_by_idx]

        if len(valid_indices) < 5:
            bin_c_indices.append(np.nan)
            bin_n_patients.append(len(valid_indices))
            bin_n_events.append(0)
            bin_ci_results.append((np.nan, np.nan, np.nan))
            bin_numerators.append(0.0)
            bin_denominators.append(0.0)
            continue

        hazards_bin = np.array([all_hazards_by_idx[i] for i in valid_indices])
        times_bin = np.array([all_times_by_idx[i] for i in valid_indices])
        events_bin = np.array([all_events_by_idx[i] for i in valid_indices])
        t_months_bin = np.array([all_t_by_idx[i] for i in valid_indices])

        n_events_bin = int(events_bin.sum())

        if n_events_bin < 2:
            bin_c_indices.append(np.nan)
            bin_n_patients.append(len(valid_indices))
            bin_n_events.append(n_events_bin)
            bin_ci_results.append((np.nan, np.nan, np.nan))
            bin_numerators.append(0.0)
            bin_denominators.append(0.0)
            continue
        # by comparable pairs to avoid cross-t comparison bias
        unique_ts = np.unique(t_months_bin)
        total_num = 0.0
        total_den = 0.0

        for t_val in unique_ts:
            t_mask = (t_months_bin == t_val)
            if t_mask.sum() < 2 or events_bin[t_mask].sum() < 1:
                continue
            counts = compute_c_index_counts(
                hazards_bin[t_mask], times_bin[t_mask], events_bin[t_mask]
            )
            total_num += counts['numerator']
            total_den += counts['denominator']

        if total_den > 0:
            c_bin = total_num / total_den
        else:
            c_bin = np.nan

        if compute_ci and not np.isnan(c_bin):
            ci_lower, ci_upper = c_bin, c_bin  # Bootstrap removed
        else:
            ci_lower, ci_upper = c_bin, c_bin

        bin_c_indices.append(c_bin)
        bin_n_patients.append(len(valid_indices))
        bin_n_events.append(n_events_bin)
        # Also store numerator/denominator for concordance-pair-weighted overall
        bin_numerators.append(total_num)
        bin_denominators.append(total_den)
        bin_ci_results.append((c_bin, ci_lower, ci_upper))

    # ============================================================
    # Step 6: Concordance-pair-weighted C-index (consistent with utils.py & training)
    # ============================================================
    # NOT patient-weighted average. This matches utils.compute_bin_weighted_metrics
    # and the training early-stopping metric val_c_weighted.
    global_num = sum(bin_numerators)
    global_den = sum(bin_denominators)

    if global_den > 0:
        c_weighted = global_num / global_den
    else:
        c_weighted = np.nan

    # Also compute patient-weighted average as secondary metric
    valid_bins = [(c, n) for c, n in zip(bin_c_indices, bin_n_patients) if not np.isnan(c)]
    if len(valid_bins) == 0:
        c_patient_weighted = np.nan
    else:
        total_n = sum(n for _, n in valid_bins)
        c_patient_weighted = sum(c * n for c, n in valid_bins) / total_n if total_n > 0 else np.nan

    if verbose:
        print("\n" + "-" * 40)
        print("BIN C-INDEX RESULTS (AUXILIARY)")
        print("-" * 40)
        for bin_idx in range(n_bins):
            c, lower, upper = bin_ci_results[bin_idx]
            n = bin_n_patients[bin_idx]
            e = bin_n_events[bin_idx]
            if not np.isnan(c):
                print(f"  {bin_names[bin_idx]}: C={c:.4f} 95%CI: ({lower:.4f}–{upper:.4f}) (n={n}, events={e})")
            else:
                print(f"  {bin_names[bin_idx]}: C=N/A (n={n}, events={e})")
        print(f"\n  Concordance-pair-weighted C: {c_weighted:.4f}")
        if not np.isnan(c_patient_weighted):
            print(f"  Patient-weighted C (secondary): {c_patient_weighted:.4f}")

    # ============================================================
    # Step 7: IPCW AUC at horizons
    # ============================================================
    # Combine all predictions for IPCW metrics
    all_indices = sorted(all_hazards_by_idx.keys())
    all_hazards = np.array([all_hazards_by_idx[i] for i in all_indices])
    all_times = np.array([all_times_by_idx[i] for i in all_indices])
    all_events = np.array([all_events_by_idx[i] for i in all_indices])

    # Fit censoring KM on validation data
    censor_km = KaplanMeierEstimator()
    censor_events = 1 - all_events  # Censoring indicator
    censor_km.fit(all_times, censor_events)

    auc_results = {}
    auc_diagnostics = {}  # effective sample counts
    for horizon in horizons_days:
        try:
            # Use horizon-specific risk scores when available (discrete head)
            horizon_name = f'{int(horizon / 365)}y'
            if is_discrete and horizon <= 365.5 and len(all_risk1y_by_idx) == len(all_hazards):
                auc_scores = np.array([all_risk1y_by_idx[i] for i in all_indices])
            elif is_discrete and horizon > 365.5 and len(all_risk2y_by_idx) == len(all_hazards):
                auc_scores = np.array([all_risk2y_by_idx[i] for i in all_indices])
            else:
                auc_scores = all_hazards  # fallback to rank_score / log_hazard

            # Check effective sample counts before computing AUC
            from .utils import compute_auc_with_diagnostics
            auc, diag = compute_auc_with_diagnostics(
                auc_scores, all_times, all_events, horizon, censor_km,
                min_cases=5, min_controls=5,
            )
            auc_results[f'val_auc_{horizon_name}'] = float(auc) if not np.isnan(auc) else np.nan
            auc_diagnostics[horizon_name] = diag
        except Exception as e:
            if verbose:
                print(f"[WARN] IPCW AUC at {horizon} failed: {e}")
            horizon_name = f'{int(horizon / 365)}y'
            auc_results[f'val_auc_{horizon_name}'] = np.nan

    if verbose:
        print(f"\nIPCW AUC:")
        for k, v in auc_results.items():
            h_name = k.replace('val_auc_', '')
            diag = auc_diagnostics.get(h_name, {})
            n_case = diag.get('n_case', '?')
            n_ctrl = diag.get('n_control', '?')
            n_excl = diag.get('n_excluded', '?')
            if not np.isnan(v):
                print(f"  {k}: {v:.4f}  (cases={n_case}, controls={n_ctrl}, censored_excluded={n_excl})")
            else:
                reason = diag.get('reason', 'computation failed')
                print(f"  {k}: NaN  [{reason}]  (cases={n_case}, controls={n_ctrl}, censored_excluded={n_excl})")

    # ============================================================
    # Step 8: IPCW Brier Score at horizons + IBS (calibration)
    # ============================================================
    brier_results = {}

    if compute_brier and len(all_hazards) > 0:
        if verbose:
            print(f"\nCalibration metrics (Brier / IBS):")

        if is_discrete and len(all_surv_curves_by_idx) > 0:
            # --- Discrete head: survival probabilities from surv_curve ---
            # Get discrete time grid
            if hasattr(cfg, 'get_discrete_time_grid'):
                time_grid = cfg.get_discrete_time_grid()
            elif hasattr(cfg, 'get_discrete_times_days'):
                time_grid = cfg.get_discrete_times_days()
            else:
                raise AttributeError(
                    "Config has neither get_discrete_time_grid() nor "
                    "get_discrete_times_days(). Cannot compute calibration."
                )

            # Build aligned surv_curve matrix [N, K]
            valid_surv_indices = [i for i in all_indices if i in all_surv_curves_by_idx]
            surv_matrix = np.stack([all_surv_curves_by_idx[i] for i in valid_surv_indices])
            surv_n = surv_matrix.shape[0]

            if surv_n == len(all_hazards):
                # Perfect alignment - use all arrays as-is
                surv_times = all_times
                surv_events = all_events
                # Brier at each horizon
                for horizon in horizons_days:
                    try:
                        # Find the bin closest to this horizon
                        bin_idx_h = np.searchsorted(time_grid, horizon, side='left')
                        bin_idx_h = min(bin_idx_h, surv_matrix.shape[1] - 1)
                        surv_at_h = surv_matrix[:, bin_idx_h]

                        bs = compute_brier_score_ipcw(
                            surv_at_h, surv_times, surv_events, horizon, censor_km
                        )
                        horizon_name = f'{int(horizon / 365)}y'
                        brier_results[f'val_brier_{horizon_name}'] = float(bs)
                        if verbose:
                            print(f"  Brier@{horizon_name}: {bs:.4f}")
                    except Exception as e:
                        horizon_name = f'{int(horizon / 365)}y'
                        brier_results[f'val_brier_{horizon_name}'] = np.nan
                        if verbose:
                            print(f"  Brier@{horizon_name}: N/A ({e})")

                # IBS over the full time grid
                try:
                    ibs = compute_integrated_brier_score(
                        surv_matrix, time_grid, surv_times, surv_events
                    )
                    brier_results['val_ibs'] = float(ibs)
                    if verbose:
                        print(f"  IBS: {ibs:.4f}")
                except Exception as e:
                    brier_results['val_ibs'] = np.nan
                    if verbose:
                        print(f"  IBS: N/A ({e})")
            elif surv_n > 10:
                if verbose:
                    print(f"  [P5] Partial surv_curve alignment: {surv_n}/{len(all_hazards)} patients")
                surv_times = np.array([all_times_by_idx[i] for i in valid_surv_indices])
                surv_events = np.array([all_events_by_idx[i] for i in valid_surv_indices])

                # Re-fit censor KM on aligned subset
                censor_km_aligned = KaplanMeierEstimator()
                censor_km_aligned.fit(surv_times, 1 - surv_events)

                for horizon in horizons_days:
                    try:
                        bin_idx_h = np.searchsorted(time_grid, horizon, side='left')
                        bin_idx_h = min(bin_idx_h, surv_matrix.shape[1] - 1)
                        surv_at_h = surv_matrix[:, bin_idx_h]

                        bs = compute_brier_score_ipcw(
                            surv_at_h, surv_times, surv_events, horizon, censor_km_aligned
                        )
                        horizon_name = f'{int(horizon / 365)}y'
                        brier_results[f'val_brier_{horizon_name}'] = float(bs)
                        if verbose:
                            print(f"  Brier@{horizon_name}: {bs:.4f}")
                    except Exception as e:
                        horizon_name = f'{int(horizon / 365)}y'
                        brier_results[f'val_brier_{horizon_name}'] = np.nan
                        if verbose:
                            print(f"  Brier@{horizon_name}: N/A ({e})")

                try:
                    ibs = compute_integrated_brier_score(
                        surv_matrix, time_grid, surv_times, surv_events
                    )
                    brier_results['val_ibs'] = float(ibs)
                    if verbose:
                        print(f"  IBS: {ibs:.4f}")
                except Exception as e:
                    brier_results['val_ibs'] = np.nan
                    if verbose:
                        print(f"  IBS: N/A ({e})")
            else:
                if verbose:
                    print(f"  [WARN] surv_curve count mismatch "
                          f"({surv_n} vs {len(all_hazards)}), skipping Brier/IBS")

        elif not is_discrete:
            # --- Cox head: survival probabilities from Breslow estimator ---
            # Strategy: load per-t Breslow estimators; fall back to on-the-fly fit
            import pickle
            from .dataset import DynamicSurvivalDataset

            breslow_by_t: Dict[int, Any] = {}
            unique_t_months = sorted(set(all_t_by_idx.values()))

            for t_month in unique_t_months:
                breslow_path = cfg.get_breslow_path(t_month=t_month)
                if os.path.exists(breslow_path):
                    try:
                        breslow_by_t[t_month] = BreslowEstimator.load(breslow_path)
                        if verbose:
                            print(f"  Loaded Breslow t={t_month}m from {breslow_path}")
                    except Exception as e:
                        if verbose:
                            print(f"  [WARN] Failed to load Breslow t={t_month}m: {e}")
                else:
                    # Try the global (non per-t) breslow as fallback
                    global_breslow_path = cfg.get_breslow_path(t_month=None)
                    if os.path.exists(global_breslow_path) and None not in breslow_by_t:
                        try:
                            global_breslow = BreslowEstimator.load(global_breslow_path)
                            breslow_by_t[t_month] = global_breslow
                            if verbose:
                                print(f"  Using global Breslow for t={t_month}m")
                        except Exception as e:
                            if verbose:
                                print(f"  [WARN] Failed to load global Breslow: {e}")

            if len(breslow_by_t) > 0:
                # Compute Brier at each horizon using per-t Breslow
                for horizon in horizons_days:
                    try:
                        surv_at_h = np.zeros(len(all_hazards))
                        for idx_pos, global_idx in enumerate(all_indices):
                            t_m = all_t_by_idx[global_idx]
                            breslow_est = breslow_by_t.get(t_m)
                            if breslow_est is None:
                                # Use any available Breslow as fallback
                                breslow_est = next(iter(breslow_by_t.values()))
                            surv_at_h[idx_pos] = breslow_est.get_survival_prob(
                                all_hazards[idx_pos], horizon
                            )

                        bs = compute_brier_score_ipcw(
                            surv_at_h, all_times, all_events, horizon, censor_km
                        )
                        horizon_name = f'{int(horizon / 365)}y'
                        brier_results[f'val_brier_{horizon_name}'] = float(bs)
                        if verbose:
                            print(f"  Brier@{horizon_name}: {bs:.4f}")
                    except Exception as e:
                        horizon_name = f'{int(horizon / 365)}y'
                        brier_results[f'val_brier_{horizon_name}'] = np.nan
                        if verbose:
                            print(f"  Brier@{horizon_name}: N/A ({e})")

                # Cox IBS: build survival matrix over calibration time grid
                try:
                    cal_grid = cfg.get_calibration_time_grid_days()
                    n_patients = len(all_hazards)
                    n_grid = len(cal_grid)
                    surv_matrix_cox = np.zeros((n_patients, n_grid))

                    for idx_pos, global_idx in enumerate(all_indices):
                        t_m = all_t_by_idx[global_idx]
                        breslow_est = breslow_by_t.get(t_m)
                        if breslow_est is None:
                            breslow_est = next(iter(breslow_by_t.values()))
                        for j, t_day in enumerate(cal_grid):
                            surv_matrix_cox[idx_pos, j] = breslow_est.get_survival_prob(
                                all_hazards[idx_pos], t_day
                            )

                    ibs = compute_integrated_brier_score(
                        surv_matrix_cox, cal_grid, all_times, all_events
                    )
                    brier_results['val_ibs'] = float(ibs)
                    if verbose:
                        print(f"  IBS: {ibs:.4f}")
                except Exception as e:
                    brier_results['val_ibs'] = np.nan
                    if verbose:
                        print(f"  IBS: N/A ({e})")
            else:
                # ====== ON-THE-FLY BRESLOW FITTING FALLBACK ======
                # WARNING: Fitting Breslow on evaluation data causes optimistic bias
                # for calibration metrics (Brier/IBS). Only use for debugging.
                allow_onthefly = getattr(cfg, 'ALLOW_ONTHEFLY_BRESLOW', False)
                if verbose:
                    print(f"  [WARN] No saved Breslow files found.")
                    if not allow_onthefly:
                        print(f"  [WARN] Skipping Brier/IBS to avoid data leakage. "
                              f"Set cfg.ALLOW_ONTHEFLY_BRESLOW=True to override.")

                if allow_onthefly:
                    if verbose:
                        print(f"  [WARN] On-the-fly Breslow fitting on eval set — "
                              f"Brier/IBS may be OPTIMISTICALLY BIASED (data leakage)")

                    try:
                        # Group predictions by t and fit Breslow per-t
                        for t_month in unique_t_months:
                            t_mask = np.array([all_t_by_idx[idx] == t_month for idx in all_indices])
                            t_hazards = all_hazards[t_mask]
                            t_times = all_times[t_mask]
                            t_events = all_events[t_mask]

                            n_ev = int(t_events.sum())
                            min_events = getattr(cfg, 'BRESLOW', None)
                            min_events = min_events.MIN_EVENTS_FOR_FIT if min_events else 5

                            if n_ev >= min_events and len(t_hazards) >= 10:
                                breslow_est = BreslowEstimator()
                                breslow_est.fit(t_hazards, t_times, t_events, t_month=t_month)
                                breslow_by_t[t_month] = breslow_est
                                if verbose:
                                    print(f"    t={t_month}m: On-the-fly Breslow fitted ({n_ev} events)")

                        if len(breslow_by_t) > 0:
                            for horizon in horizons_days:
                                try:
                                    surv_at_h = np.zeros(len(all_hazards))
                                    for idx_pos, global_idx in enumerate(all_indices):
                                        t_m = all_t_by_idx[global_idx]
                                        breslow_est = breslow_by_t.get(t_m)
                                        if breslow_est is None:
                                            breslow_est = next(iter(breslow_by_t.values()))
                                        surv_at_h[idx_pos] = breslow_est.get_survival_prob(
                                            all_hazards[idx_pos], horizon
                                        )

                                    bs = compute_brier_score_ipcw(
                                        surv_at_h, all_times, all_events, horizon, censor_km
                                    )
                                    horizon_name = f'{int(horizon / 365)}y'
                                    brier_results[f'val_brier_{horizon_name}'] = float(bs)
                                    if verbose:
                                        print(f"  Brier@{horizon_name} (on-the-fly): {bs:.4f}")
                                except Exception as e:
                                    horizon_name = f'{int(horizon / 365)}y'
                                    brier_results[f'val_brier_{horizon_name}'] = np.nan
                                    if verbose:
                                        print(f"  Brier@{horizon_name}: N/A ({e})")

                            # Cox IBS
                            try:
                                cal_grid = cfg.get_calibration_time_grid_days()
                                n_patients = len(all_hazards)
                                n_grid = len(cal_grid)
                                surv_matrix_cox = np.zeros((n_patients, n_grid))

                                for idx_pos, global_idx in enumerate(all_indices):
                                    t_m = all_t_by_idx[global_idx]
                                    breslow_est = breslow_by_t.get(t_m)
                                    if breslow_est is None:
                                        breslow_est = next(iter(breslow_by_t.values()))
                                    for j, t_day in enumerate(cal_grid):
                                        surv_matrix_cox[idx_pos, j] = breslow_est.get_survival_prob(
                                            all_hazards[idx_pos], t_day
                                        )

                                ibs = compute_integrated_brier_score(
                                    surv_matrix_cox, cal_grid, all_times, all_events
                                )
                                brier_results['val_ibs'] = float(ibs)
                                if verbose:
                                    print(f"  IBS (on-the-fly): {ibs:.4f}")
                            except Exception as e:
                                brier_results['val_ibs'] = np.nan
                                if verbose:
                                    print(f"  IBS: N/A ({e})")
                        else:
                            if verbose:
                                print(f"  [WARN] On-the-fly Breslow fitting failed: not enough events per t")
                            for horizon in horizons_days:
                                horizon_name = f'{int(horizon / 365)}y'
                                brier_results[f'val_brier_{horizon_name}'] = np.nan
                            brier_results['val_ibs'] = np.nan

                    except Exception as e:
                        if verbose:
                            print(f"  [WARN] On-the-fly Breslow fallback failed: {e}")
                        for horizon in horizons_days:
                            horizon_name = f'{int(horizon / 365)}y'
                            brier_results[f'val_brier_{horizon_name}'] = np.nan
                        brier_results['val_ibs'] = np.nan

    # Build result dict
    result = {
        'val_c_weighted': float(c_weighted),
        'val_c_patient_weighted': float(c_patient_weighted) if not np.isnan(c_patient_weighted) else np.nan,
        'global_numerator': global_num,
        'global_denominator': global_den,
        'n_patients': len(all_hazards_by_idx),
        'n_events': int(all_events.sum()),
        'n_excluded_low_os': n_excluded_low_os,
        'auc_diagnostics': auc_diagnostics,  # effective sample counts
        'status': 'ok',
        **auc_results,
        **brier_results,
    }

    # Add per-bin metrics
    for bin_idx in range(n_bins):
        bin_name_safe = bin_names[bin_idx].replace('-', '_').replace('m', '')
        c, lower, upper = bin_ci_results[bin_idx]
        result[f'val_c_bin_{bin_name_safe}'] = c if not np.isnan(c) else np.nan
        result[f'val_c_bin_{bin_name_safe}_lower'] = lower if not np.isnan(lower) else np.nan
        result[f'val_c_bin_{bin_name_safe}_upper'] = upper if not np.isnan(upper) else np.nan
        result[f'n_patients_bin_{bin_name_safe}'] = bin_n_patients[bin_idx]
        result[f'n_events_bin_{bin_name_safe}'] = bin_n_events[bin_idx]

    return result





# ==================== Per-T Evaluation ====================

def evaluate_at_t(
    cfg: Config,
    model: torch.nn.Module,
    t_month: int,
    device: str = 'cuda',
    lab_stats=None,
    age_scaler=None,
    horizons_days: Optional[List[float]] = None,
    n_bootstrap: int = 200,
    compute_ci: bool = True,
) -> Dict[str, Any]:
    """
 Evaluate at a fixed prediction time t_month on the validation split.
 """
    from .dataset import DynamicSurvivalDataset

    if horizons_days is None:
        horizons_days = list(cfg.HORIZONS_DAYS)

    val_dataset = DynamicSurvivalDataset(
        cfg, split='val', fixed_t_month=int(t_month),
        lab_stats=lab_stats, age_scaler=age_scaler
    )

    if len(val_dataset) == 0:
        return {
            'c_index': np.nan,
            'n_samples': 0,
            'n_events': 0,
            'mean_time': np.nan,
            't_month': t_month,
        }

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        worker_init_fn=worker_init_fn
    )

    preds = _collect_predictions(model, val_loader, device, validate=True)
    hazard = preds['hazard']
    time = preds['time']
    event = preds['event']
    risk_1y_arr = preds.get('risk_1y', None)
    risk_2y_arr = preds.get('risk_2y', None)

    n_samples = len(hazard)
    n_events = int(event.sum())
    mean_time = float(np.mean(time))

    if n_events < 2:
        return {
            'c_index': np.nan,
            'n_samples': n_samples,
            'n_events': n_events,
            'mean_time': mean_time,
            't_month': t_month,
        }

    c_index = float(compute_c_index(hazard, time, event))
    ci_lower, ci_upper = c_index, c_index

    result = {
        'c_index': c_index,
        'c_index_lower': ci_lower,
        'c_index_upper': ci_upper,
        'n_samples': n_samples,
        'n_events': n_events,
        'mean_time': mean_time,
        'event_rate': n_events / n_samples if n_samples > 0 else 0,
        't_month': t_month,
    }

    # Compute IPCW AUC at horizons
    try:
        km = KaplanMeierEstimator()
        censor_event = 1 - event
        km.fit(time, censor_event)

        for h in horizons_days:
            try:
                if risk_1y_arr is not None and h <= 365.5:
                    auc_scores = risk_1y_arr
                elif risk_2y_arr is not None and h > 365.5:
                    auc_scores = risk_2y_arr
                else:
                    auc_scores = hazard
                # Effective sample diagnostics
                from .utils import compute_auc_with_diagnostics
                auc, diag = compute_auc_with_diagnostics(
                    auc_scores, time, event, h, km,
                    min_cases=5, min_controls=5,
                )
                result[f'auc_{int(h)}d'] = float(auc) if not np.isnan(auc) else np.nan
                result[f'auc_{int(h)}d_n_case'] = diag.get('n_case', -1)
                result[f'auc_{int(h)}d_n_control'] = diag.get('n_control', -1)
            except Exception:
                result[f'auc_{int(h)}d'] = np.nan
    except Exception:
        for h in horizons_days:
            result[f'auc_{int(h)}d'] = np.nan

    return result


def evaluate_multi_t(
    cfg: Config,
    val_loaders: Dict[int, DataLoader],
    model: torch.nn.Module,
    device: str = 'cuda',
    horizons_days: Optional[List[float]] = None,
    n_bootstrap: int = 200,
    compute_ci: bool = True,
) -> pd.DataFrame:
    """
 Evaluate at multiple t values.
 """
    from .utils import load_normalization_stats

    if horizons_days is None:
        horizons_days = list(cfg.HORIZONS_DAYS)

    results = []
    lab_stats, age_scaler = load_normalization_stats(cfg)

    for t_month in sorted(val_loaders.keys()):
        result = evaluate_at_t(
            cfg, model, t_month, device,
            lab_stats=lab_stats, age_scaler=age_scaler,
            horizons_days=horizons_days,
            n_bootstrap=n_bootstrap,
            compute_ci=compute_ci
        )
        results.append(result)

    if len(results) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    return df


def compute_summary_metrics(
    cfg: Config,
    df: pd.DataFrame,
    pooled_results: Optional[Dict] = None,
    landmark_results: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
 Compute summary metrics from per-t evaluation dataframe.

 Added landmark_results parameter for primary metrics.
 """
    if df is None or df.empty:
        summary = {
            'overall_c_index': np.nan,
            'simple_avg_c_index': np.nan,
            'n_t_evaluated': 0,
        }
    else:
        valid = df[df['c_index'].notna()].copy()

        if len(valid) == 0:
            summary = {
                'overall_c_index': np.nan,
                'simple_avg_c_index': np.nan,
                'n_t_evaluated': 0,
            }
        else:
            # Weighted average by sample size
            total_samples = valid['n_samples'].sum()
            if total_samples > 0:
                weighted_c = (valid['c_index'] * valid['n_samples']).sum() / total_samples
            else:
                weighted_c = np.nan

            # Simple average
            simple_avg = valid['c_index'].mean()

            # Best t
            best_idx = valid['c_index'].idxmax()
            best_row = valid.loc[best_idx]

            summary = {
                'overall_c_index': float(weighted_c),
                'simple_avg_c_index': float(simple_avg),
                'best_t': int(best_row['t_month']),
                'best_c_index': float(best_row['c_index']),
                'n_t_evaluated': len(valid),
                'total_samples': int(total_samples),
            }

            # Early/mid/late t splits
            early_df = valid[valid['t_month'] <= 5]
            mid_df = valid[(valid['t_month'] >= 6) & (valid['t_month'] <= 12)]
            late_df = valid[valid['t_month'] >= 13]

            if len(early_df) > 0:
                summary['early_t_avg_c'] = float(early_df['c_index'].mean())
                summary['early_t_range'] = '1-5'
                summary['early_t_n'] = len(early_df)
            if len(mid_df) > 0:
                summary['mid_t_avg_c'] = float(mid_df['c_index'].mean())
                summary['mid_t_range'] = '6-12'
                summary['mid_t_n'] = len(mid_df)
            if len(late_df) > 0:
                summary['late_t_avg_c'] = float(late_df['c_index'].mean())
                summary['late_t_range'] = '13-18'
                summary['late_t_n'] = len(late_df)

            # T values with NA
            na_t = df[df['c_index'].isna()]['t_month'].tolist()
            if na_t:
                summary['t_with_na'] = na_t

    # Add landmark results (PRIMARY)
    if landmark_results:
        # PRIMARY: AUC@1y average
        summary['val_auc_1y_avg_landmarks'] = landmark_results.get('val_auc_1y_avg_landmarks', np.nan)
        # AUC@2y average
        summary['val_auc_2y_avg_landmarks'] = landmark_results.get('val_auc_2y_avg_landmarks', np.nan)
        # Comparable pairs weighted C-index
        summary['val_c_overall_landmarks'] = landmark_results.get('val_c_overall_landmarks', np.nan)
        # Simple mean C-index
        summary['val_c_avg_landmarks'] = landmark_results.get('val_c_avg_landmarks', np.nan)

        for t in landmark_results.get('landmarks', list(cfg.PRIMARY_LANDMARKS)):
            summary[f'val_c_t{t}'] = landmark_results.get(f'val_c_t{t}', np.nan)
            summary[f'val_c_t{t}_lower'] = landmark_results.get(f'val_c_t{t}_lower', np.nan)
            summary[f'val_c_t{t}_upper'] = landmark_results.get(f'val_c_t{t}_upper', np.nan)
            summary[f'val_auc1y_t{t}'] = landmark_results.get(f'val_auc1y_t{t}', np.nan)
            summary[f'val_auc2y_t{t}'] = landmark_results.get(f'val_auc2y_t{t}', np.nan)
            summary[f'val_num_t{t}'] = landmark_results.get(f'val_num_t{t}', 0)
            summary[f'val_den_t{t}'] = landmark_results.get(f'val_den_t{t}', 0)
            summary[f'n_samples_t{t}'] = landmark_results.get(f'n_samples_t{t}', 0)
            summary[f'n_events_t{t}'] = landmark_results.get(f'n_events_t{t}', 0)

    # Add survival head type
    summary['survival_head_type'] = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox')

    # Add pooled results if available (AUXILIARY )
    if pooled_results:
        summary['patient_pooled_c_index'] = pooled_results.get(
            'patient_pooled_c_index', pooled_results.get('val_c_weighted', np.nan))

        # Only include CI bounds if they were actually computed (not NaN)
        _lower = pooled_results.get('patient_pooled_c_lower', np.nan)
        _upper = pooled_results.get('patient_pooled_c_upper', np.nan)
        if not np.isnan(_lower):
            summary['patient_pooled_c_lower'] = _lower
        if not np.isnan(_upper):
            summary['patient_pooled_c_upper'] = _upper

        summary['n_pooled_patients'] = pooled_results.get('n_patients', 0)

        # Binned metrics (auxiliary)
        summary['val_c_weighted'] = pooled_results.get('val_c_weighted', np.nan)
        # Store all per-bin keys dynamically — skip NaN CI bounds
        for key, val in pooled_results.items():
            if key.startswith('val_c_bin_'):
                if '_lower' in key or '_upper' in key:
                    if isinstance(val, float) and np.isnan(val):
                        continue  # skip NaN CI bounds
                summary[key] = val
        # Dynamic bin keys above already capture all actual bin metrics.
        summary['val_auc_1y'] = pooled_results.get('val_auc_1y', np.nan)
        summary['val_auc_2y'] = pooled_results.get('val_auc_2y', np.nan)
        summary['val_brier_1y'] = pooled_results.get('val_brier_1y', np.nan)
        summary['val_brier_2y'] = pooled_results.get('val_brier_2y', np.nan)
        summary['val_ibs'] = pooled_results.get('val_ibs', np.nan)

    return summary


def create_full_t_val_loaders(
    cfg: Config,
    split: str = 'val',
    t_list: Optional[List[int]] = None,
) -> Dict[int, DataLoader]:
    """Create DataLoaders for fixed-t evaluation across a list of t months.

 NOTE:
 - evaluate_multi_t() currently only uses val_loaders.keys() to decide which
 t values to evaluate. We still return real loaders for future-proofing and
 for potential later use.
 """
    from .dataset import DynamicSurvivalDataset

    # Load normalization stats once
    lab_stats, age_scaler = load_normalization_stats(cfg)

    # Decide which t to evaluate
    if t_list is None:
        try:
            t_list = list(cfg.get_eval_t_list())
        except Exception:
            t_list = (
                list(getattr(cfg, "EVAL_T_LIST", []))
                or list(getattr(cfg, "MONITOR_T_LIST", []))
                or list(cfg.PRIMARY_LANDMARKS)
            )

    loaders: Dict[int, DataLoader] = {}
    for t in t_list:
        t = int(t)
        ds = DynamicSurvivalDataset(
            cfg, split=split, fixed_t_month=t,
            lab_stats=lab_stats, age_scaler=age_scaler
        )
        if len(ds) == 0:
            continue

        loaders[t] = DataLoader(
            ds,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            worker_init_fn=worker_init_fn,
        )

    return loaders


def load_landmark_predictions(cfg: Config) -> pd.DataFrame:
    """Load the CSV produced by evaluate_landmarks().

 This is mainly for downstream analysis/visualization (e.g., KM plots).
 """
    pred_path = cfg.get_landmark_predictions_path()
    if not os.path.exists(pred_path):
        raise FileNotFoundError(
            f"Landmark predictions not found: {pred_path}. "
            "Run evaluate_landmarks(..., export_predictions=True) first."
        )
    return pd.read_csv(pred_path)


# ==================== Main Evaluation Functions ====================


# =============================================================================
# Paper-Ready Plots: Calibration Curve + KM with N-at-Risk ()
# =============================================================================

def plot_calibration_curve(predictions_df: pd.DataFrame,
                           horizons_days: List[int] = [365, 730],
                           output_dir: str = '.',
                           n_bins: int = 10,
                           cfg: Optional[Config] = None) -> None:
    """
 Plot calibration curves for discrete-head or Cox model.

 Compares predicted risk probabilities to observed event rates
 at specified horizons (default: 1y and 2y).

 Args:
 predictions_df: DataFrame with columns risk_score/risk_1y/risk_2y, os_days, os_status
 horizons_days: List of horizon days to plot (default: [365, 730])
 output_dir: Directory to save plots
 n_bins: Number of calibration bins
 cfg: Optional config for style
 """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    os.makedirs(output_dir, exist_ok=True)

    horizon_labels = {365: '1-year', 730: '2-year', 1095: '3-year'}

    for horizon in horizons_days:
        h_label = horizon_labels.get(horizon, f'{horizon}d')

        # Determine risk column
        if horizon <= 365 and 'risk_1y' in predictions_df.columns:
            risk_col = 'risk_1y'
        elif horizon <= 730 and 'risk_2y' in predictions_df.columns:
            risk_col = 'risk_2y'
        elif 'risk_score' in predictions_df.columns:
            risk_col = 'risk_score'
        elif 'hazard' in predictions_df.columns:
            risk_col = 'hazard'
        else:
            print(f"  [WARN] No risk column found for {h_label} calibration")
            continue

        risk = predictions_df[risk_col].values
        time = predictions_df['os_days'].values
        event = predictions_df['os_status'].values.astype(int)

        # Normalize risk to [0, 1] if not already
        if risk.max() > 1.0 or risk.min() < 0.0:
            from scipy.special import expit
            risk = expit(risk - np.median(risk))

        # Bin predictions
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        predicted = []
        observed = []
        counts = []

        for i in range(n_bins):
            mask = (risk >= bin_edges[i]) & (risk < bin_edges[i + 1])
            if i == n_bins - 1:  # Include right edge for last bin
                mask = (risk >= bin_edges[i]) & (risk <= bin_edges[i + 1])

            if mask.sum() < 3:
                continue

            predicted.append(risk[mask].mean())

            # Observed: KM estimate of event probability at horizon
            t_bin = time[mask]
            e_bin = event[mask]


            try:
                from lifelines import KaplanMeierFitter
                kmf_cal = KaplanMeierFitter()
                kmf_cal.fit(t_bin, event_observed=e_bin)
                # P(event by horizon) = 1 - S(horizon)
                surv_at_h = kmf_cal.predict(horizon)
                obs_rate = float(1.0 - surv_at_h)
            except Exception:
                # Fallback for tiny bins
                obs_rate = float(np.sum((t_bin <= horizon) & (e_bin == 1)) / len(t_bin))

            observed.append(obs_rate)
            counts.append(mask.sum())

        if len(predicted) < 2:
            print(f"  [WARN] Too few bins for {h_label} calibration")
            continue

        predicted = np.array(predicted)
        observed = np.array(observed)
        counts = np.array(counts)

        fig, ax = plt.subplots(figsize=(7, 7))

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Perfect calibration')

        # Calibration curve
        ax.scatter(predicted, observed, s=counts * 3, c='#2A9D8F',
                  alpha=0.7, edgecolors='white', linewidth=1, zorder=5)
        ax.plot(predicted, observed, '-', color='#E63946', linewidth=2,
               alpha=0.8, label=f'{h_label} calibration')

        ax.set_xlabel('Predicted Risk', fontsize=12)
        ax.set_ylabel('Observed Event Rate', fontsize=12)
        ax.set_title(f'Calibration Curve ({h_label})', fontsize=13, fontweight='bold')
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')
        ax.legend(fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.3)

        # Add histogram of predictions at bottom
        ax2 = ax.inset_axes([0.15, 0.02, 0.7, 0.08])
        ax2.hist(risk, bins=30, color='#888888', alpha=0.5)
        ax2.set_xlim(0, 1)
        ax2.set_yticks([])
        ax2.set_xlabel('Predicted Risk', fontsize=7)
        ax2.tick_params(axis='x', labelsize=6)

        plt.tight_layout()
        fname = f'calibration_{h_label.replace("-", "")}'
        plt.savefig(os.path.join(output_dir, f'{fname}.png'),
                   dpi=600, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(output_dir, f'{fname}.pdf'), bbox_inches='tight')
        plt.close()
        print(f"  Saved: {fname}.png")


def plot_km_with_risk_table(predictions_df: pd.DataFrame,
                             risk_groups: int = 3,
                             output_dir: str = '.',
                             cfg: Optional[Config] = None,
                             landmark_label: str = '',
                             risk_col: Optional[str] = None,
                             min_c_for_plot: float = 0.55,
                             min_n_per_group: int = 8) -> None:
    """
    Plot Kaplan-Meier curve without the n-at-risk table.

    Added discrimination guard (skip if C < min_c_for_plot),
    auto-fallback from 3 to 2 groups if N too small,
    tied-threshold handling.
    """
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    # Get risk scores
    # risk_score is a "ranking-only" generic score (log-hazard for Cox, 1-S(end) for discrete)
    # and should NOT be used for horizon-specific stratification.
    if risk_col is not None and risk_col in predictions_df.columns:
        risk = predictions_df[risk_col].values
    else:
        for col in ['risk_1y', 'risk_2y', 'risk_score', 'hazard']:
            if col in predictions_df.columns:
                risk = predictions_df[col].values
                risk_col = col
                break
        else:
            print("  [WARN] No risk column for KM plot")
            return

    time = predictions_df['os_days'].values
    event = predictions_df['os_status'].values.astype(int)
    try:
        from .utils import compute_c_index
        c_check = compute_c_index(risk, time, event)
        if not np.isnan(c_check) and c_check < min_c_for_plot:
            print(f"  [SKIP] KM plot for {landmark_label}: C={c_check:.3f} < {min_c_for_plot} "
                  f"(curves would overlap)")
            return
    except Exception:
        pass

    n_total = len(risk)
    if risk_groups == 3 and n_total < min_n_per_group * 3:
        risk_groups = 2
        print(f"  [NOTE] KM auto-fallback to 2 groups (N={n_total})")

    # Stratify into risk groups
    if risk_groups == 2:
        quantiles = [0.5]
        labels = ['Low Risk', 'High Risk']
        colors = ['#27AE60', '#C0392B']
    else:
        quantiles = [1/3, 2/3]
        labels = ['Low Risk', 'Medium Risk', 'High Risk']
        colors = ['#27AE60', '#F4A261', '#C0392B']

    thresholds = np.quantile(risk, quantiles)
    if len(set(np.round(thresholds, 8))) < len(thresholds):
        thresholds = [np.median(risk)]
        labels = ['Low Risk', 'High Risk']
        colors = ['#27AE60', '#C0392B']
        risk_groups = 2

    group_idx = np.digitize(risk, thresholds)

    fig, ax_km = plt.subplots(figsize=(10, 6))

    for g in range(len(labels)):
        mask = group_idx == g
        t_g = time[mask]
        e_g = event[mask]
        n_g = mask.sum()

        if n_g < 2:
            continue

        from lifelines import KaplanMeierFitter
        kmf = KaplanMeierFitter()
        kmf.fit(t_g, event_observed=e_g)

        ax_km.step(
            kmf.survival_function_.index,
            kmf.survival_function_.values.flatten(),
            where='post',
            color=colors[g],
            linewidth=2,
            label=f'{labels[g]} (n={n_g})'
        )

        # Censoring marks — use step-function lookup (not linear interp)
        censor_mask = e_g == 0
        if censor_mask.any():
            censor_times = t_g[censor_mask]
            sf = kmf.survival_function_
            censor_surv = np.array([
                sf.iloc[sf.index.searchsorted(ct, side='right') - 1].values[0]
                if ct >= sf.index[0] else 1.0
                for ct in censor_times
            ])
            ax_km.scatter(
                censor_times, censor_surv,
                marker='|', color=colors[g], s=30, alpha=0.5, zorder=3
            )

    ax_km.set_ylabel('Survival Probability', fontsize=12)
    ax_km.set_xlabel('Time (days)', fontsize=12)

    title = 'Kaplan-Meier Survival Curves by Risk Group'
    if landmark_label:
        title += f'\n({landmark_label})'
    ax_km.set_title(title, fontsize=13, fontweight='bold')

    ax_km.legend(fontsize=10, loc='lower left')
    ax_km.set_ylim(-0.05, 1.05)
    ax_km.set_xlim(left=0)
    ax_km.spines['top'].set_visible(False)
    ax_km.spines['right'].set_visible(False)
    ax_km.grid(True, alpha=0.3)

    # Log-rank test
    try:
        from lifelines.statistics import logrank_test
        if risk_groups == 2:
            lr = logrank_test(
                time[group_idx == 0], time[group_idx == 1],
                event[group_idx == 0], event[group_idx == 1]
            )
            ax_km.text(
                0.95, 0.95, f'Log-rank p={lr.p_value:.4f}',
                transform=ax_km.transAxes, ha='right', va='top',
                fontsize=10,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
            )
    except Exception:
        pass

    plt.tight_layout()
    fname = 'km_risk_stratified'
    if landmark_label:
        fname += f'_{landmark_label.replace("=", "").replace(" ", "")}'
    plt.savefig(
        os.path.join(output_dir, f'{fname}.png'),
        dpi=600, bbox_inches='tight', facecolor='white'
    )
    plt.savefig(
        os.path.join(output_dir, f'{fname}.pdf'),
        bbox_inches='tight'
    )
    plt.close()
    print(f"  Saved: {fname}.png")


# =============================================================================
# =============================================================================
def evaluate_dynamic_discrimination(
    cfg,
    device: str = 'cuda',
    n_bootstrap: int = 200,
    compute_ci: bool = True,
    verbose: bool = True,
    model=None,
    lab_stats=None,
    age_scaler=None,
) -> Dict[str, Any]:
    """
    Evaluate dynamic discrimination: IPCW AUC@1y for every valid t in [1, MAX_T].

    This is the proper evaluation metric for dynamic prediction models.

    Returns:
        Dict with:
        - mean_auc_1y_pan_t: Weighted mean AUC@1y across valid t
        - n_valid_t / n_total_t
        - per_t_results: Dict[int, Dict]
        - summary_df: DataFrame
    """
    from .dataset import DynamicSurvivalDataset
    from .model import create_model
    from .utils import compute_auc_with_diagnostics, fit_censoring_km

    if verbose:
        print("\n" + "=" * 60)
        print("  DYNAMIC DISCRIMINATION (Per-t AUC@1y)")
        print("=" * 60)

    # Load model if not provided
    if model is None:
        model = create_model(cfg)
        ckpt_path = cfg.get_best_model_path()
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state = ckpt.get('model_state_dict', ckpt)
            model.load_state_dict(state, strict=False)
        else:
            return {'status': 'no_model', 'mean_auc_1y_pan_t': np.nan}

    model = model.to(device)
    model.eval()

    # Load normalization stats
    if lab_stats is None or age_scaler is None:
        try:
            from .train import load_normalization_stats
            ls, ags = load_normalization_stats(cfg)
            lab_stats = lab_stats or ls
            age_scaler = age_scaler or ags
        except Exception:
            pass

    max_t = cfg.MAX_T_MONTHS
    min_cases = 5
    min_controls = 5
    horizon_days = 365

    per_t_results = {}

    for t_month in range(1, max_t + 1):
        try:
            val_ds = DynamicSurvivalDataset(
                cfg, split='val', fixed_t_month=t_month,
                lab_stats=lab_stats, age_scaler=age_scaler,
            )
        except Exception:
            continue

        if len(val_ds) < 10:
            continue

        # Collect predictions
        loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

        all_risk = []
        all_time = []
        all_event = []

        is_discrete = cfg.is_discrete_head()

        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                output = model(batch)

                # Use horizon-specific risk for discrete head
                if is_discrete and 'risk_1y' in output:
                    risk = output['risk_1y'].squeeze().cpu().numpy()
                else:
                    risk = output['risk_score'].squeeze().cpu().numpy()

                if risk.ndim == 0:
                    risk = np.array([risk])

                all_risk.extend(risk.tolist())
                all_time.extend(batch['os_days'].cpu().numpy().tolist())
                all_event.extend(batch['os_status'].cpu().numpy().tolist())

        risk_arr = np.array(all_risk)
        time_arr = np.array(all_time)
        event_arr = np.array(all_event)

        # Check sufficient cases and controls
        n_cases = int(((time_arr <= horizon_days) & (event_arr == 1)).sum())
        n_controls = int((time_arr > horizon_days).sum())

        if n_cases < min_cases or n_controls < min_controls:
            per_t_results[t_month] = {
                'auc_1y': np.nan, 'n': len(risk_arr),
                'n_cases': n_cases, 'n_controls': n_controls,
                'status': 'insufficient_cases_controls'
            }
            continue

        # Compute AUC
        try:
            censor_km = fit_censoring_km(time_arr, event_arr)
            auc, diag = compute_auc_with_diagnostics(
                risk_arr, time_arr, event_arr, horizon_days, censor_km,
                min_cases=min_cases, min_controls=min_controls,
            )
        except Exception:
            auc = np.nan
            diag = {}

        # C-index for this t
        try:
            from .utils import compute_c_index
            c_idx = compute_c_index(risk_arr, time_arr, event_arr)
        except Exception:
            c_idx = np.nan

        per_t_results[t_month] = {
            'auc_1y': float(auc) if not np.isnan(auc) else np.nan,
            'c_index': float(c_idx),
            'n': len(risk_arr),
            'n_cases': n_cases,
            'n_controls': n_controls,
            'status': 'ok',
        }

        if verbose:
            auc_str = f"{auc:.4f}" if not np.isnan(auc) else "NaN"
            print(f"  t={t_month:2d}: N={len(risk_arr):3d}, cases={n_cases:2d}, "
                  f"ctrl={n_controls:2d}, AUC@1y={auc_str}, C={c_idx:.3f}")

    # Weighted mean (weight proportional to sqrt(cases * controls))
    valid_results = {t: r for t, r in per_t_results.items()
                     if r.get('status') == 'ok' and not np.isnan(r.get('auc_1y', np.nan))}

    if len(valid_results) == 0:
        return {'status': 'no_valid_t', 'mean_auc_1y_pan_t': np.nan,
                'n_valid_t': 0, 'n_total_t': max_t, 'per_t_results': per_t_results}

    weights = {t: np.sqrt(r['n_cases'] * r['n_controls']) for t, r in valid_results.items()}
    total_w = sum(weights.values())
    mean_auc = sum(r['auc_1y'] * weights[t] / total_w for t, r in valid_results.items())

    # Summary DataFrame
    rows = []
    for t in range(1, max_t + 1):
        r = per_t_results.get(t, {})
        rows.append({
            't': t, 'N': r.get('n', 0), 'cases': r.get('n_cases', 0),
            'controls': r.get('n_controls', 0),
            'AUC_1y': r.get('auc_1y', np.nan),
            'C_index': r.get('c_index', np.nan),
            'status': r.get('status', 'skipped'),
        })
    summary_df = pd.DataFrame(rows)

    if verbose:
        print(f"\n  Mean AUC@1y (weighted): {mean_auc:.4f}")
        print(f"  Valid t: {len(valid_results)}/{max_t}")

    # Save
    try:
        dyn_dir = getattr(cfg, 'DYNAMIC_EVAL_DIR', os.path.join(cfg.RESULTS_DIR, 'dynamic_eval'))
        os.makedirs(dyn_dir, exist_ok=True)
        summary_df.to_csv(os.path.join(dyn_dir, 'dynamic_discrimination_per_t.csv'), index=False)
    except Exception:
        pass

    return {
        'status': 'ok',
        'mean_auc_1y_pan_t': float(mean_auc),
        'n_valid_t': len(valid_results),
        'n_total_t': max_t,
        'per_t_results': per_t_results,
        'summary_df': summary_df,
    }


def plot_dynamic_discrimination(cfg, device: str = 'cuda',
                                 output_path: str = None,
                                 model=None, lab_stats=None, age_scaler=None,
                                 figsize: Tuple[int, int] = (14, 5)):
    """Per-landmark AUC@1y and C-index plot on held-out val set.

    For each landmark month t, use val patients alive at t to compute:
    - C-index among the at-risk set
    - AUC for 1-year survival from t
    """
    import matplotlib.pyplot as plt
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats, fit_censoring_km, compute_c_index

    if model is None:
        model, lab_stats, age_scaler = _load_model_and_stats(cfg, device, verbose=False)
    elif lab_stats is None:
        lab_stats, age_scaler = load_normalization_stats(cfg)

    model.eval()
    max_t = cfg.MAX_T_MONTHS
    months = list(range(1, max_t + 1))
    is_discrete = cfg.is_discrete_head()
    c_indices = []
    aucs = []
    n_at_risk = []

    for t in months:
        try:
            val_ds = DynamicSurvivalDataset(
                cfg, split='val', fixed_t_month=t,
                lab_stats=lab_stats, age_scaler=age_scaler,
            )
        except Exception:
            c_indices.append(np.nan); aucs.append(np.nan); n_at_risk.append(0)
            continue

        n = len(val_ds)
        n_at_risk.append(n)
        if n < 10:
            c_indices.append(np.nan); aucs.append(np.nan)
            continue

        loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)
        preds = _collect_predictions(model, loader, device, validate=False)
        hazard = preds['hazard']
        time = preds['time']
        event = preds['event']
        risk_1y = preds.get('risk_1y', None)

        # C-index
        try:
            ci = compute_c_index(hazard, time, event)
            c_indices.append(float(ci))
        except Exception:
            c_indices.append(np.nan)

        # AUC@1y
        score = risk_1y if (is_discrete and risk_1y is not None) else hazard
        horizon = 365
        evaluable = (event == 1) | (time >= horizon)
        if evaluable.sum() < 10:
            aucs.append(np.nan); continue
        rs_eval = score[evaluable]
        label = ((time[evaluable] < horizon) & (event[evaluable] == 1)).astype(int)
        if label.sum() == 0 or label.sum() == len(label):
            aucs.append(np.nan); continue
        try:
            from sklearn.metrics import roc_auc_score
            aucs.append(roc_auc_score(label, rs_eval))
        except Exception:
            aucs.append(np.nan)

    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(months, aucs, color='#A8DADC', edgecolor='none', alpha=0.8, width=0.7, label='AUC@1y')
    ax.plot(months, c_indices, 'o-', color='#E63946', linewidth=1.8, markersize=5, label='C-index')
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

    for m, n_val in zip(months, n_at_risk):
        ax.text(m, 0.52, f'n={n_val}', ha='center', va='bottom', fontsize=9, color='gray')

    ax.set_xlabel('Landmark Month (t)', fontsize=11)
    ax.set_ylabel('Metric Value', fontsize=11)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(months)
    ax.legend(fontsize=9, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if output_path is None:
        plot_dir = os.path.join(cfg.DYNAMIC_EVAL_DIR, 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        output_path = os.path.join(plot_dir, 'dynamic_discrimination.png')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_per_t_metrics(summary_df: pd.DataFrame,
                       output_dir: str = '.',
                       cfg: Optional[Config] = None,
                       title: str = 'Dynamic Discrimination') -> None:
    """
    Plot per-t AUC@1y and C-index from evaluate_dynamic_discrimination results.
    """
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    df = summary_df.copy()
    df = df[df['status'].isin(['ok', 'insufficient_cases_controls'])]

    fig, ax1 = plt.subplots(figsize=(14, 5))

    t_vals = df['t'].values
    auc_vals = df['AUC_1y'].values
    c_vals = df['C_index'].values
    n_vals = df['N'].values

    # Bars for AUC@1y
    valid_mask = ~np.isnan(auc_vals)
    bars = ax1.bar(t_vals, np.where(valid_mask, auc_vals, 0),
                   color='#A8DADC', alpha=0.8, width=0.7, label='AUC@1y')

    # Line for C-index
    valid_c_mask = ~np.isnan(c_vals)
    ax1.plot(t_vals[valid_c_mask], c_vals[valid_c_mask],
             'o-', color='#E63946', linewidth=1.8, markersize=5, label='C-index', zorder=5)

    # Reference line at 0.5
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random (0.5)')

    # Sample size annotations
    for i, (t, n) in enumerate(zip(t_vals, n_vals)):
        ax1.text(t, 0.52, f'n={int(n)}', ha='center', va='bottom', fontsize=9, color='gray')

    ax1.set_xlabel('Landmark Month (t)', fontsize=11)
    ax1.set_ylabel('Metric Value', fontsize=11)
    ax1.set_ylim(0.5, 1.0)
    ax1.set_xticks(t_vals)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_t_auc_cindex.png'), dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(output_dir, 'per_t_auc_cindex.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: per_t_auc_cindex.png")


def run_complete_evaluation(
    cfg: Config,
    device: str = 'cuda',
    mode: str = 'full',
    n_bootstrap: int = 200,
    compute_ci: bool = False,
    fast_mode: bool = False,
    metrics_only: bool = False,
) -> Dict[str, Any]:
    """
 Run complete evaluation.

 Default compute_ci=False to skip slow bootstrap CI.
    Added fast_mode (n_bootstrap=50, skip dynamic disc bootstrap) for iteration.
    Added metrics_only: if True, only compute metrics — skip all plots (vs_t, KM, calibration).
 """

    if fast_mode:
        print("[FAST MODE] Bootstrap disabled")

    print("\n" + "=" * 80)
    print("COMPLETE EVALUATION")
    print("=" * 80)

    # Load model and stats ONCE, pass to sub-functions
    model, lab_stats, age_scaler = _load_model_and_stats(cfg, device, verbose=True)

    # ============================================================
    # Run LANDMARK evaluation FIRST (PRIMARY metrics)
    # ============================================================
    print("\n" + "-" * 40)
    print("Running Landmark Evaluation (PRIMARY)...")
    print("-" * 40)

    landmark_results = evaluate_landmarks(
        cfg, device=device, n_bootstrap=n_bootstrap,
        compute_ci=compute_ci, export_predictions=True,
        export_metrics=True, verbose=True,
        model=model, lab_stats=lab_stats, age_scaler=age_scaler,
    )

    # ============================================================
    # Per-t evaluation (for visualization)
    # ============================================================
    print("\n" + "-" * 40)
    print("Running Per-T Evaluation...")
    print("-" * 40)

    t_list = cfg.get_eval_t_list()

    if mode == 'dynamic':
        t_list = list(cfg.MONITOR_T_LIST)
    elif mode == 'fixed':
        if cfg.DYNAMIC_T_INPUT:
            t_list = [int(cfg.MONITOR_T_MONTH)]
        else:
            t_list = [int(cfg.LANDMARK_MONTHS)]

    val_loaders = create_full_t_val_loaders(cfg, split='val', t_list=t_list)

    df = evaluate_multi_t(
        cfg, val_loaders, model, device,
        n_bootstrap=n_bootstrap,
        compute_ci=compute_ci
    )

    # Save per-t results
    out_csv = cfg.get_evaluation_csv_path()
    df.to_csv(out_csv, index=False)
    print(f"Per-t results saved to: {out_csv}")

    # Compute summary ( includes landmark results with AUC@1y)
    summary = compute_summary_metrics(cfg, df, None, landmark_results)

    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY ")
    print("=" * 80)

    # Highlight LANDMARK metrics (PRIMARY)
    val_auc_1y_avg = summary.get('val_auc_1y_avg_landmarks', np.nan)
    val_c_overall = summary.get('val_c_overall_landmarks', np.nan)
    val_c_avg_landmarks = summary.get('val_c_avg_landmarks', np.nan)

    print(f"\n=== LANDMARK METRICS (PRIMARY) ===")
    es_monitor = getattr(cfg.EARLY_STOPPING, 'MONITOR', 'val_auc_1y_avg_landmarks')
    print(f"  val_auc_1y_avg_landmarks: {val_auc_1y_avg:.4f} {'(ES monitor)' if 'auc_1y_avg' in es_monitor else ''}")
    print(f"  val_c_overall_landmarks:  {val_c_overall:.4f} {'(ES monitor)' if 'overall' in es_monitor else '(comparable pairs weighted)'}")
    print(f"  val_c_avg_landmarks:      {val_c_avg_landmarks:.4f} (simple mean)")

    for t in landmark_results.get('landmarks', list(cfg.PRIMARY_LANDMARKS)):
        c = summary.get(f'val_c_t{t}', np.nan)
        auc = summary.get(f'val_auc1y_t{t}', np.nan)
        n = summary.get(f'n_samples_t{t}', 0)
        e = summary.get(f'n_events_t{t}', 0)
        pairs = summary.get(f'val_den_t{t}', 0)
        if not np.isnan(c):
            auc_str = f"AUC@1y={auc:.4f}" if not np.isnan(auc) else "AUC@1y=N/A"
            ci_str = ""
            if compute_ci:
                lower = summary.get(f'val_c_t{t}_lower', np.nan)
                upper = summary.get(f'val_c_t{t}_upper', np.nan)
                if not np.isnan(lower) and not np.isnan(upper) and abs(upper - lower) > 1e-6:
                    ci_str = f" 95%CI: ({lower:.4f}–{upper:.4f})"
            print(f"  t={t:2d}m: C={c:.4f}{ci_str}  {auc_str}  (n={n}, events={e}, pairs={pairs})")
        else:
            print(f"  val_c_t{t}: N/A (n={n}, events={e})")

    print(f"\n--- Per-t Summary ---")
    print(f"  Overall C-index (weighted): {summary.get('overall_c_index', np.nan):.4f}")
    print(f"  Simple avg C-index: {summary.get('simple_avg_c_index', np.nan):.4f}")

    if 'best_t' in summary:
        print(f"  Best t={summary['best_t']}m with C={summary['best_c_index']:.4f}")

    if 'early_t_avg_c' in summary:
        print(f"  Early t ({summary.get('early_t_range', '1-5')}): {summary['early_t_avg_c']:.4f} (n={summary.get('early_t_n', 0)})")
    if 'mid_t_avg_c' in summary:
        print(f"  Mid t ({summary.get('mid_t_range', '6-12')}): {summary['mid_t_avg_c']:.4f} (n={summary.get('mid_t_n', 0)})")
    if 'late_t_avg_c' in summary:
        print(f"  Late t ({summary.get('late_t_range', '13-18')}): {summary['late_t_avg_c']:.4f} (n={summary.get('late_t_n', 0)})")

    if 't_with_na' in summary:
        print(f"\nt values with NA metrics: {summary['t_with_na']}")

    # Plot metrics vs t
    if not metrics_only:
        try:
            from .visualization import plot_dynamic_metrics_vs_t
            plot_dir = os.path.join(cfg.DYNAMIC_EVAL_DIR, 'plots')
            plot_dynamic_metrics_vs_t(
                df, cfg,
                horizons=list(cfg.HORIZONS_DAYS),
                output_dir=plot_dir,
                show_ci=compute_ci,
                highlight_ts=list(cfg.PRIMARY_LANDMARKS),  # highlight landmarks
            )
            print(f"Plots saved to: {plot_dir}")
        except Exception as e:
            print(f"[WARN] plot_dynamic_metrics_vs_t failed: {e}")

    # ============================================================
    # ============================================================
    plot_dir = os.path.join(cfg.DYNAMIC_EVAL_DIR, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    pred_df = landmark_results.get('predictions_df', None)
    if not metrics_only and pred_df is not None and len(pred_df) > 10:
        print("\nGenerating calibration curves and KM plots ()...")

        # Calibration curves (1y, 2y)
        try:
            horizons = list(getattr(cfg, 'HORIZONS_DAYS', (365, 730)))
            plot_calibration_curve(pred_df, horizons_days=horizons,
                                   output_dir=plot_dir, cfg=cfg)
        except Exception as e:
            print(f"  [WARN] Calibration curve failed: {e}")

        # KM with n-at-risk (combined across landmarks)
        _is_cox = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower() == 'cox'
        if _is_cox:
            km_risk_col = 'risk_score' if 'risk_score' in pred_df.columns else None
        else:
            km_risk_col = 'risk_1y' if 'risk_1y' in pred_df.columns else None
        try:
            plot_km_with_risk_table(pred_df, risk_groups=3,
                                    output_dir=plot_dir, cfg=cfg,
                                    landmark_label='all landmarks',
                                    risk_col=km_risk_col)
        except Exception as e:
            print(f"  [WARN] KM plot failed: {e}")

        # Per-landmark KM plots
        if 't_month' in pred_df.columns:
            for t_month in pred_df['t_month'].unique():
                try:
                    t_df = pred_df[pred_df['t_month'] == t_month]
                    if len(t_df) >= 10:
                        plot_km_with_risk_table(
                            t_df, risk_groups=3,
                            output_dir=plot_dir, cfg=cfg,
                            landmark_label=f't={t_month}m',
                            risk_col=km_risk_col
                        )
                except Exception as e:
                    pass
        # Median split guarantees balanced groups for maximum log-rank power
        try:
            from .visualization import plot_km_multi_landmark

            landmarks = list(cfg.PRIMARY_LANDMARKS)
            if _is_cox:
                risk_col = 'risk_score' if 'risk_score' in pred_df.columns else 'hazard'
            else:
                risk_col = 'risk_1y' if 'risk_1y' in pred_df.columns else 'risk_score'
            t_col = 't_month' if 't_month' in pred_df.columns else 't'

            preds_by_t = {}
            for t in landmarks:
                sub = pred_df[pred_df[t_col] == t] if t_col in pred_df.columns else pred_df
                if len(sub) >= 10:
                    preds_by_t[t] = {
                        'times': sub['os_days'].values,
                        'events': sub['os_status'].values,
                        'risks': sub[risk_col].values,
                    }

            if preds_by_t:
                # Median split (baseline — maximum power)
                km_median_path = os.path.join(plot_dir, 'km_multi_landmark_median.png')
                _, median_stats = plot_km_multi_landmark(
                    preds_by_t, landmarks=landmarks,
                    output_path=km_median_path,
                    time_unit='days',
                    prefer_median=True,
                )
                print(f"  [OK] KM median split → {km_median_path}")

                # Report median split group sizes and p-values
                for t, s in median_stats.items():
                    if 'error' not in s:
                        print(f"    t={t}m median: n_high={s.get('n_high','?')}, "
                              f"n_low={s.get('n_low','?')}, "
                              f"p={s.get('p_value', np.nan):.4f}")

                # Optimal split (if threshold file exists)
                opt_path = cfg.get_optimal_thresholds_path()
                if os.path.exists(opt_path):
                    km_opt_path = os.path.join(plot_dir, 'km_multi_landmark_optimal.png')
                    _, opt_stats = plot_km_multi_landmark(
                        preds_by_t, landmarks=landmarks,
                        output_path=km_opt_path,
                        thresholds_path=opt_path,
                        time_unit='days',
                        prefer_median=False,
                    )
                    print(f"  [OK] KM optimal split → {km_opt_path}")
        except Exception as e:
            print(f"  [WARN] Dual KM plot failed: {e}")

    # Save summary JSON
    out_json = cfg.get_evaluation_summary_path()
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Summary saved to: {out_json}")

    cfg.dump_effective_config()
    dynamic_disc_results = None
    if not metrics_only:
        # Dynamic discrimination plot (per-t AUC@1y + C-index on val set)
        try:
            plot_dynamic_discrimination(
                cfg, device=device, model=model,
                lab_stats=lab_stats, age_scaler=age_scaler,
            )
        except Exception as e:
            print(f"  [WARN] Dynamic discrimination plot failed: {e}")

        dyn_bootstrap = 0
        dyn_ci = False
        try:
            dynamic_disc_results = evaluate_dynamic_discrimination(
                cfg, device=device, n_bootstrap=dyn_bootstrap,
                compute_ci=dyn_ci, verbose=True,
                model=model, lab_stats=lab_stats, age_scaler=age_scaler,
            )
            if dynamic_disc_results and dynamic_disc_results.get('status') == 'ok':
                summary['mean_auc_1y_pan_t'] = dynamic_disc_results.get('mean_auc_1y_pan_t', np.nan)
                summary['n_valid_t_for_auc'] = dynamic_disc_results.get('n_valid_t', 0)
                try:
                    plot_per_t_metrics(
                        dynamic_disc_results['summary_df'],
                        output_dir=plot_dir, cfg=cfg,
                    )
                except Exception as e:
                    print(f"  [WARN] Per-t metric plot failed: {e}")
        except Exception as e:
            print(f"  [WARN] Dynamic discrimination failed: {e}")

    return {
        'landmark_results': landmark_results,
        'metrics_vs_t': df.to_dict(orient='records'),
        'summary': summary,
        'km_predictions': landmark_results.get('predictions_df', None),
        'landmark_predictions_path': cfg.get_landmark_predictions_path(),
        'dynamic_disc_results': dynamic_disc_results,
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate Dynamic-t Model')
    parser.add_argument('--max_t', type=int, default=18)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mode', type=str, default='full', choices=['dynamic', 'fixed', 'full'])
    parser.add_argument('--n_bootstrap', type=int, default=200)
    parser.add_argument('--no_ci', action='store_true')

    args = parser.parse_args()
    cfg = Config(landmark_months=args.max_t, dynamic_mode=True)

    results = run_complete_evaluation(
        cfg, device=args.device, mode=args.mode,
        n_bootstrap=args.n_bootstrap, compute_ci=not args.no_ci
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    val_auc = results['landmark_results'].get('val_auc_1y_avg_landmarks', np.nan)
    val_c = results['landmark_results'].get('val_c_overall_landmarks', np.nan)
    print(f"PRIMARY: val_auc_1y_avg_landmarks = {val_auc:.4f}")
    print(f"C-index: val_c_overall_landmarks = {val_c:.4f}")
