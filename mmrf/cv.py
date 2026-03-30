"""
    5-Fold Cross-Validation Pipeline for Dynamic Survival Model.

Standard CV workflow (3 phases):

  Phase 1 — Train:  run_cv_pipeline(cfg)
      Split train → K folds, train K models.
      Output: fold_0..fold_4/ with models, breslow, norm_stats, thresholds.

  Phase 2 — Evaluate on held-out val:  evaluate_cv_folds_on_val(cfg)
      Load each fold model → run on ORIGINAL val split → per-fold metrics.
      This is the honest generalization estimate.

  Phase 3 — Select final model:  select_or_ensemble(cfg)
      Option A: best single fold (highest val metric)
      Option B: ensemble (average risk scores across folds)
      Option C: retrain on full train (not implemented here)

Typical notebook usage:
    # If folds already trained:
    from mmrf.cv import evaluate_cv_folds_on_val, select_or_ensemble
    val_results = evaluate_cv_folds_on_val(cfg, device=device)
    final = select_or_ensemble(cfg, val_results, method='best')
"""

import os
import json
import shutil
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold


# =====================================================================
# Phase 1: Train K folds
# =====================================================================

def run_cv_pipeline(
    cfg,
    device: str = 'cuda',
    n_folds: Optional[int] = None,
    random_seed: Optional[int] = None,
    verbose: bool = True,
    force_train: bool = False,
    folds_to_train: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Run K-Fold CV on training data.
    Original val split is held out (never used during CV training).

    Args:
        cfg: Configuration object.
        device: Compute device string.
        n_folds: Number of folds (default from cfg.CV.N_FOLDS).
        random_seed: Random seed (default from cfg.CV.RANDOM_SEED).
        verbose: Print progress information.
        force_train: If False, skip folds whose best model already exists.
        folds_to_train: If set, only (re)train these fold indices (0-based).
                        Other folds are loaded from existing checkpoints.
    """
    from .dataset import PatientSurvivalDataset
    from .train import set_seed

    cv_cfg = getattr(cfg, 'CV', None)
    K = n_folds or (cv_cfg.N_FOLDS if cv_cfg else 5)
    seed = random_seed or (cv_cfg.RANDOM_SEED if cv_cfg else 42)
    set_seed(seed)

    cv_output_dir = os.path.join(cfg.OUTPUT_DIR, 'cv')
    os.makedirs(cv_output_dir, exist_ok=True)

    if verbose:
        print("\n" + "=" * 80)
        print(f"  PHASE 1: {K}-FOLD CV TRAINING")
        print("=" * 80)

    # Load full training data for PIDs + events
    full_train = PatientSurvivalDataset(cfg, split='train')
    patient_ids = np.array(full_train.patient_ids)
    events = np.array(full_train.os_status_original).astype(int)
    n_total = len(patient_ids)

    if verbose:
        print(f"  Total train patients: {n_total}, events: {events.sum()}")

    # Stratified K-fold
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
    fold_splits = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(n_total), events)):
        fold_splits.append((train_idx, val_idx))
        if verbose:
            print(f"  Fold {fold_idx}: train={len(train_idx)}(ev={events[train_idx].sum()}), "
                  f"val={len(val_idx)}(ev={events[val_idx].sum()})")

    # Save splits
    with open(os.path.join(cv_output_dir, 'cv_splits.json'), 'w') as f:
        json.dump({
            'n_folds': K, 'seed': seed,
            'folds': [{'train_pids': patient_ids[tr].tolist(),
                        'val_pids': patient_ids[va].tolist()}
                       for tr, va in fold_splits]
        }, f, indent=2)

    # Train each fold
    fold_metrics = []
    _force = force_train or getattr(cfg, 'FORCE_TRAIN', False)
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        if verbose:
            print(f"\n{'='*60}\n  FOLD {fold_idx + 1}/{K}\n{'='*60}")

        fold_dir = os.path.join(cv_output_dir, f'fold_{fold_idx}')
        fold_model_path = os.path.join(fold_dir, 'checkpoints', 'best_model.pth')

        should_train_this_fold = True
        if folds_to_train is not None and fold_idx not in folds_to_train:
            should_train_this_fold = False

        if not should_train_this_fold:
            if verbose:
                print(f"  [SKIP] Fold {fold_idx}: not in folds_to_train={folds_to_train}")
            os.makedirs(fold_dir, exist_ok=True)
            fold_split_path = os.path.join(fold_dir, 'fold_split.json')
            if not os.path.exists(fold_split_path):
                with open(fold_split_path, 'w') as f:
                    json.dump({
                        'fold': fold_idx,
                        'n_train': len(patient_ids[train_idx]),
                        'n_val': len(patient_ids[val_idx]),
                        'train_patient_ids': patient_ids[train_idx].tolist(),
                        'val_patient_ids': patient_ids[val_idx].tolist(),
                    }, f, indent=2)
            if os.path.exists(fold_model_path):
                fold_metrics.append(_load_skipped_fold_metrics(fold_idx, fold_model_path))
            else:
                fold_metrics.append({'fold': fold_idx, 'status': 'skipped_no_model'})
            continue

        if not _force and os.path.exists(fold_model_path):
            if verbose:
                print(f"  [SKIP] Fold {fold_idx}: model already exists at {fold_model_path}")
                print(f"         Set force_train=True to retrain.")
            os.makedirs(fold_dir, exist_ok=True)
            fold_split_path = os.path.join(fold_dir, 'fold_split.json')
            if not os.path.exists(fold_split_path):
                with open(fold_split_path, 'w') as f:
                    json.dump({
                        'fold': fold_idx,
                        'n_train': len(patient_ids[train_idx]),
                        'n_val': len(patient_ids[val_idx]),
                        'train_patient_ids': patient_ids[train_idx].tolist(),
                        'val_patient_ids': patient_ids[val_idx].tolist(),
                    }, f, indent=2)
            fold_metrics.append(_load_skipped_fold_metrics(fold_idx, fold_model_path))
            continue

        train_pids = set(patient_ids[train_idx].tolist())
        val_pids = set(patient_ids[val_idx].tolist())

        try:
            fold_result = _train_single_fold(
                cfg, fold_idx, train_pids, val_pids, device,
                cv_output_dir, cv_cfg, verbose
            )
        except Exception as e:
            print(f"  [ERROR] Fold {fold_idx} failed: {e}")
            import traceback; traceback.print_exc()
            fold_result = {'fold': fold_idx, 'status': 'failed', 'error': str(e)}

        fold_metrics.append(fold_result)

    # Save internal CV metrics
    _save_cv_internal_summary(fold_metrics, K, cv_output_dir, verbose)

    return {'fold_metrics': fold_metrics, 'cv_output_dir': cv_output_dir, 'n_folds': K}


def _load_skipped_fold_metrics(fold_idx, fold_model_path):
    """Extract metrics from an already-trained fold's checkpoint and history."""
    best_epoch = -1
    best_score = float('nan')
    val_c_weighted = float('nan')
    val_auc_1y_avg = float('nan')

    try:
        ckpt = torch.load(fold_model_path, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict):
            best_epoch = ckpt.get('epoch', -1)
            metrics = ckpt.get('metrics', {})
            if isinstance(metrics, dict):
                best_score = metrics.get('c_index', float('nan'))
                val_c_weighted = metrics.get('val_c_weighted', float('nan'))
                val_auc_1y_avg = metrics.get('val_auc_1y_avg_landmarks', float('nan'))
            if np.isnan(best_score):
                best_score = ckpt.get('best_score', float('nan'))
    except Exception:
        pass

    hist_dir = os.path.dirname(fold_model_path)
    for candidate in [
        os.path.join(hist_dir, 'training_history.json'),
        os.path.join(hist_dir, '..', 'training_history', 'training_history.json'),
    ]:
        if not os.path.exists(candidate):
            continue
        try:
            with open(candidate) as f:
                hist = json.load(f)

            def _best_from_series(series):
                if not series:
                    return -1, float('nan')
                if isinstance(series[0], (list, tuple)) and len(series[0]) == 2:
                    vals = [v for _, v in series]
                else:
                    vals = series
                valid = [(i, v) for i, v in enumerate(vals) if v is not None and not np.isnan(v)]
                if not valid:
                    return -1, float('nan')
                idx, val = max(valid, key=lambda x: x[1])
                return idx, float(val)

            if best_epoch == -1 or np.isnan(best_score):
                for key in ['val_auc_1y_avg_landmarks', 'val_c_weighted']:
                    if key in hist and hist[key]:
                        ep, sc = _best_from_series(hist[key])
                        if ep >= 0:
                            best_epoch, best_score = ep, sc
                            break

            if np.isnan(val_c_weighted) and 'val_c_weighted' in hist:
                _, val_c_weighted = _best_from_series(hist['val_c_weighted'])
            if np.isnan(val_auc_1y_avg) and 'val_auc_1y_avg_landmarks' in hist:
                _, val_auc_1y_avg = _best_from_series(hist['val_auc_1y_avg_landmarks'])
            break
        except Exception:
            pass

    return {
        'fold': fold_idx, 'status': 'ok',
        'skipped': True, 'model_path': fold_model_path,
        'best_epoch': best_epoch, 'best_score': best_score,
        'val_c_weighted': val_c_weighted,
        'val_auc_1y_avg_landmarks': val_auc_1y_avg,
    }


# =====================================================================
# Phase 2: Evaluate all fold models on held-out val
# =====================================================================

def evaluate_cv_folds_on_val(
    cfg,
    device: str = 'cuda',
    cv_dir: Optional[str] = None,
    n_folds: int = 5,
    n_bootstrap: int = 50,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load each fold's best model and evaluate on the ORIGINAL val split.

    This is the key step: fold-internal metrics only measure generalization
    within the training data; evaluating on held-out val gives the honest estimate.

    Returns:
        Dict with:
        - per_fold: List[Dict] with per-fold val metrics
        - mean_metrics / std_metrics: aggregated across folds
        - summary_df: DataFrame for display
        - best_fold_idx: fold with highest val metric
    """
    from .model import create_model
    from .utils import (load_normalization_stats, smart_load_state_dict,
                        compute_c_index, compute_auc_with_diagnostics, fit_censoring_km)
    from .dataset import DynamicSurvivalDataset

    if cv_dir is None:
        cv_dir = os.path.join(cfg.OUTPUT_DIR, 'cv')

    if verbose:
        print("\n" + "=" * 80)
        print(f"  PHASE 2: EVALUATE {n_folds} FOLD MODELS ON HELD-OUT VAL")
        print("=" * 80)

    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')
    per_fold = []

    for fold_idx in range(n_folds):
        fold_dir = os.path.join(cv_dir, f'fold_{fold_idx}')

        if not os.path.isdir(fold_dir):
            print(f"  [SKIP] fold_{fold_idx}: directory not found")
            per_fold.append({'fold': fold_idx, 'status': 'missing'})
            continue

        if verbose:
            print(f"\n--- Fold {fold_idx} ---")

        try:
            # Set up fold config (points to fold's artifacts)
            fold_cfg = cfg.clone()
            _set_fold_dirs(fold_cfg, fold_dir)

            # Load fold model
            model = create_model(fold_cfg)
            ckpt_path = fold_cfg.get_best_model_path()
            if not os.path.exists(ckpt_path):
                # Fallback: search both 'checkpoints' and 'checkpoint'
                found = _find_model(fold_dir)
                if found:
                    ckpt_path = found

            if not os.path.exists(ckpt_path):
                print(f"  [SKIP] fold_{fold_idx}: no model at {ckpt_path}")
                per_fold.append({'fold': fold_idx, 'status': 'no_model'})
                continue

            ckpt = torch.load(ckpt_path, map_location=device_obj, weights_only=False)
            state = ckpt.get('model_state_dict', ckpt)
            smart_load_state_dict(model, state, strict=False, verbose=False)
            model = model.to(device_obj)
            model.eval()

            # Load fold norm stats
            try:
                lab_stats, age_scaler = load_normalization_stats(fold_cfg)
            except FileNotFoundError:
                lab_stats, age_scaler = load_normalization_stats(cfg)

            # Evaluate on ORIGINAL val set at each primary landmark
            fold_result = _evaluate_fold_on_val(
                cfg, fold_cfg, model, lab_stats, age_scaler,
                device_obj, n_bootstrap, verbose
            )
            fold_result['fold'] = fold_idx
            fold_result['status'] = 'ok'
            fold_result['model_path'] = ckpt_path

            per_fold.append(fold_result)

            if verbose:
                auc = fold_result.get('val_auc_1y_avg', np.nan)
                auc2 = fold_result.get('val_auc_2y_avg', np.nan)
                cidx = fold_result.get('val_c_avg', np.nan)
                auc2_str = f", val_auc_2y_avg={auc2:.4f}" if not np.isnan(auc2) else ""
                print(f"  Fold {fold_idx}: val_auc_1y_avg={auc:.4f}{auc2_str}, val_c_avg={cidx:.4f}")

        except Exception as e:
            print(f"  [ERROR] Fold {fold_idx}: {e}")
            import traceback; traceback.print_exc()
            per_fold.append({'fold': fold_idx, 'status': 'error', 'error': str(e)})

    # Aggregate
    ok_folds = [r for r in per_fold if r.get('status') == 'ok']
    if not ok_folds:
        return {'per_fold': per_fold, 'status': 'all_failed'}

    metric_keys = ['val_auc_1y_avg', 'val_c_avg', 'val_auc_2y_avg',
                   'val_auc_1y_t6', 'val_auc_1y_t12', 'val_auc_1y_t18',
                   'val_auc_2y_t6', 'val_auc_2y_t12', 'val_auc_2y_t18',
                   'val_c_t6', 'val_c_t12', 'val_c_t18']
    mean_m, std_m = {}, {}
    for k in metric_keys:
        vals = [r[k] for r in ok_folds if k in r and not np.isnan(r.get(k, np.nan))]
        if vals:
            mean_m[k] = float(np.mean(vals))
            std_m[k] = float(np.std(vals))

    # Best fold (by val_auc_1y_avg)
    best_fold_idx = max(ok_folds, key=lambda r: r.get('val_auc_1y_avg', -1))['fold']

    # Summary DataFrame
    rows = []
    for r in per_fold:
        rows.append({
            'fold': r.get('fold', -1),
            'status': r.get('status', '?'),
            'val_auc_1y_avg': r.get('val_auc_1y_avg', np.nan),
            'val_auc_2y_avg': r.get('val_auc_2y_avg', np.nan),
            'val_c_avg': r.get('val_c_avg', np.nan),
            **{f'auc1y_t{t}': r.get(f'val_auc_1y_t{t}', np.nan)
               for t in cfg.PRIMARY_LANDMARKS},
            **{f'auc2y_t{t}': r.get(f'val_auc_2y_t{t}', np.nan)
               for t in cfg.PRIMARY_LANDMARKS},
        })
    summary_df = pd.DataFrame(rows)

    # Add mean±std row
    mean_row = {'fold': 'mean', 'status': f'{len(ok_folds)}/{n_folds}'}
    std_row = {'fold': '±std', 'status': ''}
    for col in summary_df.columns:
        if col not in ['fold', 'status']:
            vals = summary_df[col].dropna().values
            if len(vals) > 0:
                mean_row[col] = np.mean(vals)
                std_row[col] = np.std(vals)
    summary_df = pd.concat([summary_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  VAL EVALUATION SUMMARY ({len(ok_folds)}/{n_folds} folds)")
        print(f"{'='*60}")
        print(summary_df.to_string(index=False))
        print(f"\n  Best fold: {best_fold_idx} "
              f"(val_auc_1y_avg={ok_folds[best_fold_idx]['val_auc_1y_avg']:.4f})")

    # Save
    summary_df.to_csv(os.path.join(cv_dir, 'cv_val_evaluation.csv'), index=False)
    with open(os.path.join(cv_dir, 'cv_val_results.json'), 'w') as f:
        json.dump({'mean': mean_m, 'std': std_m, 'best_fold': best_fold_idx,
                   'per_fold': [{k: v for k, v in r.items() if k != 'predictions'}
                                for r in per_fold]},
                  f, indent=2, default=str)

    return {
        'per_fold': per_fold, 'mean_metrics': mean_m, 'std_metrics': std_m,
        'summary_df': summary_df, 'best_fold_idx': best_fold_idx, 'status': 'ok',
    }


def _evaluate_fold_on_val(
    base_cfg, fold_cfg, model, lab_stats, age_scaler,
    device, n_bootstrap, verbose
) -> Dict[str, Any]:
    """Evaluate a fold model on the ORIGINAL val set at each primary landmark."""
    from .dataset import DynamicSurvivalDataset
    from .utils import compute_c_index, compute_auc_with_diagnostics, fit_censoring_km

    result = {}
    auc_list, c_list, auc_2y_list = [], [], []
    all_predictions = []  # for ensemble later

    for t_month in base_cfg.PRIMARY_LANDMARKS:
        try:
            val_ds = DynamicSurvivalDataset(
                base_cfg, split='val', fixed_t_month=int(t_month),
                lab_stats=lab_stats, age_scaler=age_scaler,
            )
        except Exception:
            continue

        if len(val_ds) < 10:
            continue

        loader = DataLoader(val_ds, batch_size=base_cfg.BATCH_SIZE, shuffle=False, num_workers=0)

        risks, times, events, pids = [], [], [], []
        is_discrete = base_cfg.is_discrete_head()

        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                output = model(batch)

                if is_discrete and 'risk_1y' in output:
                    risk = output['risk_1y'].squeeze().cpu().numpy()
                else:
                    risk = output['risk_score'].squeeze().cpu().numpy()

                if risk.ndim == 0:
                    risk = np.array([risk])

                risks.extend(risk.tolist())
                times.extend(batch['os_days'].cpu().numpy().tolist())
                events.extend(batch['os_status'].cpu().numpy().tolist())
                if 'patient_id' in batch:
                    pids.extend(batch['patient_id'])

        risk_arr = np.array(risks)
        time_arr = np.array(times)
        event_arr = np.array(events)

        # C-index
        c_idx = compute_c_index(risk_arr, time_arr, event_arr)
        result[f'val_c_t{t_month}'] = float(c_idx)
        if not np.isnan(c_idx):
            c_list.append(c_idx)

        # AUC@1y (IPCW)
        horizon = 365
        n_cases = int(((time_arr <= horizon) & (event_arr == 1)).sum())
        n_controls = int((time_arr > horizon).sum())

        if n_cases >= 5 and n_controls >= 5:
            try:
                censor_km = fit_censoring_km(time_arr, event_arr)
                auc, _ = compute_auc_with_diagnostics(
                    risk_arr, time_arr, event_arr, horizon, censor_km,
                    min_cases=5, min_controls=5,
                )
                result[f'val_auc_1y_t{t_month}'] = float(auc)
                if not np.isnan(auc):
                    auc_list.append(auc)
            except Exception:
                result[f'val_auc_1y_t{t_month}'] = np.nan
        else:
            result[f'val_auc_1y_t{t_month}'] = np.nan

        result[f'val_n_t{t_month}'] = len(risk_arr)

        horizon_2y = 730
        n_cases_2y = int(((time_arr <= horizon_2y) & (event_arr == 1)).sum())
        n_controls_2y = int((time_arr > horizon_2y).sum())

        if n_cases_2y >= 5 and n_controls_2y >= 5:
            try:
                censor_km_2y = fit_censoring_km(time_arr, event_arr)
                auc_2y, _ = compute_auc_with_diagnostics(
                    risk_arr, time_arr, event_arr, horizon_2y, censor_km_2y,
                    min_cases=5, min_controls=5,
                )
                result[f'val_auc_2y_t{t_month}'] = float(auc_2y)
                if not np.isnan(auc_2y):
                    auc_2y_list.append(auc_2y)
            except Exception:
                result[f'val_auc_2y_t{t_month}'] = np.nan
        else:
            result[f'val_auc_2y_t{t_month}'] = np.nan

        # Store predictions for ensemble
        all_predictions.append({
            't_month': t_month,
            'risk': risk_arr, 'time': time_arr, 'event': event_arr,
            'pids': pids if pids else None,
        })

    result['val_auc_1y_avg'] = float(np.mean(auc_list)) if auc_list else np.nan
    result['val_c_avg'] = float(np.mean(c_list)) if c_list else np.nan
    result['val_auc_2y_avg'] = float(np.mean(auc_2y_list)) if auc_2y_list else np.nan
    result['predictions'] = all_predictions

    return result


# =====================================================================
# Phase 3: Select best fold or ensemble → promote to main paths
# =====================================================================

def select_or_ensemble(
    cfg,
    val_results: Dict[str, Any],
    method: str = 'best',
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Select final model from CV folds.

    Args:
        cfg: base config
        val_results: output from evaluate_cv_folds_on_val()
        method: 'best' (single best fold) or 'ensemble' (average predictions)

    Returns:
        Dict with selected model info, and promotes artifacts to main paths.
    """
    cv_dir = os.path.join(cfg.OUTPUT_DIR, 'cv')
    per_fold = val_results['per_fold']
    ok_folds = [r for r in per_fold if r.get('status') == 'ok']

    if not ok_folds:
        raise ValueError("No successful folds to select from")

    if method == 'best':
        best = max(ok_folds, key=lambda r: r.get('val_auc_1y_avg', -1))
        best_idx = best['fold']

        if verbose:
            auc2_str = ""
            if not np.isnan(best.get('val_auc_2y_avg', np.nan)):
                auc2_str = f", val_auc_2y_avg={best['val_auc_2y_avg']:.4f}"
            print(f"\n[SELECT] Best fold: {best_idx} "
                  f"(val_auc_1y_avg={best['val_auc_1y_avg']:.4f}{auc2_str})")

        _promote_fold_to_main(cfg, cv_dir, best_idx, verbose)

        return {
            'method': 'best', 'selected_fold': best_idx,
            'best_fold_idx': best_idx,
            'val_auc_1y_avg': best['val_auc_1y_avg'],
            'val_auc_2y_avg': best.get('val_auc_2y_avg', np.nan),
            'val_c_avg': best['val_c_avg'],
            'model_path': best.get('model_path', ''),
        }

    elif method == 'ensemble':
        # Average predictions across folds per t_month
        if verbose:
            print(f"\n[ENSEMBLE] Averaging {len(ok_folds)} fold predictions")

        ensemble_result = _ensemble_predictions(cfg, ok_folds, verbose)

        # Still need a single model for downstream pipeline (use best fold's)
        best_idx = max(ok_folds, key=lambda r: r.get('val_auc_1y_avg', -1))['fold']
        _promote_fold_to_main(cfg, cv_dir, best_idx, verbose)

        return {
            'method': 'ensemble', 'n_folds': len(ok_folds),
            'base_fold': best_idx,
            **ensemble_result,
        }

    else:
        raise ValueError(f"Unknown method: {method}. Use 'best' or 'ensemble'.")


def _ensemble_predictions(cfg, ok_folds, verbose) -> Dict[str, Any]:
    """Average risk predictions across folds, recompute metrics."""
    from .utils import compute_c_index, compute_auc_with_diagnostics, fit_censoring_km

    # Group predictions by t_month
    t_months = set()
    for r in ok_folds:
        for pred in r.get('predictions', []):
            t_months.add(pred['t_month'])

    auc_list, c_list = [], []
    result = {}

    for t in sorted(t_months):
        # Collect risk arrays from each fold for this t
        fold_risks = []
        ref_time, ref_event = None, None

        for r in ok_folds:
            for pred in r.get('predictions', []):
                if pred['t_month'] == t:
                    fold_risks.append(pred['risk'])
                    if ref_time is None:
                        ref_time = pred['time']
                        ref_event = pred['event']

        if not fold_risks or ref_time is None:
            continue

        # Ensure same length (same val patients)
        min_len = min(len(r) for r in fold_risks)
        ensemble_risk = np.mean([r[:min_len] for r in fold_risks], axis=0)
        time_arr = ref_time[:min_len]
        event_arr = ref_event[:min_len]

        # C-index
        c = compute_c_index(ensemble_risk, time_arr, event_arr)
        result[f'ens_c_t{t}'] = float(c)
        if not np.isnan(c):
            c_list.append(c)

        # AUC@1y
        n_cases = int(((time_arr <= 365) & (event_arr == 1)).sum())
        n_controls = int((time_arr > 365).sum())

        if n_cases >= 5 and n_controls >= 5:
            try:
                censor_km = fit_censoring_km(time_arr, event_arr)
                auc, _ = compute_auc_with_diagnostics(
                    ensemble_risk, time_arr, event_arr, 365, censor_km,
                )
                result[f'ens_auc_1y_t{t}'] = float(auc)
                if not np.isnan(auc):
                    auc_list.append(auc)
            except Exception:
                pass

    result['ens_auc_1y_avg'] = float(np.mean(auc_list)) if auc_list else np.nan
    result['ens_c_avg'] = float(np.mean(c_list)) if c_list else np.nan

    if verbose:
        print(f"  Ensemble val_auc_1y_avg: {result['ens_auc_1y_avg']:.4f}")
        print(f"  Ensemble val_c_avg: {result['ens_c_avg']:.4f}")

    return result


# =====================================================================
# Artifact promotion: copy best fold → main paths
# =====================================================================

def _promote_fold_to_main(cfg, cv_dir, fold_idx, verbose=True):
    """Copy fold's model, norm, breslow, thresholds to main config paths."""
    fold_dir = os.path.join(cv_dir, f'fold_{fold_idx}')

    if verbose:
        print(f"  Promoting fold {fold_idx} artifacts to main paths...")

    # 1) Model checkpoint
    fold_model = _find_model(fold_dir)
    main_model = cfg.get_best_model_path()
    if fold_model:
        os.makedirs(os.path.dirname(main_model), exist_ok=True)
        shutil.copy2(fold_model, main_model)
        if verbose:
            print(f"    Model → {main_model}")

    # 2) Training history (broad search: check known subdirs then glob)
    fold_hist = None
    for ckpt_sub in ['training_history', 'checkpoints', 'checkpoint']:
        candidate = os.path.join(fold_dir, ckpt_sub, 'training_history.json')
        if os.path.exists(candidate):
            fold_hist = candidate
            break
    if fold_hist is None:
        import glob as _glob
        candidates = _glob.glob(os.path.join(fold_dir, '**', 'training_history.json'), recursive=True)
        if candidates:
            fold_hist = candidates[0]
    if fold_hist:
        dest_dirs = [
            cfg.CHECKPOINT_DIR,
            getattr(cfg, 'TRAINING_HISTORY_DIR',
                    os.path.join(cfg.OUTPUT_DIR, 'training_history')),
        ]
        for dest_dir in dest_dirs:
            os.makedirs(dest_dir, exist_ok=True)
            main_hist = os.path.join(dest_dir, 'training_history.json')
            shutil.copy2(fold_hist, main_hist)
        if verbose:
            print(f"    Training history → {dest_dirs[-1]}")
    else:
        if verbose:
            print(f"    Training history: not found in fold {fold_idx}")

    # 3) Normalization stats
    for norm_sub in ['norm']:
        _copy_dir_contents(os.path.join(fold_dir, norm_sub),
                           getattr(cfg, 'NORM_DIR', os.path.join(cfg.OUTPUT_DIR, 'norm')),
                           verbose, "Norm stats")

    # 4) Breslow / risk artifacts
    for risk_sub in ['risk']:
        _copy_dir_contents(os.path.join(fold_dir, risk_sub),
                           getattr(cfg, 'RISK_DIR', os.path.join(cfg.OUTPUT_DIR, 'risk')),
                           verbose, "Breslow/Risk")

    # 5) Thresholds
    for fname in ['optimal_thresholds.json', 'risk_stratifier.pkl',
                   'thresholds_unified.json']:
        for subdir in ['risk', 'results', 'result']:
            src = os.path.join(fold_dir, subdir, fname)
            if os.path.exists(src):
                dst = os.path.join(getattr(cfg, 'RISK_DIR', cfg.RESULTS_DIR), fname)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                dst2 = os.path.join(cfg.RESULTS_DIR, fname)
                os.makedirs(os.path.dirname(dst2), exist_ok=True)
                shutil.copy2(src, dst2)
                break


def _find_model(fold_dir):
    """Find best model checkpoint in fold directory (handles both old/new dir names)."""
    for ckpt_dir in ['checkpoints', 'checkpoint']:
        for fname in ['best_model.pt', 'best_model.pth', 'checkpoint_best.pt']:
            p = os.path.join(fold_dir, ckpt_dir, fname)
            if os.path.exists(p):
                return p
    return None


def _copy_dir_contents(src_dir, dst_dir, verbose=True, label=""):
    if os.path.isdir(src_dir):
        os.makedirs(dst_dir, exist_ok=True)
        for fname in os.listdir(src_dir):
            src = os.path.join(src_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(dst_dir, fname))
        if verbose and label:
            print(f"    {label} → {dst_dir}")


# =====================================================================
# Phase 1 helpers
# =====================================================================

def _train_single_fold(
    base_cfg, fold_idx: int,
    train_pids: set, val_pids: set,
    device: str, cv_output_dir: str,
    cv_cfg, verbose: bool,
) -> Dict[str, Any]:
    """Train a single CV fold."""
    from .dataset import PatientSurvivalDataset
    from .train import PatientLevelTrainer, create_multi_t_val_loaders, apply_small_dataset_overrides
    from .model import create_model

    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')

    fold_cfg = base_cfg.clone()
    fold_dir = os.path.join(cv_output_dir, f'fold_{fold_idx}')
    _set_fold_dirs(fold_cfg, fold_dir)
    fold_cfg.create_training_dirs()

    # Per-fold limits
    if cv_cfg:
        if getattr(cv_cfg, 'PER_FOLD_MAX_EPOCHS', 0) > 0:
            fold_cfg.NUM_EPOCHS = cv_cfg.PER_FOLD_MAX_EPOCHS
        if getattr(cv_cfg, 'PER_FOLD_PATIENCE', 0) > 0:
            fold_cfg.EARLY_STOPPING.PATIENCE = cv_cfg.PER_FOLD_PATIENCE
        if getattr(cv_cfg, 'PER_FOLD_MIN_EPOCH', 0) > 0:
            fold_cfg.EARLY_STOPPING.MIN_EPOCH = cv_cfg.PER_FOLD_MIN_EPOCH

    train_dataset = PatientSurvivalDataset(
        fold_cfg, split='train', patient_subset=train_pids
    )
    n_fold_patients = len(train_pids)
    if not getattr(fold_cfg, '_small_overrides_applied', False):
        if n_fold_patients < 1000 and getattr(fold_cfg, 'AUTO_TUNE_SMALL_DATASET', True):
            if verbose:
                print(f"  [AUTO-TUNE] Applying small dataset overrides (n={n_fold_patients})")
            apply_small_dataset_overrides(fold_cfg, n_fold_patients)
            fold_cfg._small_overrides_applied = True

    if cv_cfg:
        fixed_epochs = getattr(cv_cfg, 'PER_FOLD_FIXED_EPOCHS', 0)
        fixed_last = getattr(cv_cfg, 'PER_FOLD_FIXED_EPOCHS_LAST_FOLD', -1)
        if fixed_epochs > 0 and fold_idx <= fixed_last:
            fold_cfg.NUM_EPOCHS = fixed_epochs
            fold_cfg.EARLY_STOPPING.PATIENCE = fixed_epochs + 100
            fold_cfg.EARLY_STOPPING.MIN_EPOCH = fixed_epochs + 100

    # Save per-fold split for traceability
    fold_split_path = os.path.join(fold_dir, 'fold_split.json')
    with open(fold_split_path, 'w') as f:
        json.dump({
            'fold': fold_idx,
            'n_train': len(train_pids),
            'n_val': len(val_pids),
            'train_patient_ids': sorted(train_pids),
            'val_patient_ids': sorted(val_pids),
        }, f, indent=2)

    val_loaders = create_multi_t_val_loaders(
        fold_cfg, train_dataset, patient_subset=val_pids
    )

    model = create_model(fold_cfg)
    if fold_cfg.IMAGE_ENCODER in ['resnet18', 'resnet34', 'resnet50']:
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
        'fold': fold_idx, 'status': 'ok',
        'best_epoch': train_results['best_epoch'],
        'best_score': float(train_results['best_score']),
        'model_path': fold_cfg.get_best_model_path(),
        'n_train': len(train_pids), 'n_val': len(val_pids),
    }
    for key in ['val_c_weighted', 'val_auc_1y_avg_landmarks', 'train_c_index']:
        if key in train_results:
            fold_result[key] = float(train_results[key])

    if verbose:
        print(f"  Fold {fold_idx}: best_epoch={fold_result['best_epoch']}, "
              f"ES={fold_result['best_score']:.4f}")

    return fold_result


def _set_fold_dirs(cfg, fold_dir: str):
    """Set output directories for a CV fold.

    Only maps directories that fold training or fold evaluation actually use.
    Avoids creating empty subdirectories (plots, explain, km, etc.).
    """
    cfg.OUTPUT_DIR = fold_dir
    dir_map = {
        'CHECKPOINT_DIR': 'checkpoints',
        'NORM_DIR': 'norm',
        'RISK_DIR': 'risk',
        'TRAINING_HISTORY_DIR': 'training_history',
    }
    for attr, subdir in dir_map.items():
        if hasattr(cfg, attr):
            setattr(cfg, attr, os.path.join(fold_dir, subdir))


def _save_cv_internal_summary(fold_metrics, K, cv_output_dir, verbose):
    """Save internal CV metrics (fold-val, NOT held-out val)."""
    ok_folds = [m for m in fold_metrics if m.get('status') == 'ok']
    n_ok = len(ok_folds)

    if n_ok == 0:
        return

    numeric_keys = set()
    for m in ok_folds:
        numeric_keys.update(k for k, v in m.items()
                            if isinstance(v, (int, float)) and not np.isnan(v))

    mean_m, std_m = {}, {}
    for key in sorted(numeric_keys):
        vals = [m[key] for m in ok_folds
                if key in m and isinstance(m.get(key), (int, float))
                and not np.isnan(m.get(key, np.nan))]
        if vals:
            mean_m[key] = float(np.mean(vals))
            std_m[key] = float(np.std(vals))

    summary_df = pd.DataFrame([{
        'fold': m.get('fold', -1), 'status': m.get('status', '?'),
        'best_epoch': m.get('best_epoch', -1),
        'c_index': m.get('val_c_weighted', np.nan),
        'auc1y_avg': m.get('val_auc_1y_avg_landmarks', np.nan),
    } for m in fold_metrics])

    if verbose:
        print(f"\n{'='*60}\n  CV INTERNAL SUMMARY ({n_ok}/{K} folds)\n{'='*60}")
        for key in ['val_c_weighted', 'val_auc_1y_avg_landmarks']:
            if key in mean_m:
                print(f"  {key}: {mean_m[key]:.4f} ± {std_m[key]:.4f}")
        print(summary_df.to_string(index=False))

    summary_df.to_csv(os.path.join(cv_output_dir, 'cv_internal_summary.csv'), index=False)
    with open(os.path.join(cv_output_dir, 'cv_internal_results.json'), 'w') as f:
        json.dump({'mean': mean_m, 'std': std_m, 'n_ok': n_ok}, f, indent=2, default=str)
