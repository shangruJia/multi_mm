# -*- coding: utf-8 -*-
"""
Main Pipeline

End-to-end training and evaluation workflow.
"""

import os
import argparse
import json
from typing import Dict, Any

import torch

from .config import Config, get_dynamic_config


def write_manifest(cfg: Config, steps_completed: list = None) -> str:
    """
    Write artifact manifest to OUTPUT_DIR/manifest.json.

    Lists all expected artifacts with existence checks and file sizes.
    Fails fast if critical artifacts are missing.
    """
    import os
    from datetime import datetime

    manifest_path = cfg.get_manifest_path()

    # Define all expected artifacts
    artifacts = {
        'model': cfg.get_best_model_path(),
        'normalization_stats': cfg.get_normalization_stats_path(),
        'predictions_train': cfg.get_predictions_path('train'),
        'predictions_val': cfg.get_predictions_path('val'),
        'evaluation_summary': cfg.get_evaluation_summary_path(),
        'thresholds_unified': cfg.get_unified_thresholds_path(),
        'thresholds_optimal': cfg.get_optimal_thresholds_path(),
    }

    # Add Breslow artifacts only for Cox head
    if cfg.is_cox_head():
        for t in cfg.PRIMARY_LANDMARKS:
            artifacts[f'breslow_t{t}'] = cfg.get_breslow_path(t_month=t)

    # Check each artifact
    artifact_info = {}
    missing_critical = []
    critical_keys = {
        'model', 'normalization_stats', 'predictions_val',
        'evaluation_summary', 'thresholds_optimal',
    }

    for name, path_val in artifacts.items():
        exists = os.path.exists(path_val)
        info = {
            'path': path_val,
            'exists': exists,
        }
        if exists:
            info['size_bytes'] = os.path.getsize(path_val)
        artifact_info[name] = info

        if name in critical_keys and not exists:
            missing_critical.append(name)

    manifest = {
        'schema_version': '1.0',
        'created_at': datetime.now().isoformat(),
        'survival_head_type': cfg.SURVIVAL_HEAD_TYPE,
        'primary_landmarks': cfg.PRIMARY_LANDMARKS,
        'max_t_months': cfg.MAX_T_MONTHS,
        'steps_completed': steps_completed or [],
        'artifacts': artifact_info,
        'all_critical_present': len(missing_critical) == 0,
        'missing_critical': missing_critical,
    }

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"\nManifest written to: {manifest_path}")
    if missing_critical:
        print(f"  [WARNING] Missing critical artifacts: {missing_critical}")
        raise FileNotFoundError(
            f"Critical artifacts missing after pipeline completion: {missing_critical}. "
            f"Check manifest at {manifest_path} for details."
        )
    else:
        print(f"  All critical artifacts present.")

    return manifest_path


def run_training(cfg: Config, force_train: bool = False) -> Dict[str, Any]:
    """
    Step 1: Train the model.

    If force_train is False and a best model checkpoint already exists,
    training is skipped and a stub result is returned. Set force_train=True
    (or cfg.FORCE_TRAIN=True) to retrain unconditionally.
    """
    print("\n" + "=" * 80)
    print("STEP 1: TRAINING")
    print("=" * 80)

    _force = force_train or getattr(cfg, 'FORCE_TRAIN', False)
    model_path = cfg.get_best_model_path()
    if not _force and os.path.exists(model_path):
        print(f"  [SKIP] Best model already exists: {model_path}")
        print("  Set force_train=True or cfg.FORCE_TRAIN=True to retrain.")
        return {
            'best_epoch': -1,
            'best_score': float('nan'),
            'skipped': True,
            'model_path': model_path,
        }

    # Show training mode
    if cfg.is_patient_level_training():
        _K = cfg.PATIENT_LEVEL_TRAINING.PATIENT_PASSES_PER_EPOCH
        print(f"Mode: PATIENT-LEVEL")
        print(f"  - Each patient contributes {_K} (patient, t) pair(s) per epoch")
        print(f"  - T assignment strategy: {cfg.PATIENT_LEVEL_TRAINING.T_ASSIGNMENT_STRATEGY}")
        print(f"  - Patient passes per epoch: {_K}")
    else:
        print(f"Mode: PAIR-LEVEL")
        print(f"  - Multiple (patient, t) pairs per patient per epoch")

    from .train import train_dynamic_model
    return train_dynamic_model(cfg, auto_tune_small=getattr(cfg, 'AUTO_TUNE_SMALL_DATASET', True))


def run_predictions(cfg: Config, split: str = 'train', device: str = 'cuda') -> None:
    """
 Generate predictions for a given split and save to contract path.

 This step is required before computing optimal thresholds (which need
 train-split predictions).
 """
    print("\n" + "=" * 80)
    print(f"PREDICTIONS: Generating for split='{split}'")
    print("=" * 80)

    from .predict import SurvivalPredictor
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats
    from torch.utils.data import DataLoader
    import pandas as pd

    if cfg.is_discrete_head():
        print(f"  Head type: discrete (survival from surv_curve, no Breslow)")

    model_path = cfg.get_best_model_path()
    if not os.path.exists(model_path):
        print(f"[WARNING] Model not found: {model_path}. Skipping predictions.")
        return

    lab_stats, age_scaler = load_normalization_stats(cfg)
    predictor = SurvivalPredictor.from_checkpoint(cfg, model_path, device=device)

    all_rows = []
    for t in cfg.PRIMARY_LANDMARKS:
        dataset = DynamicSurvivalDataset(
            cfg, split=split, fixed_t_month=t,
            lab_stats=lab_stats, age_scaler=age_scaler
        )
        if len(dataset) == 0:
            print(f"  t={t}m: No data for split='{split}', skipping")
            continue

        loader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)
        results = predictor.predict_batch(loader)

        for r in results:
            # For Cox head: risk_score = log_hazard (valid float).
            # For discrete head: log_hazard = NaN (not meaningful),
            #   so use rank_score (= 1 - S(last_bin)) as the generic risk.
            import math
            _lh = getattr(r, 'log_hazard', None)
            if _lh is not None and not (isinstance(_lh, float) and math.isnan(_lh)):
                _risk_score = _lh
            else:
                _risk_score = getattr(r, 'rank_score', None)

            row = {
                'patient_id': getattr(r, 'patient_id', ''),
                't_month': t,
                'risk_score': _risk_score,
                'rank_score': getattr(r, 'rank_score', None),
                'risk_1y': getattr(r, 'risk_1y', None),
                'risk_2y': getattr(r, 'risk_2y', None),
                'surv_prob_1y': getattr(r, 'survival_1y', None),
                'surv_prob_2y': getattr(r, 'survival_2y', None),
                'os_days': getattr(r, 'os_days', None),
                'os_status': getattr(r, 'os_status', None),
            }
            all_rows.append(row)

        print(f"  t={t}m: {len(results)} predictions")

    if all_rows:
        df = pd.DataFrame(all_rows)
        out_path = cfg.get_predictions_path(split)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"  Saved: {out_path} ({len(df)} rows)")
    else:
        print(f"  [WARNING] No predictions generated for split='{split}'")


def run_optimal_thresholds(cfg: Config) -> None:
    """
 Compute optimal thresholds from train predictions.

 Optimal (logrank-maximized) thresholds are the single source of truth
 for KM stratification at each landmark t.

 Requires: predictions_train.csv must exist (run run_predictions first).
 Produces: risk/thresholds_optimal.json
 """
    print("\n" + "=" * 80)
    print("OPTIMAL THRESHOLDS: Computing from train predictions")
    print("=" * 80)

    import pandas as pd
    from .risk import (ThresholdCalculator, save_thresholds,
                       validate_threshold_file)

    pred_path = cfg.get_predictions_path('train')
    if not os.path.exists(pred_path):
        raise FileNotFoundError(
            f"Train predictions not found: {pred_path}. "
            "Run run_predictions(cfg, split='train') first."
        )

    df = pd.read_csv(pred_path)
    print(f"  Loaded {len(df)} train predictions from {pred_path}")

    landmarks = list(cfg.PRIMARY_LANDMARKS)
    # risk_1y via Breslow is too compressed (nearly all values ~0.02-0.08) making
    # absolute thresholds fragile across train/val splits.
    # Discrete head → use risk_1y (native probability output).
    is_cox = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower() == 'cox'
    if is_cox:
        stratify_col = 'risk_score'
        score_type_label = 'risk_score'
        score_note = 'Threshold on risk_score (log_hazard) scale'
    else:
        stratify_col = 'risk_1y'
        score_type_label = 'risk_1y'
        score_note = 'Threshold on risk_1y scale'

    # Check column exists, fallback
    if stratify_col not in df.columns or df[stratify_col].isna().all():
        fallback = 'risk_1y' if stratify_col == 'risk_score' else 'risk_score'
        if fallback in df.columns and not df[fallback].isna().all():
            print(f"  [WARN] Column '{stratify_col}' missing/NaN, falling back to '{fallback}'")
            stratify_col = fallback
            score_type_label = fallback

    print(f"  Stratification column: {stratify_col} (head={cfg.SURVIVAL_HEAD_TYPE})")
    print(f"  {stratify_col} range: [{df[stratify_col].min():.4f}, {df[stratify_col].max():.4f}]")

    # --- Optimal thresholds (logrank) ---
    calculator = ThresholdCalculator(cfg=cfg, method='optimal')

    try:
        calculator.fit(
            predictions=df,
            t_landmarks=landmarks,
            risk_key=stratify_col,
            time_key='os_days',
            event_key='os_status',
        )
    except Exception as e:
        raise RuntimeError(
            f"ThresholdCalculator.fit() failed: {e}. "
            f"Check train predictions at {pred_path}."
        ) from e

    if not calculator.is_fitted or not calculator.thresholds:
        raise RuntimeError(
            "No optimal thresholds computed. "
            "Check train predictions contain sufficient events per landmark."
        )

    thresholds_by_t = {t: info.threshold for t, info in calculator.thresholds.items()}
    out_path = cfg.get_optimal_thresholds_path()
    save_thresholds(
        path=out_path,
        thresholds_by_t=thresholds_by_t,
        method='optimal_logrank',
        meta={'fit_split': 'train', 'n': len(df),
              'score_type': score_type_label,
              'note': score_note},
    )

    validate_threshold_file(out_path, required_landmarks=landmarks)

    # Report group sizes for each landmark
    for t, info in calculator.thresholds.items():
        ratio = max(info.n_high, info.n_low) / max(min(info.n_high, info.n_low), 1)
        balance_flag = " [IMBALANCED]" if ratio > 3.0 else ""
        print(f"  t={t}m: n_high={info.n_high}, n_low={info.n_low}, "
              f"ratio={ratio:.1f}{balance_flag}")

    print(f"  Saved: {out_path}")

    # Also save as thresholds_unified.json for compatibility
    unified_path = cfg.get_unified_thresholds_path()
    import shutil
    shutil.copy2(out_path, unified_path)
    print(f"  Saved: {unified_path}")


def run_evaluation(cfg: Config, device: str = 'cuda') -> Dict[str, Any]:
    """Step 2: Evaluate the model (metrics only, no plots)."""
    print("\n" + "=" * 80)
    print("STEP 2: EVALUATION")
    print("=" * 80)
    from .evaluate import run_complete_evaluation
    compute_ci = getattr(cfg, 'COMPUTE_CI', False)
    return run_complete_evaluation(cfg, device, mode='dynamic', compute_ci=compute_ci,
                                   metrics_only=True)


def run_prediction_demo(cfg: Config, device: str = 'cuda') -> None:
    """Step 3: Run prediction demo (single example)."""
    print("\n" + "=" * 80)
    print("STEP 3: PREDICTION DEMO")
    print("=" * 80)

    from torch.utils.data import DataLoader
    from .predict import SurvivalPredictor
    from .dataset import DynamicSurvivalDataset
    from .utils import load_normalization_stats

    model_path = cfg.get_best_model_path()
    if not os.path.exists(model_path):
        print(f"Best model checkpoint not found: {model_path}")
        return

    lab_stats, age_scaler = load_normalization_stats(cfg)
    dataset = DynamicSurvivalDataset(
        cfg, split='val', fixed_t_month=cfg.MONITOR_T_MONTH,
        lab_stats=lab_stats, age_scaler=age_scaler
    )

    if len(dataset) == 0:
        print("No validation data available")
        return

    predictor = SurvivalPredictor.from_checkpoint(cfg, model_path, device=device)

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    result = predictor.predict_batch(loader)[0]


    import math as _math
    print("\n--- Prediction Demo Result ---")
    print(f"  Patient ID:   {result.patient_id}")
    print(f"  t_month:      {result.t_month}")
    print(f"  Head type:    {result.head_type}")
    _rs = getattr(result, 'rank_score', None)
    if _rs is not None:
        print(f"  Rank score:   {_rs:.4f}")
    _lh = getattr(result, 'log_hazard', None)
    if _lh is not None and not (isinstance(_lh, float) and _math.isnan(_lh)):
        print(f"  Log hazard:   {_lh:.4f}")
    if getattr(result, 'survival_1y', None) is not None:
        print(f"  Survival 1y:  {result.survival_1y:.4f}")
    if getattr(result, 'risk_1y', None) is not None:
        print(f"  Risk 1y:      {result.risk_1y:.4f}")
    if getattr(result, 'survival_2y', None) is not None:
        print(f"  Survival 2y:  {result.survival_2y:.4f}")
    if getattr(result, 'risk_2y', None) is not None:
        print(f"  Risk 2y:      {result.risk_2y:.4f}")
    if getattr(result, 'risk_label', None) is not None:
        print(f"  Risk group:   {result.risk_label}")
    if getattr(result, 'os_days', None) is not None:
        status_str = 'Event' if getattr(result, 'os_status', 0) == 1 else 'Censored'
        print(f"  Ground truth: {result.os_days:.0f} days ({status_str})")


def run_explainability(cfg: Config, device: str = 'cuda', n_samples: int = None) -> Dict[str, Any]:
    """Step 4: Run explainability analysis."""
    print("\n" + "=" * 80)
    print("STEP 4: EXPLAINABILITY")
    print("=" * 80)
    from .explain import run_explainability_analysis
    if n_samples is None:
        n_samples = getattr(cfg, 'EXPLAIN_N_SAMPLES', 200)
    explain_split = getattr(cfg, 'EXPLAIN_SPLIT', 'train')
    return run_explainability_analysis(cfg, device, n_samples=n_samples, split=explain_split)


def run_ablation(cfg: Config, device: str = 'cuda', mode: str = 'training') -> Dict[str, Any]:
    """Step 5: Run modality ablation study.

    Trains single-modality models (Image Only, Lab Only, Drug Only) using 5-fold CV.
    Full model results are loaded from evaluate step (not retrained).
    Evaluation is on held-out val split.
    """
    from .train import set_seed
    set_seed(cfg.RANDOM_SEED)

    print("\n" + "=" * 80)
    print("STEP 5: ABLATION (5-Fold CV Single-Modality)")
    print("=" * 80)
    from .analysis import run_modality_ablation
    return run_modality_ablation(cfg, mode='training', device=device)


def run_pathway(cfg: Config, tag: str = 'full') -> Dict[str, Any]:
    """Step 7: Run pathway enrichment analysis (A).

    Uses signed gene importance scores from explainability analysis
    to identify risk and protective pathways via ORA and GSEA.
    """
    from .train import set_seed
    set_seed(cfg.RANDOM_SEED)
    
    print("\n" + "=" * 80)
    print("STEP 7: PATHWAY ENRICHMENT ANALYSIS")
    print("=" * 80)

    from .analysis import run_pathway_analysis
    results = run_pathway_analysis(cfg, tag=tag)
    return results or {}


def run_benchmark(cfg: Config, device: str = 'cuda') -> Dict[str, Any]:
    from .train import set_seed
    set_seed(cfg.RANDOM_SEED)
    print("\n" + "=" * 80)
    print("STEP 6: BENCHMARK (t=12, Bootstrap 95% CI)")
    print("=" * 80)
    from .analysis import run_benchmark_cv
    return run_benchmark_cv(cfg, device=device)


def run_dynamic_baselines(cfg: Config, device: str = 'cuda') -> Dict[str, Any]:
    """Dynamic-survival baselines (Landmark Cox/RSF, Dynamic-DeepHit) scored on
    the same at-risk population and metric path as the proposed model."""
    from .train import set_seed
    set_seed(cfg.RANDOM_SEED)
    print("\n" + "=" * 80)
    print("DYNAMIC-SURVIVAL BASELINES (Landmark Cox/RSF, Dynamic-DeepHit)")
    print("=" * 80)
    from .baselines_dynamic import run_dynamic_baselines as _run
    from .dataset import create_datasets
    train_dataset, val_dataset = create_datasets(cfg, splits=('train', 'val'))
    df = _run(cfg, train_dataset, val_dataset, device=device)
    if df is not None and len(df) > 0:
        out = os.path.join(cfg.RESULTS_DIR, 'dynamic_baselines.csv')
        os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nDynamic baselines written to {out}")
    return {'dynamic_baselines': df}


def run_ph_diagnostics(cfg: Config, device: str = 'cuda') -> Dict[str, Any]:
    """Schoenfeld proportional-hazards diagnostics on the model risk score."""
    print("\n" + "=" * 80)
    print("PROPORTIONAL-HAZARDS DIAGNOSTICS (SCHOENFELD)")
    print("=" * 80)
    from .diagnostics import run_ph_diagnostics as _run_ph
    from .evaluate import evaluate_landmarks
    res = evaluate_landmarks(cfg, device=device, compute_ci=False,
                             export_predictions=True, verbose=False)
    predictions_by_t = res.get('predictions_by_t') if isinstance(res, dict) else None
    if not predictions_by_t:
        print("  [ph] no predictions available; run evaluation first.")
        return {}
    summary = _run_ph(cfg, predictions_by_t, verbose=True)
    return {'ph_test': summary}


def run_distillation(cfg: Config, device: str = 'cuda') -> Dict[str, Any]:
    """Train image-only student via knowledge distillation from teacher.

    Requires: Teacher model (best_model.pth) must exist.
    Produces: student_model.pth in checkpoint dir.
    """
    
    print("\n" + "=" * 80)
    print("STEP: KNOWLEDGE DISTILLATION (Teacher -> Image-Only Student)")
    print("=" * 80)

    model_path = cfg.get_best_model_path()
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Teacher model not found: {model_path}. Run training first."
        )

    student_path = cfg.get_student_model_path()
    if os.path.exists(student_path) and not getattr(cfg, 'FORCE_TRAIN', False):
        print(f"  [SKIP] Student model already exists: {student_path}")
        print("  Set cfg.FORCE_TRAIN=True to retrain.")
        return {'skipped': True, 'student_model_path': student_path}

    from .train import train_student_distillation
    return train_student_distillation(cfg, device=device)


def _refresh_gene_importance_with_pathways(cfg: Config):
    """Re-generate gene importance 4-panel incorporating pathway GSEA results.

    The pipeline runs explainability before pathway analysis, so the initial
    4-panel figure is generated without GSEA data. This function re-reads
    gene_importance.csv and pathway_results, then regenerates the plot.

    """
    import pandas as pd

    gene_imp_path = os.path.join(cfg.EXPLAIN_DIR, 'gene_importance.csv')
    # not PATHWAY_DIR/{tag}. Check both locations.
    pathway_dir_candidates = [
        os.path.join(getattr(cfg, 'RESULTS_DIR', ''), 'pathway_analysis', 'full'),
        os.path.join(cfg.PATHWAY_DIR, 'full'),
    ]
    pathway_xlsx = None
    for candidate_dir in pathway_dir_candidates:
        candidate = os.path.join(candidate_dir, 'pathway_results_full.xlsx')
        if os.path.exists(candidate):
            pathway_xlsx = candidate
            break

    if not os.path.exists(gene_imp_path):
        print("  [refresh_4panel] gene_importance.csv not found, skipping")
        return
    if pathway_xlsx is None:
        print("  [refresh_4panel] pathway_results_full.xlsx not found in any candidate dir, skipping")
        print(f"    Searched: {pathway_dir_candidates}")
        return

    print("  [refresh_4panel] Regenerating gene importance 4-panel with pathway data...")

    try:
        from .explain import replot_gene_importance_4panel
        replot_gene_importance_4panel(cfg, gsea_path=pathway_xlsx)
    except ImportError as e:
        print(f"  [refresh_4panel] Import error: {e}")
        # Fallback: try visualization module
        try:
            from .visualization import plot_gene_importance as viz_plot
            gene_df = pd.read_csv(gene_imp_path)
            xls = pd.ExcelFile(pathway_xlsx, engine='openpyxl')
            gsea_sheet = next((s for s in xls.sheet_names if s.startswith('GSEA_')), None)
            if gsea_sheet:
                gsea_df = pd.read_excel(pathway_xlsx, sheet_name=gsea_sheet)
                if 'Term' in gsea_df.columns:
                    gsea_df.index = gsea_df['Term'].astype(str)
            else:
                gsea_df = None
            out_path = os.path.join(cfg.EXPLAIN_DIR, 'plots', 'gene_importance_4panel.png')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            viz_plot(gene_df, gsea_results=gsea_df, output_path=out_path)
            print(f"  [refresh_4panel] Saved to {out_path}")
        except Exception as e2:
            print(f"  [refresh_4panel] Fallback also failed: {e2}")
    except Exception as e:
        print(f"  [refresh_4panel] Failed: {e}")
        import traceback; traceback.print_exc()


def run_full_pipeline(cfg: Config, device: str = 'cuda',
                      skip_training: bool = False,
                      skip_benchmark: bool = False,
                      force_train: bool = False) -> Dict[str, Any]:
    """Run complete pipeline.

    Args:
        cfg: Configuration object.
        device: Compute device.
        skip_training: Skip training step entirely.
        skip_benchmark: Skip benchmark comparison.
        force_train: If False and model exists, skip training.
    """
    results = {}

    print("\n" + "=" * 80)
    print("FULL PIPELINE EXECUTION")
    print("=" * 80)

    # Data-ready check (fail-fast)
    if not os.path.exists(cfg.TRAIN_DATA_PATH):
        raise FileNotFoundError(
            f"Training data not found: {cfg.TRAIN_DATA_PATH}\n"
            f"Run preprocessing first: python -m mmrf.preprocess --data_dir {cfg.DATA_DIR}"
        )
    if not os.path.exists(cfg.VAL_DATA_PATH):
        raise FileNotFoundError(
            f"Validation data not found: {cfg.VAL_DATA_PATH}\n"
            f"Run preprocessing first: python -m mmrf.preprocess --data_dir {cfg.DATA_DIR}"
        )
    print(f"Mode: Dynamic-t (max_t={cfg.MAX_T_MONTHS})")
    print(f"Device: {device}")
    print(f"Horizon semantics: FROM-T (residual time based)")

    # Training
    if not skip_training:
        results['training'] = run_training(cfg, force_train=force_train)
    else:
        print("\nSkipping training (using existing model)")

    # Verify model exists
    if not os.path.exists(cfg.get_best_model_path()):
        print(f"\nERROR: Model not found. Run training first.")
        return results

    # Knowledge distillation (if enabled)
    if cfg.DISTILLATION.ENABLED:
        try:
            results['distillation'] = run_distillation(cfg, device)
        except Exception as e:
            import traceback
            print(f"\n{'='*60}")
            print(f"Distillation FAILED: {e}")
            print(f"{'='*60}")
            traceback.print_exc()
            print(f"{'='*60}\n")
            results['distillation_error'] = str(e)

    # Generate predictions for train split (needed for optimal thresholds)
    run_predictions(cfg, split='train', device=device)

    # Compute optimal thresholds from train predictions
    run_optimal_thresholds(cfg)

    # Generate predictions for val split
    run_predictions(cfg, split='val', device=device)

    # Evaluation
    results['evaluation'] = run_evaluation(cfg, device)

    # Prediction demo
    run_prediction_demo(cfg, device)

    # Explainability
    try:
        results['explainability'] = run_explainability(cfg, device)
    except Exception as e:
        import traceback
        print(f"\n{'='*60}")
        print(f"Explainability FAILED: {e}")
        print(f"{'='*60}")
        traceback.print_exc()
        print(f"{'='*60}\n")
        results['explainability_error'] = str(e)

    # Pathway enrichment analysis (depends on explainability output)
    if 'explainability' in results:
        try:
            results['pathway'] = run_pathway(cfg, tag='full')
        except Exception as e:
            import traceback
            print(f"\n{'='*60}")
            print(f"Pathway Analysis FAILED: {e}")
            print(f"{'='*60}")
            traceback.print_exc()
            print(f"{'='*60}\n")
            results['pathway_error'] = str(e)
    # (explain runs before pathway, so 4-panel initially lacks GSEA panel)
    if 'pathway' in results and 'explainability' in results:
        try:
            _refresh_gene_importance_with_pathways(cfg)
        except Exception as e:
            print(f"  [WARN] Could not refresh 4-panel with pathway data: {e}")
    elif 'explainability' in results:
        try:
            _refresh_gene_importance_with_pathways(cfg)
        except Exception:
            pass

    # Ablation (training mode: trains single-modality models with CV)
    try:
        results['ablation'] = run_ablation(cfg, device, mode='training')
    except Exception as e:
        import traceback
        print(f"\n{'='*60}")
        print(f"Ablation FAILED: {e}")
        print(f"{'='*60}")
        traceback.print_exc()
        print(f"{'='*60}\n")
        results['ablation_error'] = str(e)

    # Benchmark (runs after ablation so MLP [omics] results are available)
    if not skip_benchmark:
        try:
            results['benchmark'] = run_benchmark(cfg, device)
        except Exception as e:
            import traceback
            print(f"\n{'='*60}")
            print(f"Benchmark FAILED: {e}")
            print(f"{'='*60}")
            traceback.print_exc()
            print(f"{'='*60}\n")
            results['benchmark_error'] = str(e)

    # Summary
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)

    # Report any errors encountered
    error_keys = [k for k in results if k.endswith('_error')]
    if error_keys:
        print(f"\n[WARNING] {len(error_keys)} step(s) failed:")
        for k in error_keys:
            print(f"   - {k.replace('_error', '')}: {results[k][:100]}...")

    if 'evaluation' in results:
        summary = results['evaluation'].get('summary', {})
        overall_c = summary.get('overall_c_index', None)
        if overall_c is not None and isinstance(overall_c, (int, float)):
            print(f"\nOverall C-index: {overall_c:.4f}")
        else:
            print(f"\nOverall C-index: N/A (evaluation may have issues)")

    # Save summary
    summary_path = os.path.join(cfg.OUTPUT_DIR, 'pipeline_summary.json')
    summary_data = {
        'max_t_months': cfg.MAX_T_MONTHS,
        'primary_landmarks': cfg.PRIMARY_LANDMARKS,
        'survival_head_type': cfg.SURVIVAL_HEAD_TYPE,
        'horizon_semantics': 'from-t (residual time)',
        'steps_completed': list(results.keys()),
        'artifacts': {
            'model': cfg.get_best_model_path(),
            'student_model': cfg.get_student_model_path() if cfg.DISTILLATION.ENABLED else None,
            'thresholds_unified': cfg.get_unified_thresholds_path(),
            'thresholds_optimal': cfg.get_optimal_thresholds_path(),
            'normalization': cfg.get_normalization_stats_path(),
            'predictions_train': cfg.get_predictions_path('train'),
            'predictions_val': cfg.get_predictions_path('val'),
        }
    }
    if cfg.is_cox_head():
        summary_data['artifacts']['breslow_per_t'] = {
            t: cfg.get_breslow_path(t_month=t) for t in cfg.PRIMARY_LANDMARKS
        }
    else:
        summary_data['artifacts']['breslow_per_t'] = '[not used - discrete head]'

    with open(summary_path, 'w') as f:
        json.dump(summary_data, f, indent=2, default=str)

    print(f"\nSummary: {summary_path}")

    # Write artifact manifest and check critical files (fail-fast)
    write_manifest(cfg, steps_completed=list(results.keys()))

    return results


def run_calibration(cfg: Config, device: str = 'cuda',
                    t_landmarks=None, horizons_days=None) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("STEP: CALIBRATION ANALYSIS")
    print("=" * 80)
    from .evaluate import run_calibration_analysis
    return run_calibration_analysis(cfg, device=device,
                                     t_landmarks=t_landmarks,
                                     horizons_days=horizons_days)


def _ensure_artifacts_for_eval(cfg: Config, device: str = 'cuda') -> None:
    """Auto-generate missing predictions & thresholds before evaluation.

    Ensures the dependency chain: model → predictions_train → thresholds → predictions_val
    is satisfied, generating any missing artifacts in correct order.
    """
    model_path = cfg.get_best_model_path()
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run training first (--train)."
        )

    pred_train_path = cfg.get_predictions_path('train')
    if not os.path.exists(pred_train_path):
        print(f"[] predictions_train missing → generating...")
        run_predictions(cfg, split='train', device=device)

    thresh_path = cfg.get_optimal_thresholds_path()
    if not os.path.exists(thresh_path):
        print(f"[] optimal thresholds missing → computing from train predictions...")
        run_optimal_thresholds(cfg)

    pred_val_path = cfg.get_predictions_path('val')
    if not os.path.exists(pred_val_path):
        print(f"[] predictions_val missing → generating...")
        run_predictions(cfg, split='val', device=device)


def main():
    parser = argparse.ArgumentParser(description='Dynamic-t Survival Analysis Pipeline')

    parser.add_argument('--mode', type=str, default='dynamic', choices=['dynamic', 'landmark'])
    parser.add_argument('--max_t', type=int, default=18)

    parser.add_argument('--train', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--explain', action='store_true')
    parser.add_argument('--pathway', action='store_true', help='Run pathway enrichment analysis')
    parser.add_argument('--ablation', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--dynamic_baselines', action='store_true',
                        help='Run dynamic-survival baselines (Landmark Cox/RSF, Dynamic-DeepHit)')
    parser.add_argument('--ph_test', action='store_true',
                        help='Run Schoenfeld proportional-hazards diagnostics')
    parser.add_argument('--compute_ci', action='store_true',
                        help='Enable bootstrap 95%% CI in evaluation')
    parser.add_argument('--distill', action='store_true',
                        help='Run knowledge distillation (teacher -> image-only student)')
    parser.add_argument('--all', action='store_true')

    parser.add_argument('--head_type', type=str, default='cox',
                        choices=['cox', 'discrete'],
                        help='Survival head type: cox (default) or discrete')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--skip_training', action='store_true')
    parser.add_argument('--skip_benchmark', action='store_true')
    parser.add_argument('--force_train', action='store_true',
                        help='Force retraining even if best model already exists')
    parser.add_argument('--ablation_mode', type=str, default='inference', choices=['inference', 'training'])
    parser.add_argument('--n_explain_samples', type=int, default=100)

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)

    # Patient-level training options
    parser.add_argument('--patient_level', action='store_true', default=True,
                        help='Use patient-level training ')
    parser.add_argument('--pair_level', action='store_true',
                        help='Use pair-level training')
    parser.add_argument('--t_strategy', type=str, default='curriculum_weighted',
                        choices=['latest', 'random', 'curriculum_weighted', 'event_biased', 'bin_balanced'],
                        help='T assignment strategy for patient-level training')
    parser.add_argument('--patient_passes', type=int, default=1,
                        help='Number of passes through patients per epoch (1-4)')
    parser.add_argument('--late_t_bias', type=float, default=0.3,
                        help='Late t bias for curriculum_weighted strategy (0.0-1.0)')
    parser.add_argument('--landmark_mix_prob', type=float, default=0.30,
                        help='Probability of sampling from PRIMARY_LANDMARKS (0.0=pure pan-t, 1.0=landmarks only)')

    args = parser.parse_args()

    cfg = Config(landmark_months=args.max_t, dynamic_mode=(args.mode == 'dynamic'))

    if args.epochs:
        cfg.NUM_EPOCHS = args.epochs
    if args.batch_size:
        cfg.BATCH_SIZE = args.batch_size
    if args.lr:
        cfg.LEARNING_RATE = args.lr
    cfg.DEVICE = args.device
    cfg.SURVIVAL_HEAD_TYPE = args.head_type
    if args.compute_ci:
        cfg.COMPUTE_CI = True

    # Configure patient-level training
    if args.pair_level:
        cfg.TRAIN_DATASET_MODE = 'pair'
        cfg.PATIENT_LEVEL_TRAINING.ENABLED = False
    else:
        cfg.TRAIN_DATASET_MODE = 'patient'
        cfg.PATIENT_LEVEL_TRAINING.ENABLED = True
        cfg.PATIENT_LEVEL_TRAINING.T_ASSIGNMENT_STRATEGY = args.t_strategy
        cfg.PATIENT_LEVEL_TRAINING.PATIENT_PASSES_PER_EPOCH = args.patient_passes
        cfg.PATIENT_LEVEL_TRAINING.LATE_T_BIAS = args.late_t_bias
        cfg.PATIENT_LEVEL_TRAINING.LANDMARK_MIX_PROB = args.landmark_mix_prob

    # Validate configuration
    if not cfg.validate(stage='train'):
        print("\n[ERROR] Configuration validation failed. Please fix errors above.")
        return

    if not cfg.validate_time_params():
        print("\n[ERROR] Time parameter validation failed. Please fix errors above.")
        return

    cfg.create_dirs()

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'

    cfg.print_config()

    if args.all:
        run_full_pipeline(cfg, device, skip_training=args.skip_training,
                          skip_benchmark=args.skip_benchmark,
                          force_train=args.force_train)
    else:
        if args.train:
            run_training(cfg, force_train=args.force_train)
        # Evaluation requires predictions + thresholds; auto-generate if missing
        if args.evaluate:
            _ensure_artifacts_for_eval(cfg, device)
            run_evaluation(cfg, device)
        if args.demo:
            run_prediction_demo(cfg, device)
        if args.explain:
            _ensure_artifacts_for_eval(cfg, device)
            run_explainability(cfg, device, n_samples=args.n_explain_samples)

        if args.pathway:
            run_pathway(cfg, tag='full')
            _refresh_gene_importance_with_pathways(cfg)
        if args.ablation:
            _ensure_artifacts_for_eval(cfg, device)
            run_ablation(cfg, device, mode=args.ablation_mode)
        if args.benchmark:
            run_benchmark(cfg, device)
        if args.dynamic_baselines:
            _ensure_artifacts_for_eval(cfg, device)
            run_dynamic_baselines(cfg, device)
        if args.ph_test:
            _ensure_artifacts_for_eval(cfg, device)
            run_ph_diagnostics(cfg, device)
        if args.distill:
            cfg.DISTILLATION.ENABLED = True
            _ensure_artifacts_for_eval(cfg, device)
            run_distillation(cfg, device)

        if not any([args.train, args.evaluate, args.demo, args.explain, args.pathway,
                    args.ablation, args.benchmark, args.dynamic_baselines, args.ph_test,
                    args.distill]):
            parser.print_help()


if __name__ == '__main__':
    main()
