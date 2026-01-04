# -*- coding: utf-8 -*-
"""
Evaluation Pipeline

Uses create_eval_loader for train set to avoid WeightedRandomSampler pollution.
Risk scores computed via RiskScoreCalculator (Breslow or median-centered).
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from typing import Dict

from config import Config
from dataset import create_dataloaders, create_eval_loader
from model import create_model
from utils import evaluate_model, RiskScoreCalculator
from visualization import plot_roc_and_pr_curves, plot_kaplan_meier_curves


def load_best_model(cfg):
    """Load best model from checkpoint"""
    checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading model: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=cfg.DEVICE)
    
    model = create_model(cfg)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(cfg.DEVICE)
    model.eval()
    
    print(f"Model loaded (epoch {checkpoint['epoch']})")
    return model


def collect_predictions(model, dataloader, device, train_dataset=None, cfg=None,
                        risk_mode=None, use_raw_outcomes=True):
    """
    Collect model predictions with calibrated risk scores.
    
    Args:
        model: Trained model
        dataloader: DataLoader for evaluation
        device: Device
        train_dataset: Training dataset (needed for risk score calibration)
        cfg: Config object
        risk_mode: 'breslow' or 'median_centered' (default: cfg.EVAL_RISK_MODE)
        use_raw_outcomes: If True, use raw outcomes (os_days_raw, os_status_raw)
    
    Returns dict with:
        - risk_scores: Breslow-calibrated probabilities P(event by t)
        - hazards: Raw Cox log-hazards
        - probs: Binary head output (only meaningful if binary loss was used)
        - binary_labels/binary_probs: Masked arrays for binary metrics
          (binary_probs uses risk_scores when DISABLE_BINARY_LOSS=True)
    """
    model.eval()
    
    all_cox_hazards = []
    all_probs = []
    all_times = []
    all_events = []
    all_binary_labels = []
    all_binary_masks = []
    
    print("Collecting predictions...")
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}
            
            outputs = model(batch)
            
            all_cox_hazards.append(outputs['cox_hazard'].cpu().numpy())
            all_probs.append(outputs['binary_prob'].cpu().numpy())
            
            if use_raw_outcomes:
                all_times.append(batch['os_days_raw'].cpu().numpy())
                if 'os_status_raw' in batch:
                    all_events.append(batch['os_status_raw'].cpu().numpy())
                else:
                    all_events.append(batch['os_status'].cpu().numpy())
            else:
                all_times.append(batch['os_days'].cpu().numpy())
                all_events.append(batch['os_status'].cpu().numpy())
            
            all_binary_labels.append(batch['binary_label'].cpu().numpy())
            all_binary_masks.append(batch['binary_mask'].cpu().numpy())
    
    cox_hazards = np.concatenate(all_cox_hazards).flatten()
    probs = np.concatenate(all_probs).flatten()
    times = np.concatenate(all_times).flatten()
    events = np.concatenate(all_events).flatten()
    binary_labels = np.concatenate(all_binary_labels).flatten()
    binary_masks = np.concatenate(all_binary_masks).flatten()
    
    if risk_mode is None:
        risk_mode = getattr(cfg, 'EVAL_RISK_MODE', 'breslow') if cfg else 'breslow'
    
    eval_time = getattr(cfg, 'BINARY_TIME_HORIZON', 730.0) if cfg else 730.0
    
    if train_dataset is not None:
        print(f"  Fitting RiskScoreCalculator (mode={risk_mode})...")
        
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
        
        if use_raw_outcomes:
            train_times = train_dataset.os_days_raw
            train_events = train_dataset.os_status_raw
        else:
            train_times = train_dataset.os_days
            train_events = train_dataset.os_status
        
        calculator = RiskScoreCalculator(mode=risk_mode, eval_time=eval_time)
        calculator.fit(train_hazards, train_times, train_events)
        risk_scores = calculator.transform(cox_hazards)
        
        print(f"  {calculator.get_threshold_interpretation()}")
    else:
        print("  [WARN] No training data - using median centering on eval set")
        median_lp = np.median(cox_hazards)
        risk_scores = 1.0 / (1.0 + np.exp(-(cox_hazards - median_lp)))
    
    # Determine which probabilities to use for binary metrics
    use_cox_risk = getattr(cfg, 'DISABLE_BINARY_LOSS', False) if cfg else False
    
    binary_labels_masked = binary_labels[binary_masks.astype(bool)]
    if use_cox_risk:
        # Cox-only mode: use Breslow risk scores for binary metrics
        binary_probs_masked = risk_scores[binary_masks.astype(bool)]
    else:
        # Standard mode: use binary head output
        binary_probs_masked = probs[binary_masks.astype(bool)]
    
    print(f"Collected {len(risk_scores)} predictions")
    print(f"Risk score range: [{risk_scores.min():.3f}, {risk_scores.max():.3f}]")
    
    return {
        'risk_scores': risk_scores,
        'hazards': cox_hazards,
        'probs': probs,
        'times': times,
        'events': events,
        'binary_labels': binary_labels_masked,
        'binary_probs': binary_probs_masked
    }


def run_complete_evaluation(cfg, tag='val'):
    """
    Run complete evaluation pipeline
    
    For train set evaluation, uses create_eval_loader instead of train_loader
    to avoid WeightedRandomSampler pollution.
    """
    print(f"\n{'='*80}")
    print(f"EVALUATION: {tag.upper()}")
    print(f"{'='*80}\n")
    
    print("[1/4] Loading data...")
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(cfg)
    
    if tag == 'train':
        print("  Using create_eval_loader for train set (no sampler)")
        dataloader = create_eval_loader(train_dataset, cfg)
        dataset = train_dataset
    else:
        dataloader = val_loader
        dataset = val_dataset
    
    print(f"Dataset: {len(dataset)} samples")
    
    print("\n[2/4] Loading model...")
    model = load_best_model(cfg)
    
    print("\n[3/4] Computing metrics...")
    metrics = evaluate_model(
        model, dataloader,
        device=torch.device(cfg.DEVICE),
        cfg=cfg,
        train_dataset=train_dataset,
        split=tag
    )
    
    print("\nMetrics:")
    print(f"  C-index: {metrics.get('c_index', 0):.4f}")
    print(f"  TD-AUC (2y): {metrics.get('ipcw_auc_2y', 0):.4f}")
    print(f"  AUPRC: {metrics.get('auprc', 0):.4f}")
    print(f"  Brier: {metrics.get('brier', 0):.4f}")
    
    print("\n[4/4] Collecting predictions...")
    predictions = collect_predictions(
        model, dataloader, torch.device(cfg.DEVICE),
        train_dataset=train_dataset, cfg=cfg
    )
    
    history = None
    history_path = os.path.join(cfg.RESULTS_DIR, 'training_history.json')
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        print("Training history loaded")
    
    pred_csv = os.path.join(cfg.RESULTS_DIR, f'predictions_{tag}.csv')
    pred_df = pd.DataFrame({
        'risk_score': predictions['risk_scores'],
        'hazard': predictions['hazards'],
        'binary_prob': predictions['probs'],
        'time': predictions['times'],
        'event': predictions['events']
    })
    pred_df.to_csv(pred_csv, index=False)
    print(f"\nPredictions saved: {pred_csv}")
    
    print("\n[5/6] Generating ROC and PR curves...")
    try:
        plot_roc_and_pr_curves(
            predictions['binary_labels'],
            predictions['binary_probs'],
            cfg, tag=tag
        )
    except Exception as e:
        print(f"  Warning: Failed to generate ROC/PR curves: {e}")
    
    print("\n[6/6] Generating Kaplan-Meier curves...")
    try:
        plot_kaplan_meier_curves(
            predictions['risk_scores'],
            predictions['times'],
            predictions['events'],
            cfg, tag=tag
        )
    except Exception as e:
        print(f"  Warning: Failed to generate KM curves: {e}")
    
    print(f"\n{'='*80}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*80}\n")
    
    return {
        'metrics': metrics,
        'predictions': predictions,
        'history': history
    }


def run_evaluation_both_splits(cfg):
    """Run evaluation on both train and validation sets"""
    print("\n" + "=" * 80)
    print("RUNNING EVALUATION ON BOTH SPLITS")
    print("=" * 80 + "\n")
    
    results = {}
    
    for tag in ['train', 'val']:
        results[tag] = run_complete_evaluation(cfg, tag=tag)
    
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"\n{'Metric':<20} {'Train':>12} {'Val':>12} {'Diff':>12}")
    print("-" * 60)
    
    for metric in ['c_index', 'ipcw_auc_2y', 'auprc', 'brier']:
        train_val = results['train']['metrics'].get(metric, np.nan)
        val_val = results['val']['metrics'].get(metric, np.nan)
        diff = train_val - val_val if not np.isnan(train_val) and not np.isnan(val_val) else np.nan
        print(f"{metric:<20} {train_val:>12.4f} {val_val:>12.4f} {diff:>+12.4f}")
    
    print("=" * 80 + "\n")
    
    return results


if __name__ == '__main__':
    cfg = Config()
    cfg.print_config()
    
    results = run_complete_evaluation(cfg, tag='val')
