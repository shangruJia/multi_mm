# -*- coding: utf-8 -*-
"""
Improved Visualization Module for MMRF Multi-modal Survival Analysis

This module provides comprehensive visualization functions with:
- Robust error handling
- Data validation
- Flexible plotting options
- Publication-quality figures

Key functions:
- create_all_visualizations: Complete basic visualization suite
- create_advanced_visualizations: Advanced plots including attention and heatmaps
- Individual plotting functions for specific analyses
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Dict, List, Tuple
import warnings
from typing import Tuple

# Survival analysis
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# ML metrics
from sklearn.metrics import roc_curve, auc, precision_recall_curve

# Plotting settings
sns.set_style('whitegrid')
warnings.filterwarnings('ignore')


def create_all_visualizations(
    history: Optional[Dict],
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    binary_labels: np.ndarray,
    binary_probs: np.ndarray,
    gene_importance_df: Optional[pd.DataFrame],
    lab_importance_df: Optional[pd.DataFrame],
    clinical_importance_df: Optional[pd.DataFrame],
    dataset,
    model,
    cfg,
    tag: str = 'val'
):
    """
    Create all basic visualizations
    
    This is the main interface function that creates:
    1. Training curves (if history available)
    2. Survival curves (KM, risk distribution)
    3. Classification metrics (ROC, PR)
    4. Feature importance plots
    
    Args:
        history: Training history dictionary
        risk_scores: Model risk scores (hazards)
        times: Survival times
        events: Event indicators
        binary_labels: Binary classification labels
        binary_probs: Binary classification probabilities
        gene_importance_df: Gene importance DataFrame
        lab_importance_df: Lab importance DataFrame
        clinical_importance_df: Clinical importance DataFrame
        dataset: Dataset object
        model: Model object
        cfg: Configuration
        tag: Dataset tag ('val' or 'train')
    """
    print(f"\n{'='*80}")
    print(f"CREATING VISUALIZATIONS: {tag.upper()}")
    print(f"{'='*80}\n")
    
    # Ensure output directory exists
    os.makedirs(cfg.PLOT_DIR, exist_ok=True)
    
    # 1. Training curves
    if history is not None:
        print("[1/5] Plotting training curves...")
        try:
            plot_training_curves(history, cfg, tag)
            print("  ✓ Training curves created")
        except Exception as e:
            print(f"  ✗ Training curves failed: {e}")
    else:
        print("[1/5] Skipping training curves (no history)")
    
    # 2. Survival analysis plots
    print("\n[2/5] Creating survival analysis plots...")
    try:
        plot_kaplan_meier_curves(risk_scores, times, events, cfg, tag)
        plot_risk_distribution(risk_scores, events, cfg, tag)
        print("  ✓ Survival plots created")
    except Exception as e:
        print(f"  ✗ Survival plots failed: {e}")
        import traceback
        traceback.print_exc()
    
    # 3. Binary classification metrics
    print("\n[3/5] Creating classification plots...")
    if len(binary_labels) > 0 and len(binary_probs) > 0:
        try:
            plot_roc_and_pr_curves(binary_labels, binary_probs, cfg, tag)
            print("  ✓ Classification plots created")
        except Exception as e:
            print(f"  ✗ Classification plots failed: {e}")
    else:
        print("  ⊘ No binary classification data available")
    
    # 4. Feature importance
    print("\n[4/5] Creating feature importance plots...")
    try:
        plot_feature_importance_summary(
            gene_importance_df, 
            lab_importance_df, 
            clinical_importance_df, 
            cfg, 
            tag
        )
        print("  ✓ Feature importance plots created")
    except Exception as e:
        print(f"  ✗ Feature importance plots failed: {e}")
        import traceback
        traceback.print_exc()
    
    # 5. Summary figure
    print("\n[5/5] Creating summary figure...")
    try:
        create_summary_figure(
            risk_scores, times, events, 
            binary_labels, binary_probs,
            cfg, tag
        )
        print("  ✓ Summary figure created")
    except Exception as e:
        print(f"  ✗ Summary figure failed: {e}")
    
    print(f"\n{'='*80}")
    print(f"VISUALIZATIONS COMPLETE: {tag.upper()}")
    print(f"{'='*80}\n")


def plot_training_curves(history: Dict, cfg, tag: str = 'val'):
    """
    Plot training history curves
    
    Creates a 2x2 grid showing:
    - Training loss
    - C-index
    - Time-dependent AUC
    - Brier score
    """
    if history is None or len(history.get('train_loss', [])) == 0:
        print("  Warning: No training history available")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 1. Training Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    axes[0, 0].set_title('Training Loss', fontweight='bold', fontsize=12)
    axes[0, 0].set_xlabel('Epoch', fontweight='bold')
    axes[0, 0].set_ylabel('Loss', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # 2. C-index
    if 'val_c_index' in history:
        axes[0, 1].plot(epochs, history['val_c_index'], 'g-', linewidth=2, label='Validation')
        axes[0, 1].set_title('Concordance Index (C-index)', fontweight='bold', fontsize=12)
        axes[0, 1].set_xlabel('Epoch', fontweight='bold')
        axes[0, 1].set_ylabel('C-index', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
    
    # 3. Time-Dependent AUC (2-year only)
    if 'val_ipcw_auc_2y' in history:
        axes[1, 0].plot(epochs, history['val_ipcw_auc_2y'], 
                       linewidth=2, label='2-year TD-AUC', color='steelblue')
        axes[1, 0].set_title('Time-Dependent AUC (2-year)', fontweight='bold', fontsize=12)
        axes[1, 0].set_xlabel('Epoch', fontweight='bold')
        axes[1, 0].set_ylabel('TD-AUC', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
    
    # 4. Brier Score
    if 'val_brier' in history:
        axes[1, 1].plot(epochs, history['val_brier'], 
                       'purple', linewidth=2, label='Brier Score')
        axes[1, 1].set_title('Brier Score (lower is better)', fontweight='bold', fontsize=12)
        axes[1, 1].set_xlabel('Epoch', fontweight='bold')
        axes[1, 1].set_ylabel('Brier Score', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
    
    plt.suptitle(f'Training Curves - {tag.upper()}', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    save_path = os.path.join(cfg.PLOT_DIR, f'training_curves_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def compute_hazard_ratio(times_high, events_high, times_low, events_low):
    """
    Compute hazard ratio from survival data.
    
    Returns HR (high risk / low risk) with 95% CI.
    """
    from lifelines import CoxPHFitter
    import pandas as pd
    
    try:
        df_high = pd.DataFrame({'time': times_high, 'event': events_high, 'group': 1})
        df_low = pd.DataFrame({'time': times_low, 'event': events_low, 'group': 0})
        df = pd.concat([df_high, df_low], ignore_index=True)
        
        cph = CoxPHFitter()
        cph.fit(df, duration_col='time', event_col='event')
        
        hr = np.exp(cph.params_['group'])
        ci_lower = np.exp(cph.confidence_intervals_.iloc[0, 0])
        ci_upper = np.exp(cph.confidence_intervals_.iloc[0, 1])
        
        return hr, ci_lower, ci_upper
    except:
        return np.nan, np.nan, np.nan


def find_optimal_km_threshold(
    risk_scores: np.ndarray, 
    times: np.ndarray, 
    events: np.ndarray,
    candidate_percentiles: List[int] = None
) -> Tuple[float, float, int]:
    """
    Find optimal percentile-based threshold for Kaplan-Meier stratification.
    
    This is for VISUALIZATION/ANALYSIS only, not for clinical decision making.
    For clinical use, the fixed 0.5 threshold should be used.
    
    Parameters
    ----------
    risk_scores : Risk scores from model
    times : Survival times
    events : Event indicators
    candidate_percentiles : List of percentiles to try (default: [50, 67, 75, 80, 90])
        
    Returns
    -------
    optimal_threshold : float (the actual value at the best percentile)
    best_pvalue : float
    best_percentile : int (which percentile was selected)
    """
    if candidate_percentiles is None:
        candidate_percentiles = [50, 60, 67, 70, 75]
    
    risk_scores = np.asarray(risk_scores).flatten()
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()
    
    best_pvalue = 1.0
    best_threshold = np.median(risk_scores)
    best_percentile = 50
    
    for pct in candidate_percentiles:
        threshold = np.percentile(risk_scores, pct)
        
        high_risk = risk_scores > threshold
        low_risk = ~high_risk
        
        # Skip if either group is too small
        if high_risk.sum() < 5 or low_risk.sum() < 5:
            continue
        
        # Require at least 2 events in each group
        events_high = events[high_risk].sum()
        events_low = events[low_risk].sum()
        if events_high < 2 or events_low < 2:
            continue
        
        try:
            result = logrank_test(
                times[high_risk], times[low_risk],
                events[high_risk], events[low_risk]
            )
            
            if result.p_value < best_pvalue:
                best_pvalue = result.p_value
                best_threshold = threshold
                best_percentile = pct
        except Exception:
            continue
    
    return best_threshold, best_pvalue, best_percentile


def plot_kaplan_meier_curves(
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    cfg,
    tag: str = 'val',
    max_time_days: int = 1095
):
    """
    Plot dual Kaplan-Meier curves:
    - Left: Fixed 0.5 threshold (for clinical decision making)
    - Right: Data-driven percentile split (for analysis/visualization)
    
    DESIGN RATIONALE:
    The 0.5 threshold is clinically meaningful because:
    - Breslow mode: risk=0.5 means "50% probability of event by eval_time"
    - Median-centered mode: risk=0.5 means "at median risk of training population"
    
    This fixed threshold allows single-sample clinical prediction without
    needing a reference cohort.
    
    Parameters
    ----------
    risk_scores : Risk scores from model (should be in [0, 1] range)
    times : Survival times
    events : Event indicators (1=event, 0=censored)
    cfg : Configuration object
    tag : Dataset tag for file naming
    max_time_days : Maximum time to display (default: 1095 days = 3 years)
    """
    # Filter to time window
    mask_within_window = times <= max_time_days
    risk_scores = np.asarray(risk_scores)[mask_within_window]
    times = np.asarray(times)[mask_within_window]
    events = np.asarray(events)[mask_within_window]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ===== Panel 1: Fixed 0.5 threshold (CLINICAL USE) =====
    clinical_threshold = 0.5
    
    # ===== Panel 2: Data-driven percentile split (ANALYSIS) =====
    percentile_threshold, percentile_pvalue, best_percentile = find_optimal_km_threshold(
        risk_scores, times, events
    )
    
    panel_configs = [
        {
            'threshold': clinical_threshold,
            'title': 'Clinical Threshold (0.5)',
            'subtitle': 'For single-sample prediction',
            'is_clinical': True,
            'percentile': None
        },
        {
            'threshold': percentile_threshold,
            'title': f'Percentile-based Split ({best_percentile}th)',
            'subtitle': 'For cohort analysis',
            'is_clinical': False,
            'percentile': best_percentile
        }
    ]
    
    for idx, config in enumerate(panel_configs):
        ax = axes[idx]
        threshold = config['threshold']
        
        high_risk = risk_scores > threshold
        low_risk = ~high_risk
        
        n_high = high_risk.sum()
        n_low = low_risk.sum()
        events_high = int(events[high_risk].sum())
        events_low = int(events[low_risk].sum())
        
        # Handle edge case: if one group is empty or has no events
        can_plot_low = n_low > 0
        can_plot_high = n_high > 0
        can_compute_stats = n_low >= 2 and n_high >= 2 and events_low >= 1 and events_high >= 1
        
        kmf = KaplanMeierFitter()
        
        if can_plot_low:
            kmf.fit(times[low_risk], events[low_risk], label='Low Risk')
            kmf.plot_survival_function(ax=ax, ci_show=True, color='#2E86AB', linewidth=2.5, alpha=0.85)
        
        if can_plot_high:
            kmf.fit(times[high_risk], events[high_risk], label='High Risk')
            kmf.plot_survival_function(ax=ax, ci_show=True, color='#A23B72', linewidth=2.5, alpha=0.85)
        
        # Compute statistics
        pvalue = np.nan
        hr, hr_lower, hr_upper = np.nan, np.nan, np.nan
        
        if can_compute_stats:
            try:
                result = logrank_test(
                    times[high_risk], times[low_risk],
                    events[high_risk], events[low_risk]
                )
                pvalue = result.p_value
                
                hr, hr_lower, hr_upper = compute_hazard_ratio(
                    times[high_risk], events[high_risk],
                    times[low_risk], events[low_risk]
                )
            except:
                pass
        
        # Format title
        ax.set_xlabel('Time (days)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Survival Probability', fontsize=12, fontweight='bold')
        ax.set_xlim([0, max_time_days])
        
        title = f"{config['title']}\n"
        if not np.isnan(pvalue):
            title += f'Log-rank p={pvalue:.3e}'
            if not np.isnan(hr) and 0.001 < hr < 1000:
                title += f', HR={hr:.2f} [{hr_lower:.2f}-{hr_upper:.2f}]'
        else:
            title += '(insufficient data for statistics)'
        
        ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Info text
        if config['is_clinical']:
            info_text = f"Threshold: {threshold:.2f} (fixed)\n"
            info_text += f'Low Risk (≤{threshold:.2f}): n={n_low} (events={events_low})\n'
            info_text += f'High Risk (>{threshold:.2f}): n={n_high} (events={events_high})\n'
        else:
            pct = config['percentile']
            info_text = f'Threshold: {threshold:.3f} ({pct}th percentile)\n'
            info_text += f'Low Risk (bottom {pct}%): n={n_low} (events={events_low})\n'
            info_text += f'High Risk (top {100-pct}%): n={n_high} (events={events_high})\n'
        
        info_text += f'Time window: {max_time_days} days ({max_time_days/365:.1f} years)'
        
        ax.text(0.02, 0.02, info_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4))
    
    plt.suptitle(f'Kaplan-Meier Survival Analysis: {tag.upper()}',
                 fontsize=15, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    save_path = os.path.join(cfg.PLOT_DIR, f'kaplan_meier_{tag}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")



def plot_risk_distribution(
    risk_scores: np.ndarray,
    events: np.ndarray,
    cfg,
    tag: str = 'val'
):
    """
    Plot risk score distribution by event status
    
    MODIFIED: Works with normalized risk scores [0, 1]
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Histogram
    axes[0].hist(risk_scores[events == 1], bins=30, alpha=0.6, 
                label='Event', color='coral', edgecolor='black', density=True)
    axes[0].hist(risk_scores[events == 0], bins=30, alpha=0.6, 
                label='Censored', color='steelblue', edgecolor='black', density=True)
    # Add reference line at 0.5
    axes[0].axvline(0.5, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Threshold (0.5)')
    axes[0].set_xlabel('Risk Score [0-1]', fontweight='bold', fontsize=11)
    axes[0].set_ylabel('Density', fontweight='bold', fontsize=11)
    axes[0].set_title('Risk Score Distribution (Normalized)', fontweight='bold', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 1])
    
    # 2. Box plot
    bp = axes[1].boxplot(
        [risk_scores[events == 0], risk_scores[events == 1]],
        labels=['Censored', 'Event'],
        patch_artist=True,
        widths=0.5
    )
    
    # Styling
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][1].set_facecolor('coral')
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color='black', linewidth=1.5)
    
    # Add reference line at 0.5
    axes[1].axhline(0.5, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Threshold (0.5)')
    axes[1].set_ylabel('Risk Score [0-1]', fontweight='bold', fontsize=11)
    axes[1].set_title('Risk Score by Event Status', fontweight='bold', fontsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0, 1])
    axes[1].legend(fontsize=10)
    
    # Add statistics
    event_scores = risk_scores[events == 1]
    censored_scores = risk_scores[events == 0]
    
    stats_text = f'Event: μ={event_scores.mean():.3f}, σ={event_scores.std():.3f}\n'
    stats_text += f'Censored: μ={censored_scores.mean():.3f}, σ={censored_scores.std():.3f}'
    
    axes[1].text(0.02, 0.98, stats_text,
                transform=axes[1].transAxes,
                fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    save_path = os.path.join(cfg.PLOT_DIR, f'risk_distribution_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_roc_and_pr_curves(
    binary_labels: np.ndarray,
    binary_probs: np.ndarray,
    cfg,
    tag: str = 'val'
):
    """
    Plot ROC and Precision-Recall curves for binary classification
    
    FIXED: Use average_precision_score for more accurate PR-AUC calculation
    """
    if len(binary_labels) == 0 or len(binary_probs) == 0:
        print("  Warning: No binary classification data available")
        return
    
    # Validate inputs
    binary_labels = np.asarray(binary_labels).flatten()
    binary_probs = np.asarray(binary_probs).flatten()
    
    # Check for valid data
    if len(binary_labels) != len(binary_probs):
        print(f"  Warning: Label/prob length mismatch: {len(binary_labels)} vs {len(binary_probs)}")
        return
    
    # Check for NaN/Inf
    valid_mask = np.isfinite(binary_probs) & np.isfinite(binary_labels)
    if not valid_mask.all():
        n_invalid = (~valid_mask).sum()
        print(f"  Warning: Removing {n_invalid} samples with NaN/Inf values")
        binary_labels = binary_labels[valid_mask]
        binary_probs = binary_probs[valid_mask]
    
    if len(binary_labels) < 2:
        print("  Warning: Not enough valid samples for ROC/PR curves")
        return
    
    # Check for class balance
    n_pos = binary_labels.sum()
    n_neg = len(binary_labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        print(f"  Warning: Only one class present (pos={n_pos}, neg={n_neg})")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(binary_labels, binary_probs)
    roc_auc = auc(fpr, tpr)
    
    axes[0].plot(fpr, tpr, color='darkblue', linewidth=2.5, 
                label=f'ROC (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Random')
    axes[0].set_xlabel('False Positive Rate', fontweight='bold', fontsize=11)
    axes[0].set_ylabel('True Positive Rate', fontweight='bold', fontsize=11)
    axes[0].set_title('ROC Curve', fontweight='bold', fontsize=12)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([-0.01, 1.01])
    axes[0].set_ylim([-0.01, 1.01])
    
    # 2. Precision-Recall Curve
    # FIXED: Use average_precision_score for more accurate calculation
    from sklearn.metrics import average_precision_score
    precision, recall, _ = precision_recall_curve(binary_labels, binary_probs)
    pr_auc = average_precision_score(binary_labels, binary_probs)
    
    axes[1].plot(recall, precision, color='darkgreen', linewidth=2.5,
                label=f'PR (AP = {pr_auc:.3f})')
    
    # Baseline (proportion of positives)
    baseline = binary_labels.sum() / len(binary_labels)
    axes[1].axhline(baseline, color='k', linestyle='--', linewidth=1.5, 
                   alpha=0.5, label=f'Baseline ({baseline:.3f})')
    
    axes[1].set_xlabel('Recall', fontweight='bold', fontsize=11)
    axes[1].set_ylabel('Precision', fontweight='bold', fontsize=11)
    axes[1].set_title('Precision-Recall Curve', fontweight='bold', fontsize=12)
    axes[1].legend(loc='best', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([-0.01, 1.01])
    axes[1].set_ylim([-0.01, 1.01])
    
    plt.tight_layout()
    save_path = os.path.join(cfg.PLOT_DIR, f'roc_pr_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_importance_summary(
    gene_importance_df: Optional[pd.DataFrame],
    lab_importance_df: Optional[pd.DataFrame],
    clinical_importance_df: Optional[pd.DataFrame],
    cfg,
    tag: str = 'val',
    top_n: int = 10
):
    """
    Plot feature importance for all modalities
    FIXED: Now correctly displays gene names from CSV
    """
    # Collect available dataframes
    dfs_to_plot = []
    
    if gene_importance_df is not None and len(gene_importance_df) > 0:
        # Take top N by abs_mean_importance
        df_genes = gene_importance_df.nlargest(top_n, 'abs_mean_importance').copy()
        
        # CRITICAL FIX: Filter out Pixel_X entries, only show actual genes
        # If we want to show pixels too, keep them; otherwise filter
        # For cleaner visualization, let's prioritize actual gene names
        gene_only = df_genes[~df_genes['gene'].str.startswith('Pixel_', na=False)]
        if len(gene_only) >= 10:  # If we have enough genes, use only those
            df_genes = gene_only.head(top_n)
        
        dfs_to_plot.append(('Gene', df_genes))
    
    if lab_importance_df is not None and len(lab_importance_df) > 0:
        df_labs = lab_importance_df.nlargest(min(top_n, len(lab_importance_df)), 
                                             'abs_mean_importance').copy()
        dfs_to_plot.append(('Lab', df_labs))
    
    if clinical_importance_df is not None and len(clinical_importance_df) > 0:
        dfs_to_plot.append(('Clinical', clinical_importance_df.copy()))
    
    if len(dfs_to_plot) == 0:
        print("  Warning: No feature importance data available")
        return
    
    # Create subplots
    fig, axes = plt.subplots(1, len(dfs_to_plot), figsize=(6*len(dfs_to_plot), 8))
    if len(dfs_to_plot) == 1:
        axes = [axes]
    
    colors_map = {
        'Gene': 'steelblue',
        'Lab': 'coral',
        'Clinical': 'lightgreen'
    }
    
    for idx, (modality, df) in enumerate(dfs_to_plot):
        # CRITICAL FIX: Get correct column names
        if modality == 'Gene':
            labels = df['gene'].values  # ← USE 'gene' column, not pixel_position!
            values = df['abs_mean_importance'].values
        elif modality == 'Lab':
            labels = df['lab_test'].values
            values = df['abs_mean_importance'].values
        else:  # Clinical
            labels = df['feature'].values
            values = df['abs_mean_importance'].values
        
        # Create horizontal bar plot
        y_pos = range(len(values))
        axes[idx].barh(y_pos, values, color=colors_map[modality], 
                      edgecolor='black', alpha=0.7)
        
        axes[idx].set_yticks(y_pos)
        axes[idx].set_yticklabels(labels, fontsize=9)
        axes[idx].set_xlabel('Importance (IG)', fontweight='bold', fontsize=11)
        axes[idx].set_title(f'Top {modality} Features', fontweight='bold', fontsize=12)
        axes[idx].grid(True, alpha=0.3, axis='x')
        axes[idx].invert_yaxis()
        
        # Add value labels with smart formatting
        for i, val in enumerate(values):
            # Use scientific notation for very small values
            if abs(val) < 0.001:
                label_text = f' {val:.2e}'
            elif abs(val) < 0.01:
                label_text = f' {val:.4f}'
            else:
                label_text = f' {val:.3f}'
            axes[idx].text(val, i, label_text, 
                         va='center', fontsize=8)
    
    plt.suptitle(f'Feature Importance - {tag.upper()}', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'feature_importance_{tag}.png')
    os.makedirs(cfg.EXPLAIN_DIR, exist_ok=True)
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def create_summary_figure(
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    binary_labels: np.ndarray,
    binary_probs: np.ndarray,
    cfg,
    tag: str = 'val'
):
    """
    Create a comprehensive summary figure with key results
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Kaplan-Meier (use clinical threshold 0.5)
    ax1 = fig.add_subplot(gs[0, 0])
    clinical_threshold = 0.5
    high_risk = risk_scores > clinical_threshold
    low_risk = ~high_risk
    
    # Compute p-value
    pvalue = np.nan
    if high_risk.sum() >= 2 and low_risk.sum() >= 2:
        try:
            result = logrank_test(
                times[high_risk], times[low_risk],
                events[high_risk], events[low_risk]
            )
            pvalue = result.p_value
        except:
            pass
    
    kmf = KaplanMeierFitter()
    if low_risk.sum() > 0:
        kmf.fit(times[low_risk], events[low_risk], label='Low Risk')
        kmf.plot_survival_function(ax=ax1, ci_show=False, color='steelblue', linewidth=2)
    if high_risk.sum() > 0:
        kmf.fit(times[high_risk], events[high_risk], label='High Risk')
        kmf.plot_survival_function(ax=ax1, ci_show=False, color='coral', linewidth=2)
    
    if not np.isnan(pvalue):
        ax1.set_title(f'KM Curves (threshold=0.5, p={pvalue:.2e})', fontweight='bold')
    else:
        ax1.set_title('KM Curves (threshold=0.5)', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Risk Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(risk_scores[events == 1], bins=20, alpha=0.6, label='Event', color='coral')
    ax2.hist(risk_scores[events == 0], bins=20, alpha=0.6, label='Censored', color='steelblue')
    ax2.set_xlabel('Risk Score')
    ax2.set_title('Risk Distribution', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. ROC (if available)
    ax3 = fig.add_subplot(gs[0, 2])
    if len(binary_labels) > 0:
        fpr, tpr, _ = roc_curve(binary_labels, binary_probs)
        roc_auc = auc(fpr, tpr)
        ax3.plot(fpr, tpr, linewidth=2, label=f'AUC={roc_auc:.3f}')
        ax3.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax3.set_xlabel('FPR')
        ax3.set_ylabel('TPR')
        ax3.set_title('ROC Curve', fontweight='bold')
        ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Risk by Event (Box plot)
    ax4 = fig.add_subplot(gs[1, 0])
    bp = ax4.boxplot([risk_scores[events == 0], risk_scores[events == 1]],
                     labels=['Censored', 'Event'], patch_artist=True)
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][1].set_facecolor('coral')
    ax4.set_ylabel('Risk Score')
    ax4.set_title('Risk by Event Status', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Event Statistics
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    
    stats_text = "Dataset Statistics\n" + "="*30 + "\n\n"
    stats_text += f"Total samples: {len(risk_scores)}\n"
    stats_text += f"Events: {events.sum()} ({events.sum()/len(events)*100:.1f}%)\n"
    stats_text += f"Censored: {(1-events).sum()} ({(1-events).sum()/len(events)*100:.1f}%)\n\n"
    stats_text += f"Mean survival time: {times.mean():.1f} days\n"
    stats_text += f"Median survival time: {np.median(times):.1f} days\n\n"
    stats_text += f"Risk score range: [{risk_scores.min():.2f}, {risk_scores.max():.2f}]\n"
    stats_text += f"Mean risk score: {risk_scores.mean():.3f}\n"
    
    ax5.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
            verticalalignment='center')
    
    # 6. Placeholder for additional info
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    info_text = "Configuration\n" + "="*30 + "\n\n"
    info_text += f"Modalities:\n"
    info_text += f"  Image: {cfg.USE_IMAGE}\n"
    info_text += f"  Clinical: {cfg.USE_CLINICAL}\n"
    info_text += f"  Labs: {cfg.USE_LABS}\n"
    
    ax6.text(0.1, 0.5, info_text, fontsize=10, family='monospace',
            verticalalignment='center')
    
    plt.suptitle(f'Summary - {tag.upper()}', fontsize=16, fontweight='bold')
    
    save_path = os.path.join(cfg.PLOT_DIR, f'summary_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def create_advanced_visualizations(
    model,
    dataset,
    risk_scores: np.ndarray,
    gene_importance_df: Optional[pd.DataFrame],
    cfg,
    tag: str = 'val'
):
    """
    Create advanced visualizations
    
    This function creates more specialized plots:
    - Gene expression heatmaps
    - Risk score correlations
    - Survival time distributions
    """
    print(f"\nCreating advanced visualizations for {tag}...")
    
    try:
        # 1. Gene importance heatmap
        if gene_importance_df is not None:
            plot_gene_importance_heatmap(gene_importance_df, cfg, tag)
        
        # 2. Risk score analysis
        plot_risk_score_analysis(risk_scores, dataset, cfg, tag)
        
        print("Advanced visualizations complete")
        
    except Exception as e:
        print(f"Advanced visualization error: {e}")
        import traceback
        traceback.print_exc()


def plot_gene_importance_heatmap(
    gene_importance_df: pd.DataFrame,
    cfg,
    tag: str,
    top_n: int = 50
):
    """Plot gene importance as heatmap"""
    if gene_importance_df is None or len(gene_importance_df) == 0:
        return
    
    top_genes = gene_importance_df.nlargest(top_n, 'abs_mean_importance')
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap data
    data = top_genes['abs_mean_importance'].values.reshape(-1, 1)
    
    sns.heatmap(data, ax=ax, cmap='YlOrRd', cbar_kws={'label': 'Importance'},
                yticklabels=top_genes['gene'].values, xticklabels=['Importance'])
    
    ax.set_title(f'Top {top_n} Gene Importance Heatmap', fontweight='bold', fontsize=14)
    plt.tight_layout()
    
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'gene_importance_heatmap_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_risk_score_analysis(
    risk_scores: np.ndarray,
    dataset,
    cfg,
    tag: str
):
    """Plot detailed risk score analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Distribution
    axes[0, 0].hist(risk_scores, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Risk Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Risk Score Distribution', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Q-Q plot
    from scipy import stats
    stats.probplot(risk_scores, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('Q-Q Plot', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Cumulative distribution
    sorted_scores = np.sort(risk_scores)
    cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
    axes[1, 0].plot(sorted_scores, cumulative, linewidth=2)
    axes[1, 0].set_xlabel('Risk Score')
    axes[1, 0].set_ylabel('Cumulative Probability')
    axes[1, 0].set_title('Cumulative Distribution', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Statistics
    axes[1, 1].axis('off')
    stats_text = "Risk Score Statistics\n" + "="*40 + "\n\n"
    stats_text += f"Mean: {risk_scores.mean():.4f}\n"
    stats_text += f"Std: {risk_scores.std():.4f}\n"
    stats_text += f"Median: {np.median(risk_scores):.4f}\n"
    stats_text += f"Min: {risk_scores.min():.4f}\n"
    stats_text += f"Max: {risk_scores.max():.4f}\n"
    stats_text += f"25th percentile: {np.percentile(risk_scores, 25):.4f}\n"
    stats_text += f"75th percentile: {np.percentile(risk_scores, 75):.4f}\n"
    
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                   verticalalignment='center')
    
    plt.suptitle(f'Risk Score Analysis - {tag.upper()}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(cfg.PLOT_DIR, f'risk_score_analysis_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

def plot_gene_signed_importance_and_distribution(
    gene_importance_df: pd.DataFrame,
    cfg,
    tag: str = "val",
    top_n: int = 30
):

    if gene_importance_df is None or len(gene_importance_df) == 0:
        print("[plot_gene_signed_importance_and_distribution] No gene importance data.")
        return

    df = gene_importance_df.copy()

    top_df = df.sort_values("abs_mean_importance", ascending=False).head(top_n).iloc[::-1]  # 反转便于从上到下

    colors = ["tab:red" if v > 0 else "tab:blue" for v in top_df["mean_importance"]]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [2, 1]}
    )

    ax1.barh(top_df["gene"], top_df["mean_importance"], color=colors)
    ax1.axvline(0.0, linestyle="--", color="k", linewidth=1)
    ax1.set_xlabel("Signed Importance (IG)", fontsize=12)
    ax1.set_title(f"Top {top_n} Genes by Importance", fontweight="bold", fontsize=14)
    ax1.grid(True, axis="x", alpha=0.3)

    vals = df["mean_importance"].values
    ax2.hist(vals, bins=60, color="purple", alpha=0.7)
    ax2.axvline(0.0, linestyle="--", color="red", linewidth=1.5, label="Neutral")

    mean_val = np.mean(vals)
    median_val = np.median(vals)
    n_pos = np.sum(vals > 0)
    n_neg = np.sum(vals < 0)
    n_tot = len(vals)
    txt = (
        f"Mean: {mean_val:.2e}\n"
        f"Median: {median_val:.2e}\n"
        f"Positive: {n_pos} ({n_pos / n_tot * 100:.1f}%)\n"
        f"Negative: {n_neg} ({n_neg / n_tot * 100:.1f}%)"
    )
    ax2.text(
        0.98,
        0.95,
        txt,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        fontsize=10,
    )
    ax2.set_xlabel("Signed Importance", fontsize=12)
    ax2.set_ylabel("Number of Genes", fontsize=12)
    ax2.set_title("Distribution of Gene Importance", fontweight="bold", fontsize=14)
    ax2.legend()

    plt.suptitle(f"Gene Importance (Signed) - {tag.upper()}", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(cfg.EXPLAIN_DIR, f"gene_signed_importance_{tag}.png")
    plt.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[plot_gene_signed_importance_and_distribution] Saved: {out_path}")


def plot_gene_spatial_map_from_ig(
    gene_df,
    coords,
    gene_names,
    cfg,
    tag: str = 'val',
    n_top: int = 8  # Reduced from 10 to avoid overlap
):
    from scipy.ndimage import gaussian_filter
    from matplotlib.lines import Line2D
    
    # Try to import adjustText, fallback to simple annotation if not available
    try:
        from adjustText import adjust_text
        _HAS_ADJUSTTEXT = True
    except ImportError:
        _HAS_ADJUSTTEXT = False
        print("  [WARN] adjustText not installed, labels may overlap")

    if gene_df is None or len(gene_df) == 0:
        print("[plot_gene_spatial_map_from_ig] Empty gene_df, skip.")
        return None

    # ------------------------------------------------------------------
    # 1. Build background heatmap from |IG|
    # ------------------------------------------------------------------
    H = int(coords[:, 1].max()) + 2
    W = int(coords[:, 0].max()) + 2

    heat = np.zeros((H, W), dtype=float)
    
    # Handle different column names
    if "gene" in gene_df.columns:
        gene_col = "gene"
    elif "gene_name" in gene_df.columns:
        gene_col = "gene_name"
    else:
        gene_col = gene_df.columns[0]
    
    if "abs_mean_importance" in gene_df.columns:
        abs_col = "abs_mean_importance"
    elif "abs_mean" in gene_df.columns:
        abs_col = "abs_mean"
    else:
        abs_col = "abs_mean_importance"
    
    if "mean_importance" in gene_df.columns:
        mean_col = "mean_importance"
    elif "mean_attr" in gene_df.columns:
        mean_col = "mean_attr"
    else:
        mean_col = "mean_importance"
    
    ig_dict = gene_df.set_index(gene_col)[abs_col].to_dict()

    for i, g in enumerate(gene_names):
        x, y = coords[i]
        x, y = int(x), int(y)
        if 0 <= y < H and 0 <= x < W:
            v = float(ig_dict.get(g, 0.0))
            heat[y, x] = v

    heat_smooth = gaussian_filter(heat, sigma=2)

    # ------------------------------------------------------------------
    # 2. Plot background
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 14))  # Larger figure

    im = ax.imshow(
        heat_smooth,
        cmap="viridis",
        interpolation="nearest",
        origin="upper",
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("IG magnitude", fontsize=13, fontweight="bold")

    # ------------------------------------------------------------------
    # 3. Select top positive and negative genes
    # ------------------------------------------------------------------
    df_sorted = gene_df.sort_values(mean_col, ascending=False)
    top_pos = df_sorted[df_sorted[mean_col] > 0].head(n_top).copy()

    df_sorted_neg = gene_df.sort_values(mean_col, ascending=True)
    top_neg = df_sorted_neg[df_sorted_neg[mean_col] < 0].head(n_top).copy()

    name_to_idx = {g: i for i, g in enumerate(gene_names)}

    # ------------------------------------------------------------------
    # 4. Annotate with adjustText (or simple annotation)
    # ------------------------------------------------------------------
    texts = []  
    scatter_points = []  # Store scatter points for adjustText
    
    def _annotate(df, point_color: str, marker_style: str):
        for _, row in df.iterrows():
            gname = str(row[gene_col])
            if gname not in name_to_idx:
                continue

            idx = name_to_idx[gname]
            x, y = coords[idx]
            x, y = float(x), float(y)

            ax.scatter(
                x, y,
                s=100,  # Slightly larger
                color=point_color,
                marker=marker_style,
                edgecolor="white",
                linewidth=2,
                zorder=5,
            )
            scatter_points.append((x, y))

            text = ax.text(
                x, y,
                gname,
                fontsize=7,  # Smaller font
                color="black",
                ha="center",
                va="center",
                bbox=dict(
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="gray",
                    linewidth=0.5,
                    pad=1.5,
                ),
                zorder=6,
            )
            texts.append(text)

    _annotate(top_pos, point_color="#D32F2F", marker_style="^")
    _annotate(top_neg, point_color="#1976D2", marker_style="v")

    # Apply adjustText if available
    if _HAS_ADJUSTTEXT and texts:
        adjust_text(
            texts,
            ax=ax,
            arrowprops=dict(
                arrowstyle="-",
                color="gray",
                lw=0.6,
                alpha=0.6
            ),
            expand_points=(2.0, 2.0),  # More expansion
            expand_text=(1.5, 1.5),   
            force_points=(1.0, 1.0),  # Stronger force
            force_text=(0.8, 0.8),     
            lim=1000,  # More iterations
            only_move={'points': 'y', 'texts': 'xy'},  # Allow more movement
        )

    # ------------------------------------------------------------------
    # 5. Final styling & legend
    # ------------------------------------------------------------------
    ax.set_title(
        f"Top Gene Positions on IG Map (Top {n_top} each)",
        fontsize=16,
        fontweight="bold",
        pad=15
    )
    ax.set_xlabel("X (pixel)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Y (pixel)", fontsize=13, fontweight="bold")

    ax.set_xlim(-5, W + 5)  
    ax.set_ylim(H + 5, -5)
    ax.grid(alpha=0.15, linestyle="--", linewidth=0.5)

    legend_elements = [
        Line2D([0], [0], marker="^", color="w",
               markerfacecolor="#D32F2F", markeredgecolor="white",
               markersize=11, label=f"Top {len(top_pos)} Risk (IG > 0)"),
        Line2D([0], [0], marker="v", color="w",
               markerfacecolor="#1976D2", markeredgecolor="white",
               markersize=11, label=f"Top {len(top_neg)} Protective (IG < 0)"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper right",
        fontsize=10,
        framealpha=0.95,
        edgecolor="gray"
    )

    plt.tight_layout()

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    save_path = os.path.join(cfg.EXPLAIN_DIR, f"gene_spatial_map_{tag}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[plot_gene_spatial_map_from_ig] Saved: {save_path}")
    return save_path


def plot_drug_effect_overall(
    attributions_df: pd.DataFrame,
    cfg,
    tag: str = "val"
):
    if attributions_df is None or len(attributions_df) == 0:
        print("[plot_drug_effect_overall] Empty attributions_df.")
        return

    df = attributions_df.copy()
    
    df = df[
        (df["modality"] == "Clinical") &
        (df["feature_name"] == "Drug")
    ].copy()

    if df.empty:
        print("[plot_drug_effect_overall] No Clinical-Drug attribution found.")
        return

    # ---- Map drug encoding → text labels ----
    if hasattr(cfg, "DRUG_CLASS_LABELS"):
        mapping = {i: name for i, name in enumerate(cfg.DRUG_CLASS_LABELS)}
        df["drug_class"] = df["drug"].round().astype(int).map(mapping)
    else:
        df["drug_class"] = df["drug"].round().astype(int).astype(str)

    df = df.dropna(subset=["drug_class"])

    # ---- Compute mean ± SEM per drug class ----
    stats = (
        df.groupby("drug_class")["attribution"]
        .agg(
            mean_importance="mean",
            std_importance="std",
            count="count"
        )
        .reset_index()
    )

    # Standard error
    stats["sem"] = stats["std_importance"] / np.sqrt(stats["count"])

    stats = stats.sort_values("mean_importance")

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        stats["drug_class"],
        stats["mean_importance"],
        xerr=stats["sem"],
        color=["tab:blue" if v < 0 else "tab:red" for v in stats["mean_importance"]],
        alpha=0.8,
        capsize=4
    )

    ax.axvline(0.0, linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("Mean Attribution (Clinical: Drug)\nSigned IG (negative = protective)", fontsize=12)
    ax.set_ylabel("Drug Combination", fontsize=12)
    ax.set_title(f"Overall Effect of Drug Combinations on Predicted Risk - {tag.upper()}",
                 fontsize=15, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(cfg.EXPLAIN_DIR, f"drug_effect_overall_{tag}.png")
    plt.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[plot_drug_effect_overall] Saved: {out_path}")



def plot_lab_importance_fixed(lab_importance_df: pd.DataFrame, cfg, tag: str = 'full', top_n: int = 10):
    """
    Visualize lab importance with proper positive/negative distinction
    
    Args:
        lab_importance_df: DataFrame with columns ['lab_test', 'mean_importance', 'abs_mean_importance']
        cfg: Configuration object
        tag: Dataset tag
        top_n: Number of top labs to show
    """
    print(f"\nPlotting lab importance (top {top_n})...")
    
    if len(lab_importance_df) == 0:
        print("  No lab data to plot")
        return
    
    # Sort by absolute importance and take top N
    df = lab_importance_df.sort_values('abs_mean_importance', ascending=False).head(top_n).copy()
    
    # Calculate dynamic figure size based on number of labs and label length
    max_label_len = df['lab_test'].str.len().max()
    fig_height = max(10, top_n * 0.5)  # Increased height
    fig_width = max(22, max_label_len * 0.15)  # Dynamic width based on label length
    
    # Create figure with 2 panels
    fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_height))
    
    # Reverse order for plotting (highest at top)
    df = df.iloc[::-1]
    
    # Panel 1: Absolute importance (always positive)
    ax1 = axes[0]
    bars1 = ax1.barh(range(len(df)), df['abs_mean_importance'],
                    color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax1.set_yticks(range(len(df)))
    ax1.set_yticklabels(df['lab_test'], fontsize=10, ha='right')
    ax1.set_xlabel('Absolute Importance', fontweight='bold', fontsize=13)
    ax1.set_title(f'Lab Importance Analysis (All {min(top_n, len(df))} Lab Types)', fontweight='bold', fontsize=14, pad=15)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add value labels (outside bars to avoid overlap)
    for i, val in enumerate(df['abs_mean_importance']):
        ax1.text(val + val*0.03, i, f'{val:.4f}', va='center', fontsize=9, fontweight='bold')
    
    # Panel 2: Signed importance (with direction)
    ax2 = axes[1]
    
    colors = ['#1f77b4' if x < 0 else '#d62728' for x in df['mean_importance']]
    
    bars2 = ax2.barh(range(len(df)), df['mean_importance'],
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax2.set_yticks(range(len(df)))
    ax2.set_yticklabels(df['lab_test'], fontsize=10, ha='right')
    ax2.axvline(0, color='black', linestyle='--', linewidth=2.5, alpha=0.8)
    ax2.set_xlabel('Signed Importance (Attribution)', fontweight='bold', fontsize=13)
    ax2.set_title('Risk Direction (Blue=Protective/-, Red=Risk/+)', fontweight='bold', fontsize=14, pad=15)
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add value labels (smart positioning to avoid overlap)
    for i, val in enumerate(df['mean_importance']):
        abs_val = abs(val)
        # Position outside bar
        if val < 0:
            x_pos = val - abs_val*0.05
            ha = 'right'
        else:
            x_pos = val + abs_val*0.05
            ha = 'left'
        
        sign = '+' if val > 0 else ''
        ax2.text(x_pos, i, f'{sign}{val:.4f}', va='center', ha=ha, 
                fontsize=9, fontweight='bold')
    
    # Overall title
    plt.suptitle(f'Lab Importance Analysis', fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'lab_importance_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved: {save_path}")
    
    # Print summary
    print("\n  Lab Importance Summary:")
    print("  " + "="*80)
    print(f"  {'Lab Test':<45s} {'Signed':>10s} {'Absolute':>10s} {'Direction':>12s}")
    print("  " + "="*80)
    
    for _, row in lab_importance_df.sort_values('abs_mean_importance', ascending=False).head(20).iterrows():
        sign = '+' if row['mean_importance'] > 0 else ''
        direction = '↑ Risk' if row['mean_importance'] > 0 else '↓ Protect'
        print(f"  {row['lab_test']:<45s} {sign}{row['mean_importance']:>9.4f} {row['abs_mean_importance']:>9.4f}  {direction}")


def plot_drug_combination_effects(attributions_df: pd.DataFrame, cfg, tag: str = 'full'):
    """
    Analyze drug combination effects on model predictions
    No age grouping - just overall drug effects
    
    Args:
        attributions_df: Attribution DataFrame with 'drug' and 'attribution' columns
        cfg: Configuration object
        tag: Dataset tag for filename
    """
    print("\nAnalyzing drug combination effects...")
    
    # Filter and validate
    df = attributions_df.copy()
    
    if 'drug' not in df.columns or 'attribution' not in df.columns:
        print("  Missing required columns: drug or attribution")
        return
    
    # Remove invalid rows
    df = df.dropna(subset=['drug', 'attribution'])
    
    if len(df) == 0:
        print("  No valid data for drug analysis")
        return
    
    # Map drug codes to names
    if hasattr(cfg, 'DRUG_CLASS_LABELS'):
        drug_mapping = {i: name for i, name in enumerate(cfg.DRUG_CLASS_LABELS)}
        df['drug_class'] = df['drug'].round().astype(int).map(drug_mapping)
        df = df.dropna(subset=['drug_class'])
    else:
        df['drug_class'] = df['drug'].round().astype(int).astype(str)
    
    if len(df) == 0:
        print("  No data after drug mapping")
        return
    
    # Aggregate by drug combination
    drug_stats = df.groupby('drug_class')['attribution'].agg([
        ('mean_attribution', 'mean'),
        ('median_attribution', 'median'),
        ('std_attribution', 'std'),
        ('n_patients', 'count')
    ]).reset_index()
    
    drug_stats = drug_stats.sort_values('mean_attribution', ascending=True)
    
    # Calculate dynamic figure size based on drug names
    max_label_len = drug_stats['drug_class'].str.len().max()
    n_drugs = len(drug_stats)
    fig_height = max(10, n_drugs * 0.6)
    fig_width = max(22, max_label_len * 0.2)
    
    # Create figure with increased size
    fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_height))
    
    # Panel 1: Mean attribution by drug combination
    ax1 = axes[0]
    
    # CORRECTED: Blue = Negative = Protective, Red = Positive = Risk
    colors = ['#1f77b4' if x < 0 else '#d62728' for x in drug_stats['mean_attribution']]
    
    bars = ax1.barh(range(len(drug_stats)), drug_stats['mean_attribution'],
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax1.set_yticks(range(len(drug_stats)))
    ax1.set_yticklabels(drug_stats['drug_class'], fontsize=9, ha='right')
    ax1.axvline(0, color='black', linestyle='--', linewidth=2.5, alpha=0.8)
    ax1.set_xlabel('Mean Attribution (Blue=Protective/-, Red=Risk/+)', fontweight='bold', fontsize=13)
    ax1.set_title('Drug Combination Effects on Survival', fontweight='bold', fontsize=14, pad=15)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add value labels (smart positioning)
    for i, val in enumerate(drug_stats['mean_attribution']):
        abs_val = abs(val)
        # Position outside bar to avoid overlap
        if val < 0:
            x_pos = val - abs_val*0.08
            ha = 'right'
        else:
            x_pos = val + abs_val*0.08
            ha = 'left'
        
        sign = '+' if val > 0 else ''
        ax1.text(x_pos, i, f'{sign}{val:.4f}', va='center', ha=ha, 
                fontsize=8, fontweight='bold')
    
    # Panel 2: Patient counts per drug combination
    ax2 = axes[1]
    bars = ax2.barh(range(len(drug_stats)), drug_stats['n_patients'],
                    color='mediumpurple', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax2.set_yticks(range(len(drug_stats)))
    ax2.set_yticklabels(drug_stats['drug_class'], fontsize=9, ha='right')
    ax2.set_xlabel('Number of Patients', fontweight='bold', fontsize=13)
    ax2.set_title('Patient Distribution by Drug', fontweight='bold', fontsize=14, pad=15)
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add value labels (outside bars)
    max_patients = drug_stats['n_patients'].max()
    for i, val in enumerate(drug_stats['n_patients']):
        x_pos = val + max_patients*0.02
        ax2.text(x_pos, i, f'{int(val)}', va='center', fontsize=8, fontweight='bold')
    
    plt.suptitle(f'Drug Combination Analysis (Total Patients: {attributions_df["patient_id"].nunique()})',
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'drug_combination_effects_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved: {save_path}")
    
    # Print summary
    print("\n  Drug Combination Effects Summary:")
    print("  " + "="*80)
    print(f"  {'Drug Combination':<50s} {'Attribution':>12s} {'Patients':>10s} {'Direction':>10s}")
    print("  " + "="*80)
    
    for _, row in drug_stats.iterrows():
        sign = '+' if row['mean_attribution'] > 0 else ''
        direction = '↑ Risk' if row['mean_attribution'] > 0 else '↓ Protect'
        print(f"  {row['drug_class']:<50s} {sign}{row['mean_attribution']:>11.4f} {int(row['n_patients']):>10d}  {direction}")
    
    return drug_stats
    
    # Print summary
    print("\n  Drug Combination Effects Summary:")
    print("  " + "="*70)
    for _, row in drug_stats.iterrows():
        sign = '+' if row['mean_attribution'] > 0 else ''
        print(f"  {row['drug_class']:45s}: {sign}{row['mean_attribution']:8.4f} (n={int(row['n_patients'])})")
    
    return drug_stats



def plot_lab_importance_counterfactual(lab_importance_df, cfg, tag='val', top_n=15):
    """
    Visualize lab counterfactual importance with hazard-style delta and neutral handling
    
    Uses three colors:
    - Red: Increases risk (positive delta)
    - Blue: Decreases risk (negative delta, rare)
    - Gray: Neutral (abs delta < threshold)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    if lab_importance_df is None or len(lab_importance_df) == 0:
        print("[plot_lab_importance_counterfactual] Empty data, skip.")
        return None
    
    df = lab_importance_df.copy()
    
    # Handle different column names
    if 'delta_hazard' not in df.columns and 'mean_delta' in df.columns:
        df['delta_hazard'] = df['mean_delta']
    
    if 'abs_importance' not in df.columns:
        df['abs_importance'] = df['delta_hazard'].abs()
    
    if 'direction' not in df.columns:
        def get_direction(delta, threshold=0.001):
            if abs(delta) < threshold:
                return "Neutral"
            return "↑ Risk" if delta > 0 else "↓ Protect"
        df['direction'] = df['delta_hazard'].apply(get_direction)
    
    df_sorted = df.sort_values('abs_importance', ascending=False).head(top_n)
    df_sorted = df_sorted.sort_values('delta_hazard', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    labs = df_sorted['lab_name'].values
    deltas = df_sorted['delta_hazard'].values
    directions = df_sorted['direction'].values
    
    # Color mapping
    color_map = {
        '↑ Risk': '#e74c3c',
        '↓ Protect': '#3498db',
        'Neutral': '#95a5a6'
    }
    colors = [color_map.get(d, '#95a5a6') for d in directions]
    
    y_pos = np.arange(len(labs))
    bars = ax.barh(y_pos, deltas, color=colors, alpha=0.85, 
                   edgecolor='black', linewidth=1.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labs, fontsize=11, fontweight='medium')
    ax.set_xlabel('Δ Hazard (20th → 80th percentile)', fontweight='bold', fontsize=13)
    ax.set_title('Lab Value Importance: Counterfactual Risk Analysis',
                 fontweight='bold', fontsize=14, pad=15)
    ax.axvline(0, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    # Add value labels - smart positioning to avoid overlap
    for i, (lab, val, direction) in enumerate(zip(labs, deltas, directions)):
        if direction != 'Neutral':
            # For significant values, place inside or outside based on magnitude
            if abs(val) > 0.008:
                x_pos = val - (0.002 if val > 0 else -0.002)
                ha = 'right' if val > 0 else 'left'
                color = 'white'
                bbox_props = dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7)
            else:
                x_pos = val + (0.002 if val > 0 else -0.002)
                ha = 'left' if val > 0 else 'right'
                color = 'black'
                bbox_props = None
            
            ax.text(x_pos, i, f'{val:+.4f}', va='center', ha=ha,
                   fontweight='bold', fontsize=10, color=color, bbox=bbox_props)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', edgecolor='black', label='↑ Increases Risk'),
        Patch(facecolor='#3498db', edgecolor='black', label='↓ Decreases Risk'),
        Patch(facecolor='#95a5a6', edgecolor='black', label='Neutral (|Δ| < 0.001)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'lab_importance_{tag}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")
    return save_path

def plot_lab_gradient_direction(lab_gradient_df, cfg, tag='val', top_n=10):
    """
    Plot lab gradient direction. Can use either gradient or mean_delta column.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    if lab_gradient_df is None or len(lab_gradient_df) == 0:
        print("[plot_lab_gradient_direction] Empty data, skip.")
        return None
    
    df = lab_gradient_df.copy()
    
    # Handle different column names - use mean_delta if gradient not available
    if 'gradient' not in df.columns:
        if 'mean_delta' in df.columns:
            df['gradient'] = df['mean_delta']
        elif 'delta_hazard' in df.columns:
            df['gradient'] = df['delta_hazard']
        else:
            print("[plot_lab_gradient_direction] No gradient column found, skip.")
            return None
    
    if 'abs_gradient' not in df.columns:
        df['abs_gradient'] = df['gradient'].abs()
    
    # Select top labs
    df_sorted = df.sort_values('abs_gradient', ascending=False).head(top_n)
    df_sorted = df_sorted.sort_values('gradient', ascending=True)

    labs = df_sorted['lab_name'].values
    grads = df_sorted['gradient'].values

    fig, ax = plt.subplots(figsize=(12, 8))

    # Colors
    colors = ['#e74c3c' if g > 0 else '#3498db' for g in grads]

    y_pos = np.arange(len(labs))
    bars = ax.barh(y_pos, grads, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=1.5)

    # Axis labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labs, fontsize=11)
    ax.set_xlabel('Effect on Hazard (20th → 80th percentile)', fontweight='bold', fontsize=13)
    ax.set_title(
        f'Lab Value Effects: Risk vs Protective Factors\n(Red=Risk↑, Blue=Protective↓)',
        fontweight='bold', fontsize=14, pad=15
    )
    ax.axvline(0, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')

    # ---------- Smart label placement ----------
    xlim = ax.get_xlim()
    x_range = xlim[1] - xlim[0]
    margin = x_range * 0.015     # 1.5% margin
    inside_threshold = x_range * 0.10  # if bar is big enough → place inside

    for i, g in enumerate(grads):
        text = f'{g:+.4f}'

        # Skip tiny numbers
        if abs(g) < 1e-5:
            continue

        bar_size = abs(g)

        # --- 1. inside bar (only if bar is thick enough) ---
        if bar_size > inside_threshold:
            x_pos = g * 0.5
            ha = 'center'
            color = 'white'
            bbox = dict(boxstyle='round,pad=0.25', facecolor='black', alpha=0.75)
        else:
            # --- 2. outside placement ---
            color = 'black'
            bbox = None

            if g > 0:
                x_pos = g + margin
                ha = 'left'
                if x_pos > xlim[1] - margin:
                    x_pos = g - margin
                    ha = 'right'
            else:
                x_pos = g - margin
                ha = 'right'
                if x_pos < xlim[0] + margin:
                    x_pos = g + margin
                    ha = 'left'

        ax.text(
            x_pos, i, text,
            va='center', ha=ha,
            fontsize=10, fontweight='bold',
            color=color, bbox=bbox
        )
    # ---------- End label placement ----------

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', edgecolor='black', label='Risk Factor'),
        Patch(facecolor='#3498db', edgecolor='black', label='Protective Factor')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.95)

    plt.tight_layout()
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'lab_gradient_direction_{tag}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  Saved: {save_path}")
    return save_path

def plot_lab_dual_analysis(lab_importance_df, lab_gradient_df, cfg, tag='val', top_n=15):
    """
    Dual panel: Left=Counterfactual Δhazard, Right=Gradient Direction
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.gridspec import GridSpec
    
    top_labs = lab_importance_df.sort_values('abs_importance', ascending=False).head(top_n)['lab_name'].values
    
    df_cf = lab_importance_df[lab_importance_df['lab_name'].isin(top_labs)].copy()
    df_grad = lab_gradient_df[lab_gradient_df['lab_name'].isin(top_labs)].copy()
    
    df_cf = df_cf.sort_values('abs_importance', ascending=True)
    df_grad = df_grad.set_index('lab_name').loc[df_cf['lab_name'].values].reset_index()
    
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(1, 2, figure=fig, wspace=0.3)
    
    # Left panel: Counterfactual
    ax1 = fig.add_subplot(gs[0, 0])
    
    labs = df_cf['lab_name'].values
    deltas = df_cf['delta_hazard'].values
    directions = df_cf['direction'].values
    
    color_map = {
        '↑ Risk': '#e74c3c',
        '↓ Protect': '#3498db',
        'Neutral': '#95a5a6'
    }
    colors_cf = [color_map[d] for d in directions]
    
    y_pos = np.arange(len(labs))
    bars = ax1.barh(y_pos, deltas, color=colors_cf, alpha=0.85, 
                    edgecolor='black', linewidth=1.5)
    
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labs, fontsize=11, fontweight='medium')
    ax1.set_xlabel('Counterfactual Δhazard\n(Current Abnormality Risk Load)', 
                   fontweight='bold', fontsize=13)
    ax1.set_title('Panel A: Risk Contribution from Current Values', 
                  fontweight='bold', fontsize=14, pad=15)
    ax1.axvline(0, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax1.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    for i, (val, direction) in enumerate(zip(deltas, directions)):
        if direction != 'Neutral' and abs(val) > 0.002:
            x_pos = val + (0.001 if val > 0 else -0.001)
            ha = 'left' if val > 0 else 'right'
            ax1.text(x_pos, i, f'{val:+.4f}', va='center', ha=ha,
                    fontweight='bold', fontsize=9)
    
    # Right panel: Gradient
    ax2 = fig.add_subplot(gs[0, 1])
    
    grads = df_grad['gradient'].values
    
    colors_grad = ['#e74c3c' if g > 0 else '#3498db' for g in grads]
    
    bars = ax2.barh(y_pos, grads, color=colors_grad, alpha=0.85,
                    edgecolor='black', linewidth=1.5)
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labs, fontsize=11, fontweight='medium')
    ax2.set_xlabel('Gradient (∂hazard/∂lab)\n(Increase Direction Effect)', 
                   fontweight='bold', fontsize=13)
    ax2.set_title('Panel B: Risk vs Protective Factor Direction', 
                  fontweight='bold', fontsize=14, pad=15)
    ax2.axvline(0, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax2.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    for i, val in enumerate(grads):
        if abs(val) > 0.0002:
            x_pos = val + (0.0001 if val > 0 else -0.0001)
            ha = 'left' if val > 0 else 'right'
            ax2.text(x_pos, i, f'{val:+.4f}', va='center', ha=ha,
                    fontweight='bold', fontsize=9)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', edgecolor='black', label='Risk Factor (↑ → ↑ hazard)'),
        Patch(facecolor='#3498db', edgecolor='black', label='Protective Factor (↑ → ↓ hazard)')
    ]
    ax2.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.95)
    
    plt.suptitle('Lab Value Analysis: Risk Load vs Directional Effect',
                fontsize=16, fontweight='bold', y=0.98)
    
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'lab_dual_analysis_{tag}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")
    return save_path


def plot_drug_combination_effects(drug_df, cfg, tag='val'):
    """
    Visualize drug combination effects with improved label positioning
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    if drug_df is None or len(drug_df) == 0:
        print("[plot_drug_combination_effects] Empty data, skip.")
        return None
    
    df = drug_df.copy()
    
    # Handle different column names for drug
    if 'feature_name' in df.columns:
        drug_col = 'feature_name'
    elif 'drug_name' in df.columns:
        drug_col = 'drug_name'
    elif 'drug' in df.columns:
        if df['drug'].dtype in [int, np.int32, np.int64]:
            df['drug_name'] = df['drug'].apply(lambda x: cfg.DRUG_CLASS_LABELS[int(x)] if int(x) < len(cfg.DRUG_CLASS_LABELS) else f"Drug_{x}")
            drug_col = 'drug_name'
        else:
            drug_col = 'drug'
    else:
        print("  Warning: Missing required columns for drug visualization")
        return None
    
    # Handle different column names for shap value
    if 'shap_value' in df.columns:
        shap_col = 'shap_value'
    elif 'shap_drug' in df.columns:
        shap_col = 'shap_drug'
    else:
        print("  Warning: Missing shap value column")
        return None
    
    drug_agg = df.groupby(drug_col)[shap_col].agg(['mean', 'std', 'count']).reset_index()
    drug_agg = drug_agg.sort_values('mean', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    drugs = drug_agg[drug_col].values
    means = drug_agg['mean'].values
    stds = drug_agg['std'].values
    
    colors = ['#e74c3c' if m > 0 else '#3498db' for m in means]
    
    y_pos = np.arange(len(drugs))
    bars = ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=1.5, capsize=5, ecolor='gray')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(drugs, fontsize=11)
    ax.set_xlabel('SHAP Value (Impact on Hazard)', fontweight='bold', fontsize=13)
    ax.set_title('Drug Treatment Effects on Survival Risk',
                 fontweight='bold', fontsize=14, pad=15)
    ax.axvline(0, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    # Smart label positioning - avoid overlap and stay in frame
    xlim = ax.get_xlim()
    x_range = xlim[1] - xlim[0]
    
    for i, (drug, mean, std) in enumerate(zip(drugs, means, stds)):
        if abs(mean) > 0.001:
            # Determine if we should place label inside or outside
            bar_extent = abs(mean) + std
            
            # If bar + error bar is large enough, place inside
            if bar_extent > x_range * 0.15:
                # Inside placement
                x_pos = mean * 0.5
                ha = 'center'
                color = 'white'
                bbox_props = dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7)
            else:
                # Outside placement with margin check
                margin = x_range * 0.02
                if mean > 0:
                    x_pos = mean + std + margin
                    ha = 'left'
                    # Check if it would go out of frame
                    if x_pos > xlim[1] - x_range * 0.05:
                        x_pos = mean - margin
                        ha = 'right'
                else:
                    x_pos = mean - std - margin
                    ha = 'right'
                    # Check if it would go out of frame
                    if x_pos < xlim[0] + x_range * 0.05:
                        x_pos = mean + margin
                        ha = 'left'
                
                color = 'black'
                bbox_props = None
            
            ax.text(x_pos, i, f'{mean:+.4f}', va='center', ha=ha,
                   fontweight='bold', fontsize=10, color=color, bbox=bbox_props)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', edgecolor='black', label='Increases Risk'),
        Patch(facecolor='#3498db', edgecolor='black', label='Decreases Risk')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    save_path = os.path.join(cfg.EXPLAIN_DIR, f'drug_combination_effects_{tag}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"  Saved: {save_path}")
    return save_path

if __name__ == '__main__':
    pass