# -*- coding: utf-8 -*-
"""
Unified Visualization Module

Contains all plotting functions:
- Style configuration
- Training history plots
- Evaluation metrics plots
- Kaplan-Meier survival curves
- Explainability visualizations
"""

import json
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
from dataclasses import dataclass

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False


# =============================================================================
# Style Configuration
# =============================================================================
COLORS = {
    'risk': '#C0392B', 'protective': '#27AE60', 'neutral': '#7F8C8D',
    'primary': '#2C3E50', 'secondary': '#E74C3C', 'tertiary': '#3498DB',
    'quaternary': '#9B59B6', 'highlight': '#F39C12', 'multimodal': '#16A085',
    'high_risk': '#C0392B', 'low_risk': '#27AE60', 'ci_alpha': 0.15,
    'landmark': {6: '#E74C3C', 12: '#3498DB', 18: '#27AE60'},
    'palette': ['#2C3E50', '#E74C3C', '#3498DB', '#27AE60', '#F39C12',
                '#9B59B6', '#1ABC9C', '#E67E22', '#34495E', '#95A5A6']
}

TYPOGRAPHY = {'title': 16, 'label': 13, 'tick': 11, 'legend': 10, 'small': 9}
FIGURE = {'dpi': 600, 'linewidth': 2.0}
STYLE = {**COLORS, **FIGURE}


def _detect_landmarks_from_history(history: Dict, prefix: str = 'val_c_t') -> List[int]:
    """Auto-detect landmark t values from history keys (e.g., val_c_t6, val_c_t12)."""
    ts = []
    for k in history:
        if k.startswith(prefix):
            try:
                t = int(k[len(prefix):])
                ts.append(t)
            except ValueError:
                pass
    return sorted(ts) if ts else []


def set_publication_style() -> None:
    """Apply publication-quality matplotlib settings for scientific figures."""
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.titlesize': 16,
        'axes.titleweight': 'bold',
        'axes.labelsize': 13,
        'axes.labelweight': 'medium',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'axes.grid': False,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'legend.fontsize': 10,
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',
        'figure.dpi': 150,
        'figure.figsize': (8, 5),
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'lines.linewidth': 2.0,
        'lines.markersize': 6,
    })


def save_figure(fig: plt.Figure, path: Union[str, Path],
                formats: List[str] = ['png', 'pdf']) -> None:
    """Save figure in multiple formats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(path.with_suffix(f'.{fmt}'), dpi=600, bbox_inches='tight')


def format_pvalue(p: float) -> str:
    if p < 0.001: return 'p < 0.001'
    elif p < 0.01: return f'p = {p:.3f}'
    return f'p = {p:.2f}'


def format_ci(lo: float, hi: float) -> str:
    return f'[{lo:.2f}, {hi:.2f}]'


# =============================================================================
# Training History Visualization
# =============================================================================
def load_training_history(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Load training history from JSON."""
    with open(path, 'r') as f:
        data = json.load(f)
    history = {}
    for key, values in data.items():
        if isinstance(values, list) and len(values) > 0:
            if isinstance(values[0], (list, tuple)) and len(values[0]) == 2:
                history[key] = np.array([v[1] for v in values])
            else:
                history[key] = np.array(values)
    return history


def _normalize_history(history: Dict) -> Dict[str, np.ndarray]:
    """Convert raw MetricTracker format [(epoch, value), ...] to plain arrays.

    Accepts:
      - Already-processed dict with plain lists/arrays (no-op)
      - Raw tracker format with (epoch, value) tuples or [epoch, value] lists
    """
    out = {}
    for key, values in history.items():
        if isinstance(values, np.ndarray):
            if values.ndim == 2 and values.shape[1] == 2:
                out[key] = values[:, 1]
            else:
                out[key] = values
        elif isinstance(values, list) and len(values) > 0:
            first = values[0]
            if isinstance(first, (list, tuple)) and len(first) == 2:
                out[key] = np.array([v[1] for v in values])
            else:
                out[key] = np.array(values)
        else:
            out[key] = np.array(values) if values else np.array([])
    return out


def plot_training_history(
    history: Union[Dict, str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (13, 9),
    show_best: bool = True,
    monitor_metric: str = 'val_auc_1y_avg_landmarks'
) -> plt.Figure:
    """
 Create 4-panel training history figure.

 Panels:
   A. Training Loss
   B. Train & Val C-index
   C. Val AUC@1y (avg landmarks)
   D. Val Brier Score

 Args:
   history: Training history dict or path to JSON file
   output_dir: Directory to save figure (fallback)
   output_path: File path to save figure (preferred)
   figsize: Figure size
   show_best: If True, mark the best epoch with vertical lines
   monitor_metric: Metric used for determining best epoch
 """
    set_publication_style()
    if isinstance(history, (str, Path)):
        history = load_training_history(history)
    else:
        history = _normalize_history(history)

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    n_epochs = len(history.get('train_loss', []))
    epochs = np.arange(1, n_epochs + 1)

    # Find best epoch (1-indexed)
    best_epoch = None
    if show_best and n_epochs > 0:
        try:
            best_epoch = get_best_epoch(history, monitor_metric) + 1
        except Exception:
            best_epoch = None

    def add_best_marker(ax):
        if show_best and best_epoch is not None:
            ax.axvline(best_epoch, color=COLORS.get('highlight', 'gray'),
                       linestyle='--', linewidth=1.5, alpha=0.7,
                       label='Best epoch')

    # A: Training Loss
    ax = axes[0, 0]
    if 'train_loss' in history:
        ax.plot(epochs, history['train_loss'], color=COLORS['primary'], lw=2, label='Train')
    add_best_marker(ax)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('A. Training Loss', fontsize=TYPOGRAPHY['title'], fontweight='bold', loc='left')

    # B: Train & Val C-index (on same plot)
    ax = axes[0, 1]
    if 'train_c_index' in history:
        ax.plot(epochs, history['train_c_index'], color=COLORS['primary'], lw=2, label='Train')
    if 'val_c_overall_landmarks' in history:
        ax.plot(epochs, history['val_c_overall_landmarks'],
                color=COLORS['secondary'], lw=2, alpha=0.8, label='Val')
    ax.axhline(0.5, ls='--', color='gray', alpha=0.5)
    add_best_marker(ax)
    ax.set_xlabel('Epoch'); ax.set_ylabel('C-index')
    ax.set_ylim(0.5, 1.0)
    ax.set_title('B. C-index', fontsize=TYPOGRAPHY['title'], fontweight='bold', loc='left')
    ax.legend(loc='lower right', fontsize=TYPOGRAPHY['legend'])

    # C: Val AUC@1y (avg landmarks)
    ax = axes[1, 0]
    key = 'val_auc_1y_avg_landmarks'
    if key in history:
        ax.plot(epochs, history[key], color=COLORS['secondary'], lw=2)
    ax.axhline(0.5, ls='--', color='gray', alpha=0.5)
    add_best_marker(ax)
    ax.set_xlabel('Epoch'); ax.set_ylabel('AUC@1y')
    ax.set_ylim(0.5, 1.0)
    ax.set_title('C. Val AUC@1y (avg landmarks)', fontsize=TYPOGRAPHY['title'], fontweight='bold', loc='left')

    # D: Val Brier Score
    ax = axes[1, 1]
    key_brier = 'val_brier_score'
    if key_brier in history and len(history[key_brier]) > 0:
        brier_data = history[key_brier]
        ax.plot(epochs, brier_data, color='#E74C3C', lw=1.0, alpha=0.4, marker='.', markersize=3)
        rolling = pd.Series(brier_data).rolling(5, min_periods=1).mean().values
        ax.plot(epochs, rolling, color='#E74C3C', lw=2, label='5-epoch avg')
        add_best_marker(ax)
        brier_min = np.nanmin(brier_data)
        brier_max = np.nanmax(brier_data)
        margin = (brier_max - brier_min) * 0.1 + 0.005
        ax.set_ylim(max(0, brier_min - margin), brier_max + margin)
        ax.legend(fontsize=TYPOGRAPHY['legend'], loc='upper right')
    else:
        ax.text(0.5, 0.5, 'Brier score not recorded',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=11, color='gray')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Brier Score')
    ax.set_title('D. Val Brier Score', fontsize=TYPOGRAPHY['title'], fontweight='bold', loc='left')

    plt.tight_layout()

    # Save
    if output_path:
        save_figure(fig, output_path)
    elif output_dir:
        save_figure(fig, Path(output_dir) / 'training_history.png')

    # Console summary
    if show_best and best_epoch is not None:
        try:
            print(f"\n[training] Best epoch: {best_epoch}")
            if 'train_c_index' in history:
                print(f"  Train C-index: {history['train_c_index'][best_epoch-1]:.4f}")
            if 'val_c_overall_landmarks' in history:
                print(f"  Val C-index: {history['val_c_overall_landmarks'][best_epoch-1]:.4f}")
            if 'val_auc_1y_avg_landmarks' in history:
                print(f"  AUC@1y (avg): {history['val_auc_1y_avg_landmarks'][best_epoch-1]:.4f}")
            if 'val_brier_score' in history and len(history['val_brier_score']) > 0:
                print(f"  Brier score: {history['val_brier_score'][best_epoch-1]:.4f}")
        except Exception:
            pass

    return fig

def plot_metrics_vs_t(
    results: Dict[int, Dict[str, float]],
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """Create 4-panel figure showing metrics vs landmark time."""
    set_publication_style()
    t_list = sorted(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # C-index
    ax = axes[0, 0]
    c_vals = [results[t].get('c_index', 0.5) for t in t_list]
    ax.plot(t_list, c_vals, 'o-', color=COLORS['multimodal'], lw=2)
    ax.axhline(0.5, ls='--', color='gray', alpha=0.5)
    ax.set_xlabel('Landmark (months)'); ax.set_ylabel('C-index')
    ax.set_title('A. C-index', fontsize=TYPOGRAPHY['title'], fontweight='bold'); ax.set_ylim(0.45, 0.90)

    # AUC
    ax = axes[0, 1]
    auc_vals = [results[t].get('auc_1y', results[t].get('auc', 0.5)) for t in t_list]
    ax.plot(t_list, auc_vals, 's-', color=COLORS['secondary'], lw=2)
    ax.axhline(0.5, ls='--', color='gray', alpha=0.5)
    ax.set_xlabel('Landmark (months)'); ax.set_ylabel('AUC')
    ax.set_title('B. AUC', fontsize=TYPOGRAPHY['title'], fontweight='bold'); ax.set_ylim(0.45, 0.95)

    # Samples
    ax = axes[1, 0]
    n_samples = [results[t].get('n_samples', 0) for t in t_list]
    ax.bar(t_list, n_samples, color=COLORS['tertiary'], alpha=0.7)
    ax.set_xlabel('Landmark (months)'); ax.set_ylabel('Samples')
    ax.set_title('C. Sample Size', fontsize=TYPOGRAPHY['title'], fontweight='bold')

    # Event rate
    ax = axes[1, 1]
    ev_rates = [results[t].get('event_rate', 0) for t in t_list]
    ax.plot(t_list, ev_rates, '^-', color=COLORS['risk'], lw=2)
    ax.set_xlabel('Landmark (months)'); ax.set_ylabel('Event Rate')
    ax.set_title('D. Event Rate', fontsize=TYPOGRAPHY['title'], fontweight='bold'); ax.set_ylim(0, 1)

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_dynamic_metrics_vs_t(
    df: pd.DataFrame,
    cfg: Optional[object] = None,
    horizons: Optional[List[float]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    show_ci: bool = True,
    highlight_ts: Optional[List[int]] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Dict[str, plt.Figure]:
    """Plot per-t evaluation metrics vs t (months).

 This function matches the interface used by evaluate.py:
 plot_dynamic_metrics_vs_t(df, cfg, horizons=[...], output_dir=..., show_ci=..., highlight_ts=[...])

 Expected df columns (from evaluate_multi_t / evaluate_at_t):
 - t_month
 - c_index, c_index_lower, c_index_upper (optional CI)
 - n_samples, n_events, event_rate
 - auc_{H}d columns for each horizon in days (e.g., auc_365d, auc_730d)

 Returns a dict of matplotlib Figures and saves PNG+PDF into output_dir if provided.
 """
    if df is None or len(df) == 0:
        raise ValueError("Empty dataframe provided to plot_dynamic_metrics_vs_t().")

    df = df.copy()

    # Normalize t column
    if 't_month' not in df.columns:
        for c in ['t', 'landmark', 't_landmark', 'month']:
            if c in df.columns:
                df = df.rename(columns={c: 't_month'})
                break
    if 't_month' not in df.columns:
        raise ValueError(f"No t column found in df. Columns: {list(df.columns)}")

    # Ensure integer months (handles strings like '6', '6m', 't=6')
    s = df['t_month'].astype(str).str.extract(r'(\d+)')[0]
    df['t_month'] = pd.to_numeric(s, errors='coerce')
    df = df.dropna(subset=['t_month'])
    df['t_month'] = df['t_month'].astype(int)
    df = df.sort_values('t_month')

    if horizons is None:
        if cfg is not None and hasattr(cfg, 'HORIZONS_DAYS'):
            horizons = list(getattr(cfg, 'HORIZONS_DAYS'))
        else:
            horizons = [365.0, 730.0]

    if highlight_ts is None:
        highlight_ts = []

    out_dir = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    set_publication_style()
    figs: Dict[str, plt.Figure] = {}

    t = df['t_month'].values

    def _highlight(ax):
        for ht in highlight_ts or []:
            try:
                ax.axvline(int(ht), ls='--', lw=1, alpha=0.35, color=COLORS['neutral'])
            except Exception:
                pass

    # ---- C-index vs t ----
    if 'c_index' in df.columns:
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(t, df['c_index'].values, marker='o', lw=2, color=COLORS['multimodal'])
        if show_ci and 'c_index_lower' in df.columns and 'c_index_upper' in df.columns:
            ax.fill_between(
                t,
                df['c_index_lower'].values,
                df['c_index_upper'].values,
                alpha=COLORS.get('ci_alpha', 0.15),
                color=COLORS['multimodal'],
            )
        ax.axhline(0.5, ls='--', lw=1, alpha=0.5, color='gray')
        ax.set_xlabel('Observation window t (months)')
        ax.set_ylabel('C-index')
        ax.set_title('C-index vs t', fontweight='bold')
        ax.set_ylim(0.45, 0.95)
        _highlight(ax)
        plt.tight_layout()
        figs['cindex'] = fig
        if out_dir is not None:
            save_figure(fig, out_dir / 'cindex_vs_t.png')
            save_figure(fig, out_dir / 'cindex_vs_t.pdf')

    # ---- AUC vs t (per horizon) ----
    for h in horizons or []:
        try:
            h_int = int(h)
        except Exception:
            continue
        col = f'auc_{h_int}d'
        if col not in df.columns:
            continue

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(t, df[col].values, marker='s', lw=2, color=COLORS['secondary'])
        ax.axhline(0.5, ls='--', lw=1, alpha=0.5, color='gray')
        ax.set_xlabel('Observation window t (months)')
        ax.set_ylabel('AUC (IPCW)')
        ax.set_title(f'AUC@{h_int}d vs t', fontweight='bold')
        ax.set_ylim(0.45, 0.98)
        _highlight(ax)
        plt.tight_layout()
        figs[f'auc_{h_int}d'] = fig
        if out_dir is not None:
            save_figure(fig, out_dir / f'auc_{h_int}d_vs_t.png')
            save_figure(fig, out_dir / f'auc_{h_int}d_vs_t.pdf')

    # ---- Counts vs t ----
    if 'n_samples' in df.columns:
        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(t, df['n_samples'].values, alpha=0.7, color=COLORS['tertiary'], label='Samples')
        if 'n_events' in df.columns:
            ax.plot(t, df['n_events'].values, marker='^', lw=2, color=COLORS['risk'], label='Events')
        ax.set_xlabel('Observation window t (months)')
        ax.set_ylabel('Count')
        ax.set_title('Sample / Event counts vs t', fontweight='bold')
        _highlight(ax)
        ax.legend(frameon=False)
        plt.tight_layout()
        figs['counts'] = fig
        if out_dir is not None:
            save_figure(fig, out_dir / 'counts_vs_t.png')
            save_figure(fig, out_dir / 'counts_vs_t.pdf')

    return figs

def plot_benchmark_comparison(
    results: Union[Dict, pd.DataFrame],
    metric: str = 'c_index',
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """Create bar chart comparing models."""
    set_publication_style()

    if isinstance(results, pd.DataFrame):
        models = list(results['model'].unique()) if 'model' in results.columns else list(results.index)
        values = [results[results['model'] == m][metric].mean() if 'model' in results.columns
                  else results.loc[m, metric] for m in models]
    else:
        models = list(results.keys())
        values = [results[m].get(metric, 0) for m in models]

    sorted_idx = np.argsort(values)[::-1]
    models = [models[i] for i in sorted_idx]
    values = [values[i] for i in sorted_idx]
    colors = [COLORS['multimodal'] if 'ours' in str(m).lower() else COLORS['neutral'] for m in models]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(range(len(models)), values, color=colors)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
               f'{val:.3f}', ha='center', fontsize=9)
    ax.axhline(0.5, ls='--', color='gray', alpha=0.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title('Model Comparison', fontweight='bold')

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig


# =============================================================================
# Kaplan-Meier Visualization
# =============================================================================
@dataclass
class StratificationResult:
    threshold: float
    high_risk_mask: np.ndarray
    n_high: int
    n_low: int


def _load_thresholds_for_viz(thresholds_path: Optional[str]) -> Dict[int, float]:
    """Load thresholds from file using risk.py (single source of truth)."""
    if not thresholds_path or not Path(thresholds_path).exists():
        return {}
    try:
        from .risk import load_thresholds as _load
        thr_by_t, _meta, _raw = _load(thresholds_path)
        return thr_by_t
    except Exception:
        return {}


def _get_threshold_for_t(
    risks: np.ndarray, events: np.ndarray, times: np.ndarray,
    t: int, thresholds: Dict[int, float]
) -> float:
    """Get threshold for a given t, falling back to median if not available.

    Removed logrank search on val data (was data leakage).
    Only uses pre-computed thresholds from file, or median as fallback.
    """
    # Force numeric dtypes
    risks = np.asarray(risks, dtype=np.float64)
    valid = np.isfinite(risks)
    if valid.sum() < 2:
        return float(np.nanmedian(risks))

    # Use pre-computed threshold if available (from train split)
    if t in thresholds:
        return thresholds[t]

    # Nearest-t fallback from loaded thresholds
    if thresholds:
        nearest_t = min(thresholds.keys(), key=lambda k: abs(k - t))
        warnings.warn(
            f"t={t}: No exact threshold found, using nearest t={nearest_t} threshold.",
            stacklevel=2,
        )
        return thresholds[nearest_t]

    # Last resort: median split (no data leakage — purely distributional)
    return float(np.median(risks[valid]))


def _stratify_for_viz(
    risks: np.ndarray, events: np.ndarray, times: np.ndarray,
    t: int, thresholds: Dict[int, float],
    min_group_size: int = 5,
    prefer_median: bool = False,
) -> StratificationResult:
    """Stratify patients into high/low risk for visualization.

    If prefer_median=True (recommended for KM baseline), always uses median split
    to guarantee ~50/50 groups and maximum statistical power for log-rank test.

    Otherwise: uses loaded threshold, falling back to median if split is degenerate
    (either group < min_group_size OR imbalance ratio > 5:1).
    """
    n = len(risks)

    if prefer_median or n < 2 * min_group_size:
        # Median split guarantees ~50/50 balance
        th = float(np.median(risks))
        mask = risks >= th
        n_high, n_low = int(mask.sum()), int((~mask).sum())
        return StratificationResult(float(th), mask, n_high, n_low)

    th = _get_threshold_for_t(risks, events, times, t, thresholds)
    mask = risks >= th
    n_high, n_low = int(mask.sum()), int((~mask).sum())
    # A 5:1 check was silently reverting to median in nearly all cases,
    # making "optimal" and "median" KM plots identical.
    imbalance_ratio = max(n_high, n_low) / max(min(n_high, n_low), 1)
    if n_high < min_group_size or n_low < min_group_size or imbalance_ratio > 10.0:
        warnings.warn(
            f"t={t}: Threshold {th:.4f} gave imbalanced split "
            f"(n_high={n_high}, n_low={n_low}, ratio={imbalance_ratio:.1f}). "
            f"Falling back to median split.",
            stacklevel=2,
        )
        th = float(np.median(risks))
        mask = risks >= th
        n_high, n_low = int(mask.sum()), int((~mask).sum())

    return StratificationResult(float(th), mask, n_high, n_low)

def compute_km_stats(times: np.ndarray, events: np.ndarray, high_mask: np.ndarray,
                     max_hr: float = 100.0) -> Dict:
    """Compute log-rank p-value and hazard ratio.

    Uses penalized CoxPH (penalizer=0.1) to prevent HR divergence from
    quasi-complete separation.  HR is capped at ``max_hr`` for display.
    """
    stats = {'p_value': np.nan, 'hazard_ratio': np.nan, 'hr_ci_lower': np.nan, 'hr_ci_upper': np.nan}
    if not HAS_LIFELINES:
        return stats
    # Force numeric dtypes (int events for lifelines compatibility)
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.float64)
    events_int = np.nan_to_num(events, nan=0).astype(int)
    high_mask = np.asarray(high_mask, dtype=bool)

    # Need at least 1 sample in each group
    if high_mask.sum() < 1 or (~high_mask).sum() < 1:
        return stats

    try:
        result = logrank_test(times[high_mask], times[~high_mask], events_int[high_mask], events_int[~high_mask])
        stats['p_value'] = result.p_value
    except Exception:
        pass
    try:
        from lifelines import CoxPHFitter
        df = pd.DataFrame({
            'time': times,
            'event': events_int.astype(np.float64),
            'high_risk': high_mask.astype(np.float64)
        })
        # Penalizer prevents divergence with quasi-complete separation
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(df, 'time', 'event')
        raw_hr = np.exp(cph.params_['high_risk'])
        stats['hazard_ratio'] = min(raw_hr, max_hr)
        ci = cph.confidence_intervals_.loc['high_risk']
        stats['hr_ci_lower'] = min(np.exp(ci['95% lower-bound']), max_hr)
        stats['hr_ci_upper'] = min(np.exp(ci['95% upper-bound']), max_hr)
    except Exception:
        pass
    return stats


def plot_km_curve(
    times: np.ndarray, events: np.ndarray, risks: np.ndarray,
    t_landmark: int = 12, ax: Optional[plt.Axes] = None,
    thresholds: Optional[Dict[int, float]] = None,
    title: Optional[str] = None,
    time_unit: str = 'days',
    prefer_median: bool = False,
) -> Tuple[plt.Figure, plt.Axes, Dict]:
    """Plot single KM curve with risk stratification.

    Args:
        time_unit: 'days' or 'months'. If 'months', times are converted
                   from days to months (/30.44) for display.
        prefer_median: If True, always use median split for maximum statistical power.
    """
    set_publication_style()
    if not HAS_LIFELINES:
        raise RuntimeError("lifelines required")

    # ---- Robust dtype coercion (prevents lifelines "Values must be numeric") ----
    times = pd.to_numeric(pd.Series(times), errors='coerce').to_numpy(dtype=np.float64)
    events = pd.to_numeric(pd.Series(events), errors='coerce').to_numpy(dtype=np.float64)
    risks = pd.to_numeric(pd.Series(risks), errors='coerce').to_numpy(dtype=np.float64)

    # Drop any row with NaN in any of the three arrays
    valid = np.isfinite(times) & np.isfinite(events) & np.isfinite(risks)
    if valid.sum() < 10:
        raise ValueError(f"Too few valid samples ({valid.sum()}) after NaN/type filtering")
    times, events, risks = times[valid], events[valid].astype(int), risks[valid]

    # ---- Time unit conversion for display ----
    if time_unit == 'months':
        plot_times = times / 30.44
        time_label = 'Residual time from landmark (months)'
    else:
        plot_times = times
        time_label = 'Time (days)'

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.get_figure()

    if thresholds is None:
        thresholds = {}

    result = _stratify_for_viz(
        risks, events, times, t_landmark, thresholds,
        prefer_median=prefer_median
    )
    mask = result.high_risk_mask

    # Validate both groups have enough samples for KMF
    if result.n_high < 2 or result.n_low < 2:
        ax.text(
            0.5, 0.5,
            f't={t_landmark}: degenerate split\n(n_high={result.n_high}, n_low={result.n_low})',
            transform=ax.transAxes, ha='center', va='center', fontsize=10
        )
        stats = {
            'p_value': np.nan,
            'hazard_ratio': np.nan,
            'threshold': result.threshold,
            'n_high': result.n_high,
            'n_low': result.n_low,
        }
        return fig, ax, stats

    kmf_high, kmf_low = KaplanMeierFitter(), KaplanMeierFitter()
    kmf_high.fit(plot_times[mask], events[mask], label='High Risk')
    kmf_low.fit(plot_times[~mask], events[~mask], label='Low Risk')

    kmf_high.plot_survival_function(
        ax=ax, color=COLORS['high_risk'], lw=2, ci_alpha=0.15
    )
    kmf_low.plot_survival_function(
        ax=ax, color=COLORS['low_risk'], lw=2, ci_alpha=0.15
    )

    stats = compute_km_stats(plot_times, events, mask)
    ax.text(
        0.98, 0.02,
        f"{format_pvalue(stats['p_value'])}\nHR={stats['hazard_ratio']:.2f}",
        transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    ax.set_xlabel(time_label)
    ax.set_ylabel('Survival Probability')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(left=0)

    if title:
        ax.set_title(title, fontweight='bold')

    handles = [
        mpatches.Patch(color=COLORS['high_risk'], label=f'High (n={result.n_high})'),
        mpatches.Patch(color=COLORS['low_risk'], label=f'Low (n={result.n_low})')
    ]
    ax.legend(handles=handles, loc='lower left')

    ax.tick_params(axis='x', pad=4)

    stats.update({
        'threshold': result.threshold,
        'n_high': result.n_high,
        'n_low': result.n_low
    })
    return fig, ax, stats


def plot_km_multi_landmark(
    predictions_by_t: Dict[int, Dict],
    landmarks: Optional[List[int]] = None,
    output_path: Optional[Union[str, Path]] = None,
    thresholds_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 5),
    time_unit: str = 'days',
    prefer_median: bool = False,
) -> Tuple[plt.Figure, Dict[int, Dict]]:
    """Create multi-panel KM comparison.
    Added prefer_median flag. When True, uses median split for all landmarks
    to guarantee balanced groups and maximum log-rank power.
    """
    set_publication_style()

    if landmarks is None or len(landmarks) == 0:
        raise ValueError('No landmarks to plot (landmarks list is empty). Check t_landmarks filtering and risk/time/event column names.')
    n = len(landmarks)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    loaded_thresholds = _load_thresholds_for_viz(thresholds_path)
    all_stats = {}

    for ax, t in zip(axes, landmarks):
        if t not in predictions_by_t:
            ax.text(0.5, 0.5, f'No data for t={t}', transform=ax.transAxes, ha='center')
            continue
        data = predictions_by_t[t]
        try:
            split_label = "median" if prefer_median else "optimal"
            _, _, stats = plot_km_curve(
                np.array(data['times']), np.array(data['events']), np.array(data['risks']),
                t, ax=ax, thresholds=loaded_thresholds,
                title=f'Landmark Prediction (t = {t} Months)',
                time_unit=time_unit,
                prefer_median=prefer_median)
            stats['split_method'] = split_label
            all_stats[t] = stats
        except Exception as e:
            ax.text(0.5, 0.5, f't={t}: {e}', transform=ax.transAxes, ha='center',
                    va='center', fontsize=8, wrap=True)
            all_stats[t] = {'error': str(e)}

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig, all_stats


# =============================================================================
# Explainability Visualization
# =============================================================================
def plot_gene_importance(
    gene_df: pd.DataFrame,
    pixel_attribution: Optional[np.ndarray] = None,
    gene_mapper: Optional[Any] = None,
    output_path: Optional[Union[str, Path]] = None,
    gsea_results: Optional[pd.DataFrame] = None,
    top_n: int = 20,
    figsize: Tuple[int, int] = (16, 12)
) -> plt.Figure:
    """
 Create publication-quality 4-panel gene importance figure.

 Compatibility:
 - Older code: plot_gene_importance(gene_df, top_n=..., output_path=...)
 - New notebook: plot_gene_importance(gene_df, pixel_attribution=..., gene_mapper=..., gsea_results=...)

 Panels:
 A. Top genes by |importance|
 B. Pixel attribution heatmap (if provided) else importance distribution
 C. DeepInsight spatial map (if coords available) else cumulative curve
 D. GSEA summary (if provided) else risk/protective counts
 """
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    df = gene_df.copy()

    # Normalize columns
    if 'gene' not in df.columns:
        # try a few common alternatives
        for c in ['Hugo_Symbol', 'symbol', 'feature', 'name']:
            if c in df.columns:
                df = df.rename(columns={c: 'gene'})
                break
    if 'importance' not in df.columns:
        if 'attribution' in df.columns:
            df['importance'] = df['attribution'].abs()
        elif 'abs_importance' in df.columns:
            df['importance'] = df['abs_importance']
        else:
            # fallback: pick first numeric column
            num_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
            if len(num_cols) > 0:
                df['importance'] = df[num_cols[0]].abs()
            else:
                df['importance'] = 0.0

    if 'attribution' not in df.columns:
        # create a signed column if we only have magnitude (unknown sign)
        df['attribution'] = df['importance']

    if 'direction' not in df.columns:
        df['direction'] = np.where(df['attribution'] > 0, 'risk', 'protective')

    df_top = df.nlargest(top_n, 'importance')

    # -----------------------------
    # A: Top genes
    # -----------------------------
    ax = axes[0, 0]
    colors = [COLORS['risk'] if d == 'risk' else COLORS['protective'] for d in df_top['direction']]
    ax.barh(range(len(df_top)), df_top['importance'], color=colors)
    ax.set_yticks(range(len(df_top)))
    ax.set_yticklabels(df_top['gene'].astype(str), fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('|Importance|', fontsize=TYPOGRAPHY['label'])
    ax.set_title(f'A. Top {top_n} genes', fontsize=TYPOGRAPHY['title'], fontweight='bold', loc='left')

    # -----------------------------
    # B: Pixel attribution heatmap OR distribution
    # -----------------------------
    ax = axes[0, 1]
    if pixel_attribution is not None:
        arr = np.asarray(pixel_attribution)
        # squeeze to 2D
        arr = np.squeeze(arr)
        if arr.ndim == 3:
            # average channels if needed
            arr = arr.mean(axis=0) if arr.shape[0] in (1, 3) else arr.mean(axis=-1)
        if arr.ndim != 2:
            # fallback to distribution
            pixel_attribution = None
        else:
            im = ax.imshow(arr, aspect='auto', interpolation='nearest', cmap='coolwarm')
            ax.set_title('B. Pixel attribution', fontweight='bold', loc='left')
            ax.set_xticks([]); ax.set_yticks([])
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Signed attribution', fontsize=TYPOGRAPHY['label'])

    if pixel_attribution is None:
        ax.hist(df['importance'], bins=50, color=COLORS['tertiary'], alpha=0.7)
        ax.axvline(df_top['importance'].min(), ls='--', color=COLORS['risk'])
        ax.set_xlabel('|Importance|'); ax.set_ylabel('Count')
        ax.set_title('B. Importance distribution', fontweight='bold', loc='left')

    # -----------------------------
    # C: Spatial map OR cumulative curve
    # -----------------------------
    ax = axes[1, 0]

    spatial_df = None
    if (('x' in df.columns and 'y' in df.columns) and df[['x', 'y']].notnull().any().any()):
        spatial_df = df[['gene', 'attribution', 'importance', 'x', 'y', 'direction']].copy()
    elif gene_mapper is not None and pixel_attribution is not None and hasattr(gene_mapper, 'map_to_genes'):
        try:
            arr = np.asarray(pixel_attribution)
            arr = np.squeeze(arr)
            if arr.ndim == 3:
                arr = arr.mean(axis=0) if arr.shape[0] in (1, 3) else arr.mean(axis=-1)
            if arr.ndim == 2:
                spatial_df = gene_mapper.map_to_genes(arr)
                if spatial_df is not None and len(spatial_df) > 0:
                    # align naming
                    spatial_df['attribution'] = spatial_df.get('importance', 0.0)
                    spatial_df['importance'] = spatial_df.get('abs_importance', spatial_df['attribution'].abs())
                    spatial_df['direction'] = np.where(spatial_df['attribution'] > 0, 'risk', 'protective')
        except Exception:
            spatial_df = None

    if spatial_df is not None and len(spatial_df) > 0 and 'x' in spatial_df.columns and 'y' in spatial_df.columns:
        # plot all genes lightly, then highlight top
        x = spatial_df['x'].to_numpy()
        y = spatial_df['y'].to_numpy()
        a = spatial_df['attribution'].to_numpy()
        ax.scatter(x, y, s=8, alpha=0.20, c=a, cmap='coolwarm', linewidths=0)
        top_sp = spatial_df.nlargest(min(top_n, len(spatial_df)), 'importance')
        ax.scatter(top_sp['x'], top_sp['y'], s=40, edgecolors='k', facecolors='none', linewidths=0.8, alpha=0.9)
        ax.set_title('C. DeepInsight spatial map', fontweight='bold', loc='left')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.invert_yaxis()
    else:
        sorted_df = df.sort_values('importance', ascending=False)
        cumsum = np.cumsum(sorted_df['importance']) / max(sorted_df['importance'].sum(), 1e-12)
        ax.plot(np.arange(1, len(cumsum) + 1), cumsum, color=COLORS['primary'], lw=2)
        ax.axhline(0.8, ls='--', color='gray')
        ax.set_xlabel('Number of genes'); ax.set_ylabel('Cumulative importance')
        ax.set_title('C. Cumulative curve', fontweight='bold', loc='left')
        ax.set_xlim(0, min(500, len(cumsum)))

    # -----------------------------
    # D: GSEA summary OR category counts
    # -----------------------------
    ax = axes[1, 1]
    if gsea_results is not None and isinstance(gsea_results, pd.DataFrame) and len(gsea_results) > 0:
        gr = gsea_results.copy()

        # identify pathway names
        if 'Term' in gr.columns:
            names = gr['Term'].astype(str)
        elif gr.index is not None:
            names = gr.index.astype(str)
        else:
            names = pd.Series([f'pathway_{i}' for i in range(len(gr))])

        # identify NES column
        nes_col = None
        for c in ['NES', 'nes', 'Normalized Enrichment Score', 'normalized_enrichment_score']:
            if c in gr.columns:
                nes_col = c
                break

        if nes_col is None:
            # fallback: first numeric column
            num_cols = [c for c in gr.columns if np.issubdtype(gr[c].dtype, np.number)]
            nes_col = num_cols[0] if num_cols else None

        if nes_col is None:
            ax.text(0.5, 0.5, 'GSEA results: NES column not found', ha='center', va='center')
            ax.set_axis_off()
        else:
            nes = pd.to_numeric(gr[nes_col], errors='coerce')
            tmp = pd.DataFrame({'name': names, 'NES': nes}).dropna()

            pos = tmp[tmp['NES'] > 0].nlargest(6, 'NES')
            neg = tmp[tmp['NES'] < 0].nsmallest(6, 'NES')
            show = pd.concat([pos, neg], axis=0)
            show = show.sort_values('NES')

            colors = [COLORS['risk'] if v > 0 else COLORS['protective'] for v in show['NES']]
            ax.barh(range(len(show)), show['NES'], color=colors)
            ax.axvline(0, color='gray', lw=1)
            ax.set_yticks(range(len(show)))
            ax.set_yticklabels(show['name'].astype(str), fontsize=9)
            ax.set_xlabel('NES')
            ax.set_title('D. GSEA summary', fontweight='bold', loc='left')
    else:
        n_risk = int((df['direction'] == 'risk').sum())
        n_prot = int((df['direction'] == 'protective').sum())
        ax.bar(['Risk', 'Protective'], [n_risk, n_prot], color=[COLORS['risk'], COLORS['protective']])
        ax.set_ylabel('Count')
        ax.set_title('D. Categories', fontweight='bold', loc='left')

    fig.suptitle('Gene importance analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)
    return fig

def plot_lab_effects(
    lab_effects: Union[Dict[str, float], pd.DataFrame],
    lab_names: Optional[List[str]] = None,
    top_n: int = 15,
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
 Plot lab value effects (signed).

 Compatibility:
 - New notebook calls: plot_lab_effects(lab_effects=dict, lab_names=[...], output_path=...)
 - Older code calls: plot_lab_effects(lab_df=DataFrame, top_n=..., output_path=...)

 Args:
 lab_effects: dict {lab_name: signed_effect} OR a DataFrame with columns
 like ['lab','signed_effect'] / ['feature','effect'].
 lab_names: optional display ordering (list of lab names)
 top_n: number of labs to show (by |effect|)
 output_path: file path to save
 figsize: figure size
 """
    set_publication_style()

    if isinstance(lab_effects, dict):
        df = pd.DataFrame({'lab': list(lab_effects.keys()), 'effect': list(lab_effects.values())})
    else:
        df = lab_effects.copy()
        # normalize column names
        if 'effect' not in df.columns:
            if 'signed_effect' in df.columns:
                df = df.rename(columns={'signed_effect': 'effect'})
            elif df.shape[1] >= 2:
                df = df.rename(columns={df.columns[1]: 'effect'})
        if 'lab' not in df.columns:
            if 'feature' in df.columns:
                df = df.rename(columns={'feature': 'lab'})
            elif df.shape[1] >= 1:
                df = df.rename(columns={df.columns[0]: 'lab'})

    df['effect'] = pd.to_numeric(df['effect'], errors='coerce')
    df = df.dropna(subset=['effect'])
    df['abs'] = df['effect'].abs()

    # If lab_names provided, keep order; otherwise show top_n by abs effect
    if lab_names is not None and len(lab_names) > 0:
        order = [x for x in lab_names if x in set(df['lab'].astype(str))]
        if len(order) == 0:
            df_top = df.nlargest(top_n, 'abs')
        else:
            df_top = df.set_index(df['lab'].astype(str)).reindex(order).dropna(subset=['effect']).reset_index(drop=True)
            if len(df_top) > top_n:
                df_top = df_top.iloc[:top_n]
            # if too few, fill with strongest remaining
            if len(df_top) < top_n:
                rest = df[~df['lab'].astype(str).isin(set(df_top['lab'].astype(str)))].nlargest(top_n - len(df_top), 'abs')
                df_top = pd.concat([df_top, rest], axis=0)
    else:
        df_top = df.nlargest(top_n, 'abs')

    fig, ax = plt.subplots(figsize=figsize)
    colors = [COLORS['risk'] if v > 0 else COLORS['protective'] for v in df_top['effect']]
    ax.barh(range(len(df_top)), df_top['effect'], color=colors)
    ax.axvline(0, color='gray', lw=1)
    ax.set_yticks(range(len(df_top)))
    ax.set_yticklabels(df_top['lab'].astype(str))
    ax.invert_yaxis()
    ax.set_xlabel('Signed effect on risk')
    ax.set_title('Laboratory value effects', fontweight='bold')

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig

def plot_ablation_results(
    results: Dict[str, Dict[str, float]],
    metric: str = 'c_index',
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """Plot ablation study results."""
    set_publication_style()

    configs = list(results.keys())
    values = [results[c].get(metric, 0) for c in configs]
    stds = [results[c].get(f'{metric}_std', 0) for c in configs]

    sorted_idx = np.argsort(values)[::-1]
    configs = [configs[i] for i in sorted_idx]
    values = [values[i] for i in sorted_idx]
    stds = [stds[i] for i in sorted_idx]

    colors = [COLORS['multimodal'] if 'full' in c.lower() else COLORS['tertiary'] for c in configs]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(range(len(configs)), values, yerr=stds, color=colors, capsize=5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{val:.3f}', ha='center', fontsize=9)
    ax.axhline(0.5, ls='--', color='gray', alpha=0.5)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title('Ablation Study', fontweight='bold')

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig


# =============================================================================
# Paper-Ready Ablation & Benchmark Plots ()
# =============================================================================

def plot_ablation_delta_bar(
    df: pd.DataFrame,
    metric_col: str = 'c_index_delta',
    exp_col: str = 'experiment',
    output_path: Optional[Union[str, Path]] = None,
    n_boot: int = 1000,
    figsize: Tuple[int, int] = (12, 7)
) -> plt.Figure:
    """
 Plot ΔC-index bar chart with bootstrap 95% CI.

 Ablation visualization showing relative importance of each modality.

 Args:
     df: DataFrame with experiment and metric columns
     metric_col: Column name for delta metric
     exp_col: Column name for experiment labels
     output_path: Path to save figure
     n_boot: Number of bootstrap iterations
     figsize: Figure size
    """
    set_publication_style()

    records = []
    for exp_name, grp in df.groupby(exp_col):
        vals = grp[metric_col].dropna().values
        if len(vals) == 0:
            continue
        rng = np.random.RandomState(42)
        boot_means = []
        for _ in range(n_boot):
            idx = rng.choice(len(vals), size=len(vals), replace=True)
            boot_means.append(vals[idx].mean())
        boot_means = np.array(boot_means)
        records.append({
            'experiment': exp_name,
            'mean': vals.mean(),
            'ci_lower': np.percentile(boot_means, alpha * 100),
            'ci_upper': np.percentile(boot_means, (1 - alpha) * 100),
        })

    if not records:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        return fig

    ci_df = pd.DataFrame(records).sort_values('mean')

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(ci_df))

    colors = [COLORS['risk'] if v < -0.02 else
             (COLORS['neutral'] if v < 0 else COLORS['protective'])
             for v in ci_df['mean'].values]

    ax.barh(y_pos, ci_df['mean'].values, color=colors, alpha=0.85, edgecolor='white')

    xerr_lower = ci_df['mean'].values - ci_df['ci_lower'].values
    xerr_upper = ci_df['ci_upper'].values - ci_df['mean'].values
    ax.errorbar(ci_df['mean'].values, y_pos,
                xerr=[xerr_lower, xerr_upper],
                fmt='none', ecolor='black', capsize=4, capthick=1.2, linewidth=1.2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ci_df['experiment'].values)
    ax.axvline(0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xlabel('ΔC-index (vs Full Model)', fontsize=TYPOGRAPHY['label'])
    ax.set_title('Modality Ablation: ΔC-index with 95% Bootstrap CI',
                fontsize=TYPOGRAPHY['title'], fontweight='bold')

    for i, (_, row) in enumerate(ci_df.iterrows()):
        val = row['mean']
        ci_text = f"{val:.4f} [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
        x_pos = max(row['ci_upper'] + 0.003, 0.003) if val >= 0 else min(row['ci_lower'] - 0.003, -0.003)
        ha = 'left' if val >= 0 else 'right'
        ax.text(x_pos, i, ci_text, va='center', fontsize=TYPOGRAPHY['small'], ha=ha)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_benchmark_grouped_bar(
    df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    multimodal_results: Optional[Dict] = None,
    metrics: List[str] = None,
    figsize: Tuple[int, int] = None,
) -> plt.Figure:
    """
 Plot grouped bar chart: methods (x) vs metrics (grouped bars) across landmarks.

 Paper-ready benchmark comparison with multiple metrics.

 Args:
     df: DataFrame with columns [model, t, val_c, val_auc_1y, ...]
     output_path: Save path
     multimodal_results: Dict {t: {metric: value}} for our model
     metrics: Which metrics to plot (default: ['val_c', 'val_auc_1y'])
     figsize: Figure size
    """
    set_publication_style()

    if metrics is None:
        metrics = ['val_c']
        if 'val_auc_1y' in df.columns:
            metrics.append('val_auc_1y')

    landmarks = sorted(df['t'].unique())
    models = list(df['model'].unique())
    if multimodal_results:
        models.append('Multimodal (Ours)')

    n_metrics = len(metrics)
    n_landmarks = len(landmarks)

    if figsize is None:
        figsize = (max(10, n_landmarks * 3), 5 * n_metrics)

    fig, axes = plt.subplots(n_metrics, 1, figsize=figsize, squeeze=False)

    metric_labels = {
        'val_c': 'C-index',
        'val_auc_1y': 'AUC@1y',
        'val_auc_2y': 'AUC@2y',
    }

    for mi, metric in enumerate(metrics):
        ax = axes[mi, 0]
        x = np.arange(n_landmarks)
        n_models = len(models)
        width = 0.8 / n_models

        for i, model in enumerate(models):
            if model == 'Multimodal (Ours)' and multimodal_results:
                values = [multimodal_results.get(t, {}).get(metric, 0)
                         if isinstance(multimodal_results.get(t), dict)
                         else multimodal_results.get(t, 0)
                         for t in landmarks]
                color = COLORS['multimodal']
                edge = 'black'
                lw = 1.5
            else:
                model_data = df[df['model'] == model]
                values = []
                for t in landmarks:
                    t_data = model_data[model_data['t'] == t]
                    if len(t_data) > 0 and metric in t_data.columns:
                        v = t_data[metric].values[0]
                        values.append(v if not np.isnan(v) else 0)
                    else:
                        values.append(0)
                color = COLORS['palette'][i % len(COLORS['palette'])]
                edge = 'white'
                lw = 0.5

            offset = (i - n_models/2 + 0.5) * width
            ax.bar(x + offset, values, width, label=model if mi == 0 else None,
                  color=color, edgecolor=edge, linewidth=lw, alpha=0.85)

        ax.set_ylabel(metric_labels.get(metric, metric), fontsize=TYPOGRAPHY['label'])
        ax.set_xticks(x)
        ax.set_xticklabels([f't={t}' for t in landmarks])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, axis='y', alpha=0.3)

        if mi == 0:
            ax.set_title('Benchmark Comparison Across Landmarks',
                        fontsize=TYPOGRAPHY['title'], fontweight='bold')
            ax.legend(loc='lower right', fontsize=TYPOGRAPHY['legend'],
                     frameon=True, framealpha=0.8)

        if mi == n_metrics - 1:
            ax.set_xlabel('Landmark Time (months)', fontsize=TYPOGRAPHY['label'])

    plt.tight_layout()
    if output_path:
        save_figure(fig, output_path)
    return fig


# =============================================================================
# Additional KM Functions for Notebook Compatibility
# =============================================================================
def print_km_summary(stats: Dict[int, Dict]) -> None:
    """Print formatted summary of KM analysis results."""
    print("\n" + "=" * 100)
    print("KAPLAN-MEIER ANALYSIS SUMMARY")
    print("=" * 100)
    print(f"{'Landmark':<10} {'High Risk':<18} {'Low Risk':<18} {'Log-rank p':<14} {'Hazard Ratio (95% CI)':<28}")
    print("-" * 100)

    for t in sorted(stats.keys()):
        s = stats[t]
        if 'error' in s:
            print(f"t={t:2d}m      {'N/A':<18} {'N/A':<18} {'N/A':<14} {s['error']}")
        else:
            hr = s.get('hazard_ratio', np.nan)
            hr_lo = s.get('hr_ci_lower', np.nan)
            hr_hi = s.get('hr_ci_upper', np.nan)
            p = s.get('p_value', np.nan)

            hr_str = f"{hr:.2f} ({hr_lo:.2f}-{hr_hi:.2f})" if not np.isnan(hr) else "N/A"
            p_str = f"{p:.2e}" if p < 0.001 else f"{p:.4f}" if not np.isnan(p) else "N/A"

            n_high = s.get('n_high', 0)
            n_low = s.get('n_low', 0)

            print(f"t={t:2d}m      {n_high:<18} {n_low:<18} {p_str:<14} {hr_str}")

    print("=" * 100)


def plot_km_from_predictions(
    predictions: Union[pd.DataFrame, List],
    cfg=None,
    t_landmarks: Optional[List[int]] = None,
    thresholds_path: Optional[str] = None,
    save_path: Optional[str] = None,
    time_unit: str = 'months'
) -> Tuple[plt.Figure, Dict[int, Dict]]:
    """
 Create KM plots from prediction results.

 Robust to different prediction table schemas:
 - t column: t_month / t_landmark / landmark / t (string or int)
 - risk column: risk_1y / risk / log_hazard / hazard / cox_hazard
 - time column: os_days / time / times
 - event column: os_status / event / events
 """
    if t_landmarks is None:
        t_landmarks = list(cfg.PRIMARY_LANDMARKS) if cfg else []
    t_landmarks = [int(x) for x in t_landmarks]

    preds_by_t: Dict[int, Dict[str, np.ndarray]] = {}

    def _normalize_t_series(df: pd.DataFrame) -> Optional[pd.Series]:
        for c in ['t_month', 't_landmark', 'landmark', 't']:
            if c in df.columns:
                s = df[c]
                if not pd.api.types.is_numeric_dtype(s):
                    s = s.astype(str).str.extract(r'(\d+)')[0]
                return pd.to_numeric(s, errors='coerce')
        return None

    if isinstance(predictions, pd.DataFrame):
        df_all = predictions.copy()
        t_series = _normalize_t_series(df_all)
        has_t = t_series is not None and t_series.notna().any()
        if has_t:
            df_all['_t_month_int'] = t_series
        else:
            df_all['_t_month_int'] = np.nan

        for t in t_landmarks:
            df_t = df_all[df_all['_t_month_int'] == t] if has_t else df_all
            if len(df_t) == 0:
                continue
            # Cox head: risk_score (log_hazard) is the native ranking output.
            #           risk_1y is Breslow-compressed and fragile for stratification.
            # Discrete head: risk_1y is the native probability output.
            _is_cox_head = True  # default
            if cfg is not None:
                _is_cox_head = getattr(cfg, 'SURVIVAL_HEAD_TYPE', 'cox').lower() != 'discrete'
            if _is_cox_head:
                _risk_priority = ['risk', 'risk_score', 'rank_score', 'log_hazard', 'hazard', 'cox_hazard', 'risk_1y']
            else:
                _risk_priority = ['risk_1y', 'risk_2y', 'risk', 'risk_score', 'rank_score', 'log_hazard', 'hazard', 'cox_hazard']
            risk_col = next((c for c in _risk_priority if c in df_t.columns), None)
            time_col = next((c for c in ['os_days', 'times', 'time'] if c in df_t.columns), None)
            event_col = next((c for c in ['os_status', 'events', 'event'] if c in df_t.columns), None)

            if risk_col and time_col and event_col:
                # Force numeric conversion via pd.to_numeric (handles string / mixed dtypes)
                risk_vals = pd.to_numeric(df_t[risk_col], errors='coerce').to_numpy(dtype=np.float64)
                time_vals = pd.to_numeric(df_t[time_col], errors='coerce').to_numpy(dtype=np.float64)
                event_vals = pd.to_numeric(df_t[event_col], errors='coerce').to_numpy(dtype=np.float64)

                # Drop rows with NaN in any column
                valid = np.isfinite(risk_vals) & np.isfinite(time_vals) & np.isfinite(event_vals)
                if valid.sum() > 0:
                    preds_by_t[t] = {
                        'risks': risk_vals[valid],
                        'times': time_vals[valid],
                        'events': event_vals[valid].astype(int),
                    }

            if not has_t:
                break

    else:
        for t in t_landmarks:
            t_preds = [p for p in predictions
                       if (hasattr(p, 't_landmark') and int(getattr(p, 't_landmark')) == t) or
                          (hasattr(p, 't_month') and int(getattr(p, 't_month')) == t)]
            if not t_preds:
                continue

            risks, times, events = [], [], []
            for p in t_preds:
                if hasattr(p, 'risk_1y') and getattr(p, 'risk_1y') is not None:
                    r = float(getattr(p, 'risk_1y'))
                elif hasattr(p, 'log_hazard') and getattr(p, 'log_hazard') is not None:
                    r = float(1.0 / (1.0 + np.exp(-float(getattr(p, 'log_hazard')))))
                elif hasattr(p, 'hazard') and getattr(p, 'hazard') is not None:
                    r = float(getattr(p, 'hazard'))
                elif hasattr(p, 'cox_hazard') and getattr(p, 'cox_hazard') is not None:
                    r = float(getattr(p, 'cox_hazard'))
                else:
                    continue
                risks.append(r)
                times.append(float(getattr(p, 'os_days')))
                events.append(int(getattr(p, 'os_status')))

            if len(risks) == 0:
                continue

            preds_by_t[t] = {
                'risks': np.asarray(risks, dtype=float),
                'times': np.asarray(times, dtype=float),
                'events': np.asarray(events, dtype=int),
            }

    if len(preds_by_t) == 0:
        cols = list(predictions.columns) if isinstance(predictions, pd.DataFrame) else None
        n_rows = len(predictions) if isinstance(predictions, pd.DataFrame) else len(predictions)
        diag = f"Requested t_landmarks={t_landmarks}. "
        if isinstance(predictions, pd.DataFrame) and '_t_month_int' in predictions.columns:
            unique_t = sorted(predictions['_t_month_int'].dropna().unique().tolist())
            diag += f"Available t values in data: {unique_t}. "
        diag += f"DataFrame columns={cols}. Rows={n_rows}."
        raise ValueError(
            f"No KM data assembled (preds_by_t is empty). {diag} "
            "Common causes: (1) CSV has 0 rows — re-run evaluate_landmarks with export_predictions=True; "
            "(2) t_month values don't match t_landmarks; "
            "(3) risk column is all NaN — check risk_score/hazard column in CSV."
        )

    return plot_km_multi_landmark(
        predictions_by_t=preds_by_t,
        landmarks=sorted(list(preds_by_t.keys())),
        output_path=save_path,
        thresholds_path=thresholds_path,
        time_unit=time_unit
    )

def get_best_epoch(history: Dict[str, np.ndarray], metric: str = 'val_auc_1y_avg_landmarks') -> int:
    """Get the epoch with the best metric value."""
    if metric not in history:
        # Try alternative metric names
        alternatives = ['val_c_overall_landmarks', 'val_c_avg_landmarks', 'val_loss']
        for alt in alternatives:
            if alt in history:
                metric = alt
                break

    if metric not in history:
        return len(history.get('train_loss', [])) - 1

    values = history[metric]
    if 'loss' in metric.lower():
        return int(np.argmin(values))
    return int(np.argmax(values))


# Backward-compatible aliases (for threshold logic use mmrf.risk)
load_training_history_json = load_training_history
plot_training_history_from_json = plot_training_history
