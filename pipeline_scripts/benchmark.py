# -*- coding: utf-8 -*-
"""
Baseline Benchmarking Module
Traditional survival and classification models for comparison

Implements classical models using IDENTICAL data splits and evaluation:
- CoxPH with clinical features
- CoxPH with lab summaries
- CoxPH with ElasticNet regularization
- Logistic Regression for binary classification
- Random Survival Forest (optional)

All baselines use same 4 metrics: C-index, TD-AUC@2y, AUPRC, Brier
"""

import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

# Optional advanced models
try:
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.ensemble import RandomSurvivalForest
    SKSURV_AVAILABLE = True
except ImportError:
    SKSURV_AVAILABLE = False
    print("Warning: scikit-survival not available. Advanced models disabled.")

from config import Config
from utils import compute_ipcw_time_dependent_auc


# ============================================================================
# Feature Engineering
# ============================================================================

def extract_lab_summary_features(lab_data, lab_times, lab_types):
    """
    Extract summary statistics from lab time series.
    
    For each lab test type, compute:
    - Last value (most recent)
    - Mean value
    - Standard deviation
    - Min/Max values
    - Slope (linear trend)
    - Missing rate
    
    Args:
        lab_data: Lab values array (n_samples, max_seq_len, 1)
        lab_times: Time of each lab (n_samples, max_seq_len)
        lab_types: Lab test type IDs (n_samples, max_seq_len)
    
    Returns:
        DataFrame with summary features
    """
    n_samples = lab_data.shape[0]
    features = []
    
    for i in range(n_samples):
        sample_features = {}
        
        # Get valid (non-zero) lab entries
        valid_mask = (lab_data[i, :, 0] != 0)
        
        if valid_mask.sum() > 0:
            valid_values = lab_data[i, valid_mask, 0]
            valid_times = lab_times[i, valid_mask]
            valid_types = lab_types[i, valid_mask]
            
            # Per-type statistics
            unique_types = np.unique(valid_types)
            for lab_type in unique_types:
                type_mask = (valid_types == lab_type)
                type_values = valid_values[type_mask]
                type_times = valid_times[type_mask]
                
                prefix = f"lab_{int(lab_type)}"
                
                # Last value
                sample_features[f"{prefix}_last"] = type_values[-1]
                
                # Mean
                sample_features[f"{prefix}_mean"] = np.mean(type_values)
                
                # Std
                sample_features[f"{prefix}_std"] = np.std(type_values) if len(type_values) > 1 else 0
                
                # Min/Max
                sample_features[f"{prefix}_min"] = np.min(type_values)
                sample_features[f"{prefix}_max"] = np.max(type_values)
                
                # Slope (if multiple measurements)
                if len(type_values) > 1:
                    slope = np.polyfit(type_times, type_values, 1)[0]
                    sample_features[f"{prefix}_slope"] = slope
                else:
                    sample_features[f"{prefix}_slope"] = 0
                
                # Count
                sample_features[f"{prefix}_count"] = len(type_values)
            
            # Overall statistics
            sample_features['lab_total_count'] = len(valid_values)
            sample_features['lab_mean_all'] = np.mean(valid_values)
            sample_features['lab_std_all'] = np.std(valid_values)
        else:
            # No valid labs
            sample_features['lab_total_count'] = 0
            sample_features['lab_mean_all'] = 0
            sample_features['lab_std_all'] = 0
        
        features.append(sample_features)
    
    df = pd.DataFrame(features).fillna(0)
    return df


# ============================================================================
# CoxPH Baselines
# ============================================================================

def train_coxph_clinical(train_df, val_df, cfg):
    """
    Train CoxPH on clinical features only.
    
    Returns:
        dict: {model_name, c_index, ipcw_auc_2y}
    """
    # Auto-detect clinical columns by prefix
    # The dataset produces columns like 'clinical_0', 'clinical_1', etc.
    clinical_cols = [col for col in train_df.columns if col.startswith('clinical_')]
    
    if len(clinical_cols) == 0:
        print("Warning: No clinical features found")
        return {
            'model_name': 'CoxPH_Clinical',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }
    
    print(f"Training CoxPH with clinical features: {clinical_cols}")
    
    cph = CoxPHFitter(penalizer=0.01)
    
    try:
        cph.fit(
            train_df[clinical_cols + ['time', 'event']],
            duration_col='time',
            event_col='event'
        )
        
        # Predict hazards
        hazards = cph.predict_partial_hazard(val_df[clinical_cols]).values
        
        # C-index
        c_index = concordance_index(val_df['time'], -hazards, val_df['event'])
        
        # TD-AUC@2y using project's function
        time_points = cfg.TD_AUC_TIME_POINTS
        td_auc_results = compute_ipcw_time_dependent_auc(
            hazards,  # FIX: hazards first
            val_df['time'].values,
            val_df['event'].values,
            time_points=time_points,
            train_os_days=train_df['time'].values,
            train_os_status=train_df['event'].values
        )
        ipcw_auc_2y = td_auc_results.get('ipcw_auc_2y', 0.0)
        
        return {
            'model_name': 'CoxPH_Clinical',
            'c_index': c_index,
            'ipcw_auc_2y': ipcw_auc_2y
        }
    
    except Exception as e:
        print(f"CoxPH_Clinical failed: {e}")
        return {
            'model_name': 'CoxPH_Clinical',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }


def train_coxph_labs_summary(train_df, val_df, cfg):
    """
    Train CoxPH on clinical + lab summary features.
    
    Returns:
        dict: {model_name, c_index, ipcw_auc_2y}
    """
    # Get feature columns (exclude time, event, binary_*)
    exclude_cols = ['time', 'event', 'binary_label', 'binary_mask']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        print("Warning: No features found")
        return {
            'model_name': 'CoxPH_Clinical+Labs',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }
    
    print(f"Training CoxPH with {len(feature_cols)} features")
    
    cph = CoxPHFitter(penalizer=0.1)
    
    try:
        cph.fit(
            train_df[feature_cols + ['time', 'event']],
            duration_col='time',
            event_col='event'
        )
        
        hazards = cph.predict_partial_hazard(val_df[feature_cols]).values
        
        c_index = concordance_index(val_df['time'], -hazards, val_df['event'])
        
        time_points = cfg.TD_AUC_TIME_POINTS
        td_auc_results = compute_ipcw_time_dependent_auc(
            hazards,  # FIX: hazards first
            val_df['time'].values,
            val_df['event'].values,
            time_points=time_points,
            train_os_days=train_df['time'].values,
            train_os_status=train_df['event'].values
        )
        ipcw_auc_2y = td_auc_results.get('ipcw_auc_2y', 0.0)
        
        return {
            'model_name': 'CoxPH_Clinical+Labs',
            'c_index': c_index,
            'ipcw_auc_2y': ipcw_auc_2y
        }
    
    except Exception as e:
        print(f"CoxPH_Clinical+Labs failed: {e}")
        return {
            'model_name': 'CoxPH_Clinical+Labs',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }


def train_coxnet(train_df, val_df, cfg):
    """
    Train CoxNet (Cox with ElasticNet regularization).
    
    Requires scikit-survival.
    
    Returns:
        dict: {model_name, c_index, ipcw_auc_2y}
    """
    if not SKSURV_AVAILABLE:
        print("CoxNet skipped: scikit-survival not available")
        return {
            'model_name': 'CoxNet',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }
    
    exclude_cols = ['time', 'event', 'binary_label', 'binary_mask']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        return {
            'model_name': 'CoxNet',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }
    
    print(f"Training CoxNet with {len(feature_cols)} features")
    
    try:
        # Prepare data for sksurv
        X_train = train_df[feature_cols].values
        y_train = np.array(
            [(bool(e), float(t)) for e, t in zip(train_df['event'], train_df['time'])],
            dtype=[('event', bool), ('time', float)]
        )
        
        X_val = val_df[feature_cols].values
        y_val = np.array(
            [(bool(e), float(t)) for e, t in zip(val_df['event'], val_df['time'])],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Train CoxNet
        coxnet = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, max_iter=100)
        coxnet.fit(X_train, y_train)
        
        # Predict
        hazards = coxnet.predict(X_val)
        
        # C-index
        from sksurv.metrics import concordance_index_censored
        c_index = concordance_index_censored(y_val['event'], y_val['time'], hazards)[0]
        
        # TD-AUC
        time_points = cfg.TD_AUC_TIME_POINTS
        td_auc_results = compute_ipcw_time_dependent_auc(
            hazards,  # FIX: hazards first
            val_df['time'].values,
            val_df['event'].values,
            time_points=time_points,
            train_os_days=train_df['time'].values,
            train_os_status=train_df['event'].values
        )
        ipcw_auc_2y = td_auc_results.get('ipcw_auc_2y', 0.0)
        
        return {
            'model_name': 'CoxNet',
            'c_index': c_index,
            'ipcw_auc_2y': ipcw_auc_2y
        }
    
    except Exception as e:
        print(f"CoxNet failed: {e}")
        return {
            'model_name': 'CoxNet',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }


def train_rsf(train_df, val_df, cfg):
    """
    Train Random Survival Forest.
    
    Requires scikit-survival.
    
    Returns:
        dict: {model_name, c_index, ipcw_auc_2y}
    """
    if not SKSURV_AVAILABLE:
        print("RSF skipped: scikit-survival not available")
        return {
            'model_name': 'RandomSurvivalForest',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }
    
    exclude_cols = ['time', 'event', 'binary_label', 'binary_mask']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        return {
            'model_name': 'RandomSurvivalForest',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }
    
    print(f"Training RSF with {len(feature_cols)} features")
    
    try:
        X_train = train_df[feature_cols].values
        y_train = np.array(
            [(bool(e), float(t)) for e, t in zip(train_df['event'], train_df['time'])],
            dtype=[('event', bool), ('time', float)]
        )
        
        X_val = val_df[feature_cols].values
        y_val = np.array(
            [(bool(e), float(t)) for e, t in zip(val_df['event'], val_df['time'])],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Train RSF
        rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, 
                                   min_samples_leaf=5, max_features="sqrt",
                                   n_jobs=-1, random_state=42)
        rsf.fit(X_train, y_train)
        
        # Predict
        hazards = rsf.predict(X_val)
        
        # C-index
        from sksurv.metrics import concordance_index_censored
        c_index = concordance_index_censored(y_val['event'], y_val['time'], hazards)[0]
        
        # TD-AUC
        time_points = cfg.TD_AUC_TIME_POINTS
        td_auc_results = compute_ipcw_time_dependent_auc(
            hazards,  # FIX: hazards first
            val_df['time'].values,
            val_df['event'].values,
            time_points=time_points,
            train_os_days=train_df['time'].values,
            train_os_status=train_df['event'].values
        )
        ipcw_auc_2y = td_auc_results.get('ipcw_auc_2y', 0.0)
        
        return {
            'model_name': 'RandomSurvivalForest',
            'c_index': c_index,
            'ipcw_auc_2y': ipcw_auc_2y
        }
    
    except Exception as e:
        print(f"RSF failed: {e}")
        return {
            'model_name': 'RandomSurvivalForest',
            'c_index': 0.0,
            'ipcw_auc_2y': 0.0
        }


# ============================================================================
# Binary Classification Baselines
# ============================================================================

def train_logistic_regression(train_df, val_df, cfg):
    """
    Train Logistic Regression for 2-year binary classification.
    
    Returns:
        dict: {model_name, auprc, brier}
    """
    # Filter to samples with binary labels (same mask as deep model)
    train_masked = train_df[train_df['binary_mask'] == 1].copy()
    val_masked = val_df[val_df['binary_mask'] == 1].copy()
    
    if len(train_masked) == 0 or len(val_masked) == 0:
        print("Warning: No binary samples available")
        return {
            'model_name': 'LogisticRegression',
            'auprc': 0.0,
            'brier': 1.0
        }
    
    # Get features
    exclude_cols = ['time', 'event', 'binary_label', 'binary_mask']
    feature_cols = [col for col in train_masked.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        return {
            'model_name': 'LogisticRegression',
            'auprc': 0.0,
            'brier': 1.0
        }
    
    print(f"Training Logistic Regression with {len(feature_cols)} features")
    
    try:
        lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        lr.fit(train_masked[feature_cols], train_masked['binary_label'])
        
        # Predict probabilities
        probs = lr.predict_proba(val_masked[feature_cols])[:, 1]
        
        # Metrics
        auprc = average_precision_score(val_masked['binary_label'], probs)
        brier = brier_score_loss(val_masked['binary_label'], probs)
        
        return {
            'model_name': 'LogisticRegression',
            'auprc': auprc,
            'brier': brier
        }
    
    except Exception as e:
        print(f"Logistic Regression failed: {e}")
        return {
            'model_name': 'LogisticRegression',
            'auprc': 0.0,
            'brier': 1.0
        }


# ============================================================================
# Main Benchmarking Pipeline
# ============================================================================

def prepare_dataframes(cfg):
    """
    Prepare train/val dataframes from preprocessed data.
    
    P0-2 FIX: Now correctly uses dataset.py's Dataset class to ensure
    identical data preprocessing as the deep model.
    
    Returns:
        train_df, val_df with columns: time, event, binary_label, binary_mask, features
    """
    from dataset import create_dataloaders
    
    # Load datasets using the same pipeline as deep model
    print("Loading datasets using create_dataloaders (ensures consistency)...")
    _, _, train_dataset, val_dataset = create_dataloaders(cfg)
    
    def dataset_to_dataframe(dataset, cfg):
        """Convert dataset to DataFrame for traditional models."""
        N = len(dataset)
        
        # Basic survival columns - MUST be consistent pair
        # Using raw outcomes for evaluation (same as deep model evaluation)
        df_dict = {
            'time': dataset.os_days_raw,
            'event': dataset.os_status_raw,  # FIX: use raw status to match raw time
            'binary_label': dataset.binary_label,
            'binary_mask': dataset.binary_mask,
        }
        
        # Clinical features
        if cfg.USE_CLINICAL:
            for i in range(dataset.static_features.shape[1]):
                df_dict[f'clinical_{i}'] = dataset.static_features[:, i]
        
        # Lab summary features
        if cfg.USE_LABS:
            lab_values = dataset.lab_values  # Shape: (N, T, L)
            lab_mask = dataset.lab_mask
            
            for lab_idx in range(lab_values.shape[2]):
                lab_name = cfg.LAB_NAMES[lab_idx] if lab_idx < len(cfg.LAB_NAMES) else f'lab_{lab_idx}'
                
                # Extract summary statistics for this lab type
                for i in range(N):
                    vals = lab_values[i, :, lab_idx]
                    mask = lab_mask[i, :, lab_idx]
                    valid_vals = vals[mask == 1]
                    
                    if len(valid_vals) > 0:
                        if f'{lab_name}_mean' not in df_dict:
                            df_dict[f'{lab_name}_mean'] = np.zeros(N)
                            df_dict[f'{lab_name}_last'] = np.zeros(N)
                            df_dict[f'{lab_name}_max'] = np.zeros(N)
                            df_dict[f'{lab_name}_min'] = np.zeros(N)
                        
                        df_dict[f'{lab_name}_mean'][i] = np.mean(valid_vals)
                        df_dict[f'{lab_name}_last'][i] = valid_vals[-1]
                        df_dict[f'{lab_name}_max'][i] = np.max(valid_vals)
                        df_dict[f'{lab_name}_min'][i] = np.min(valid_vals)
        
        return pd.DataFrame(df_dict)
    
    train_df = dataset_to_dataframe(train_dataset, cfg)
    val_df = dataset_to_dataframe(val_dataset, cfg)
    
    print(f"Train DataFrame: {len(train_df)} samples, {len(train_df.columns)} columns")
    print(f"Val DataFrame: {len(val_df)} samples, {len(val_df.columns)} columns")
    
    return train_df, val_df


def run_all_benchmarks(cfg):
    """
    Run all baseline models.
    
    Returns:
        DataFrame with benchmark results
    """
    print("\n" + "="*80)
    print("BASELINE BENCHMARKING")
    print("="*80 + "\n")
    
    # Prepare data
    print("Preparing data...")
    try:
        train_df, val_df = prepare_dataframes(cfg)
        print(f"Train: {len(train_df)} samples")
        print(f"Val: {len(val_df)} samples")
    except Exception as e:
        print(f"Error preparing data: {e}")
        print("Please implement prepare_dataframes() based on your data format")
        return None
    
    results = []
    
    # Survival baselines
    print("\n[1/5] CoxPH (Clinical only)...")
    results.append(train_coxph_clinical(train_df, val_df, cfg))
    
    print("\n[2/5] CoxPH (Clinical + Lab summaries)...")
    results.append(train_coxph_labs_summary(train_df, val_df, cfg))
    
    print("\n[3/5] CoxNet (ElasticNet regularization)...")
    results.append(train_coxnet(train_df, val_df, cfg))
    
    print("\n[4/5] Random Survival Forest...")
    results.append(train_rsf(train_df, val_df, cfg))
    
    # Binary baseline
    print("\n[5/5] Logistic Regression (2-year binary)...")
    results.append(train_logistic_regression(train_df, val_df, cfg))
    
    # Consolidate results
    df = pd.DataFrame(results)
    
    # Save
    save_path = os.path.join(cfg.RESULTS_DIR, 'benchmark_results.csv')
    df.to_csv(save_path, index=False)
    
    print("\n" + "="*80)
    print("BENCHMARKING COMPLETE")
    print("="*80)
    print("\n" + df.to_string(index=False))
    print(f"\nSaved: {save_path}")
    
    return df


def main():
    """Run benchmarking"""
    cfg = Config()
    results = run_all_benchmarks(cfg)


if __name__ == '__main__':
    main()
