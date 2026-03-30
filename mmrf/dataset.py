# -*- coding: utf-8 -*-
"""
Dataset Module for Dynamic-t Survival Analysis

Contains PyTorch dataset classes for survival data loading.
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, ConcatDataset
from typing import Dict, List, Optional, Tuple, Any, Union, Iterator
from pathlib import Path
from sklearn.preprocessing import RobustScaler
from .config import Config
from .utils import worker_init_fn

# ==================== TSLO Computation ====================

def compute_tslo(obs_mask: np.ndarray, max_value: int = 12) -> np.ndarray:
    """
 Compute Time Since Last Observed (TSLO) for each position.
 """
    if obs_mask.ndim == 1:
        T = len(obs_mask)
        tslo = np.zeros(T, dtype=np.float32)
        last_obs = -1

        for t in range(T):
            if obs_mask[t]:
                tslo[t] = 0
                last_obs = t
            else:
                if last_obs < 0:
                    tslo[t] = min(t + 1, max_value)
                else:
                    tslo[t] = min(t - last_obs, max_value)

        return tslo

    else:
        T, L = obs_mask.shape
        tslo = np.zeros((T, L), dtype=np.float32)

        for l in range(L):
            tslo[:, l] = compute_tslo(obs_mask[:, l], max_value)

        return tslo


def compute_tslo_any(obs_mask: np.ndarray, max_value: int = 12) -> np.ndarray:
    """Compute TSLO for "any observation" (collapse across features)."""
    any_obs = obs_mask.any(axis=1) if obs_mask.ndim > 1 else obs_mask
    return compute_tslo(any_obs, max_value)


# ==================== Patient Survival Dataset ====================

class PatientSurvivalDataset(Dataset):
    """
 Patient-level dataset for training.

 Key Design:
 - Stores all patient data once
 - __getitem__ returns a sample for a specific (patient_idx, t_month) pair
 - Used with PatientEpochSampler which assigns t values each epoch

 Benefits:
 - Each patient contributes exactly once per epoch
 - No repeated (patient, t) pairs within an epoch
 - Semantically aligned with patient-level pooled validation
 """

    def __init__(
        self,
        cfg: Config,
        split: str = 'train',
        lab_stats: Optional[Dict] = None,
        age_scaler: Optional[RobustScaler] = None,
        patient_subset: Optional[set] = None,
    ):
        self.cfg = cfg
        self.split = split
        self.is_train = (split == 'train')
        self.patient_subset = patient_subset

        self.data_path = cfg.TRAIN_DATA_PATH if split == 'train' else cfg.VAL_DATA_PATH

        print(f"\n{'='*60}")
        print(f"Loading {split.upper()} PatientSurvivalDataset")
        print(f"{'='*60}")
        print(f"Data path: {self.data_path}")

        # Load patient info
        self._load_patient_info()
        if self.patient_subset is not None:
            self._filter_to_subset(self.patient_subset)

        # Load modalities
        self._load_labs(lab_stats)
        self._load_drugs()
        self._load_demographics(age_scaler)
        self._load_images()
        self._load_expression()
        self._load_mutation()
        self._precompute_obs_masks()

        # Pre-compute TSLO arrays
        self._precompute_tslo()

        # Compute valid t range for each patient
        self._compute_valid_t_ranges()

        # Compute statistics for curriculum sampling
        self._compute_t_statistics()

        print(f"\nDataset ready: {self._n_patients} patients")
        print(f"  Valid t ranges: min_t={self.cfg.MIN_T_MONTHS}, max_t={self.cfg.MAX_T_MONTHS}")
        print(f"  Events by t (within horizon): {self._n_events_by_t}")
        if self.cfg.is_discrete_head():
            max_h = self.cfg.DISCRETE_HAZARD.MAX_HORIZON_DAYS
            raw_events = int(self.os_status_original.sum())
            print(f"  [discrete head] MAX_HORIZON_DAYS={max_h}, raw events={raw_events}")
        print(f"{'='*60}\n")

    def _load_patient_info(self):
        """Load patient info and survival outcomes."""
        info_path = os.path.join(self.data_path, "patient_info.csv")

        if not os.path.exists(info_path):
            raise FileNotFoundError(f"Patient info not found: {info_path}")

        df = pd.read_csv(info_path)

        self.patient_ids = df[self.cfg.PATIENT_ID_COL].astype(str).tolist()
        self.patient_id_to_idx = {pid: i for i, pid in enumerate(self.patient_ids)}

        if 'os_days_original' in df.columns:
            self.os_days_original = df['os_days_original'].values.astype(np.float32)
        else:
            self.os_days_original = df[self.cfg.OS_DAYS_COL].values.astype(np.float32)

        self.os_status_original = df[self.cfg.OS_STATUS_COL].values.astype(np.float32)

        self._raw_age = df.get('age_years', pd.Series([60]*len(df))).values.astype(np.float32)
        self._raw_gender = df.get('gender_binary', pd.Series([0]*len(df))).values.astype(np.float32)

        self._n_patients = len(self.patient_ids)
        print(f"  Loaded patient info: {self._n_patients} patients")
        print(f"  OS range: [{self.os_days_original.min():.0f}, {self.os_days_original.max():.0f}] days")
        print(f"  Events: {int(self.os_status_original.sum())} ({100*self.os_status_original.mean():.1f}%)")

    def _filter_to_subset(self, subset_pids: set):
        """Filter to patient subset (for CV fold support).

        Must be called AFTER _load_patient_info but BEFORE modality loading.
        """
        keep_mask = [pid in subset_pids for pid in self.patient_ids]
        keep_idx = [i for i, k in enumerate(keep_mask) if k]

        n_before = len(self.patient_ids)
        self.patient_ids = [self.patient_ids[i] for i in keep_idx]
        self.patient_id_to_idx = {pid: i for i, pid in enumerate(self.patient_ids)}
        self.os_days_original = self.os_days_original[keep_idx]
        self.os_status_original = self.os_status_original[keep_idx]
        self._raw_age = self._raw_age[keep_idx]
        self._raw_gender = self._raw_gender[keep_idx]
        self._n_patients = len(self.patient_ids)

        print(f"  Filtered to subset: {n_before} → {self._n_patients} patients "
              f"(events: {int(self.os_status_original.sum())})")

    def _precompute_obs_masks(self):
        """Pre-compute observation masks for each patient."""
        N = self._n_patients
        T = self.cfg.NUM_TIME_BINS

        self.lab_obs_mask = (self.lab_mask.sum(axis=-1) > 0)
        self.drug_obs_mask = (self.drug_usage.sum(axis=-1) > 0)

        lab_coverage = self.lab_obs_mask.any(axis=1).mean() * 100
        drug_coverage = self.drug_obs_mask.any(axis=1).mean() * 100

        print(f"  Obs masks: lab_obs={lab_coverage:.1f}% patients, drug_obs={drug_coverage:.1f}% patients")

    def _precompute_tslo(self):
        """Pre-compute TSLO arrays for all patients."""
        md = self.cfg.MISSING_DATA
        N = self._n_patients
        T = self.cfg.NUM_TIME_BINS
        L = self.cfg.NUM_LAB_TYPES

        max_val = md.TSLO_MAX_VALUE

        if md.USE_LAB_TSLO:
            self.lab_tslo = np.zeros((N, T, L), dtype=np.float32)
            for i in range(N):
                self.lab_tslo[i] = compute_tslo(self.lab_mask[i] > 0, max_value=max_val)
            print(f"  Lab TSLO computed: shape={self.lab_tslo.shape}")
        else:
            self.lab_tslo = None

        if md.USE_DRUG_TSLO:
            self.drug_tslo = np.zeros((N, T), dtype=np.float32)
            for i in range(N):
                self.drug_tslo[i] = compute_tslo_any(self.drug_usage[i] > 0, max_value=max_val)
            print(f"  Drug TSLO computed: shape={self.drug_tslo.shape}")
        else:
            self.drug_tslo = None

    def _compute_valid_t_ranges(self):
        """
 Compute valid t range for each patient.

 A patient can be evaluated at t_month if:
 residual = os_days_original - t_days > buffer
 """
        buffer = self.cfg.POST_T_BUFFER_DAYS
        time_bin_days = self.cfg.TIME_BIN_SIZE_DAYS
        max_t = self.cfg.MAX_T_MONTHS
        min_t = self.cfg.MIN_T_MONTHS

        self.max_valid_t = np.zeros(self._n_patients, dtype=np.int32)
        self.valid_t_lists = []

        for idx in range(self._n_patients):
            os_days = self.os_days_original[idx]
            max_valid = int((os_days - buffer) // time_bin_days)
            max_valid = min(max_valid, max_t)
            max_valid = max(max_valid, 0)

            self.max_valid_t[idx] = max_valid

            if max_valid >= min_t:
                valid_ts = list(range(min_t, max_valid + 1))
            else:
                valid_ts = []

            self.valid_t_lists.append(valid_ts)

        n_valid = sum(1 for vt in self.valid_t_lists if len(vt) > 0)
        print(f"  Valid t ranges computed: {n_valid}/{self._n_patients} patients have valid t")

    def _compute_t_statistics(self):
        """Compute statistics for t sampling.

        Fix (B): For discrete head, events are counted using horizon-aware logic
        (events beyond MAX_HORIZON_DAYS from landmark t are treated as censored).
        """
        self._n_patients_by_t = {t: 0 for t in self.cfg.T_GRID_MONTHS}
        self._n_events_by_t = {t: 0 for t in self.cfg.T_GRID_MONTHS}

        for idx in range(self._n_patients):
            for t in self.valid_t_lists[idx]:
                if t in self._n_patients_by_t:
                    self._n_patients_by_t[t] += 1
                    if self._event_within_horizon(idx, t):
                        self._n_events_by_t[t] += 1

    def _event_within_horizon(self, patient_idx: int, t_month: int) -> bool:
        """Check if patient has an event within the discrete head's horizon at this t.

        For Cox head: just checks os_status_original.
        For discrete head: event must occur within MAX_HORIZON_DAYS of landmark.
        """
        if self.os_status_original[patient_idx] != 1:
            return False

        if not self.cfg.is_discrete_head():
            return True

        t_days = t_month * self.cfg.TIME_BIN_SIZE_DAYS
        residual = self.os_days_original[patient_idx] - t_days
        max_horizon = float(self.cfg.DISCRETE_HAZARD.MAX_HORIZON_DAYS)
        return residual <= max_horizon

    def _load_labs(self, lab_stats: Optional[Dict] = None):
        """Load lab data."""
        lab_path = os.path.join(self.data_path, "lab_timeseries.csv")

        N = self._n_patients
        T = self.cfg.NUM_TIME_BINS
        L = self.cfg.NUM_LAB_TYPES

        self.lab_values = np.zeros((N, T, L), dtype=np.float32)
        self.lab_mask = np.zeros((N, T, L), dtype=np.float32)

        if not os.path.exists(lab_path):
            print(f"  Warning: Lab data not found")
            self.lab_stats = None
            return

        df = pd.read_csv(lab_path)
        df['patient_id'] = df['patient_id'].astype(str)

        lab_name_to_idx = {name: i for i, name in enumerate(self.cfg.LAB_NAMES)}

        for _, row in df.iterrows():
            pid = str(row['patient_id'])
            if pid not in self.patient_id_to_idx:
                continue

            patient_idx = self.patient_id_to_idx[pid]
            bin_idx = int(row['bin_idx'])
            lab_name = row['lab_name']

            if lab_name not in lab_name_to_idx:
                continue

            lab_idx = lab_name_to_idx[lab_name]

            if 0 <= bin_idx < T and 0 <= lab_idx < L:
                self.lab_values[patient_idx, bin_idx, lab_idx] = float(row['lab_value'])
                self.lab_mask[patient_idx, bin_idx, lab_idx] = 1.0

        # Compute or apply normalization
        if lab_stats is None and self.is_train:
            self.lab_stats = {}
            for lab_idx, lab_name in enumerate(self.cfg.LAB_NAMES):
                mask = self.lab_mask[:, :, lab_idx] > 0
                if mask.sum() > 0:
                    values = self.lab_values[:, :, lab_idx][mask]
                    self.lab_stats[lab_name] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)) + 1e-8
                    }
                else:
                    self.lab_stats[lab_name] = {'mean': 0.0, 'std': 1.0}
        else:
            self.lab_stats = lab_stats

        # Apply normalization
        if self.lab_stats is not None:
            for lab_idx, lab_name in enumerate(self.cfg.LAB_NAMES):
                if lab_name in self.lab_stats:
                    mean = self.lab_stats[lab_name]['mean']
                    std = self.lab_stats[lab_name]['std']
                    mask = self.lab_mask[:, :, lab_idx] > 0
                    self.lab_values[:, :, lab_idx][mask] = \
                        (self.lab_values[:, :, lab_idx][mask] - mean) / std

        coverage = (self.lab_mask.sum(axis=(1, 2)) > 0).mean() * 100
        print(f"  Loaded labs: shape={self.lab_values.shape}, coverage={coverage:.1f}%")

    def _load_drugs(self):
        """Load drug usage data."""
        drug_path = os.path.join(self.data_path, "drug_usage.csv")

        N = self._n_patients
        T = self.cfg.NUM_TIME_BINS
        D = self.cfg.NUM_DRUG_TYPES

        self.drug_usage = np.zeros((N, T, D), dtype=np.float32)

        if not os.path.exists(drug_path):
            print(f"  Warning: Drug data not found")
            return

        df = pd.read_csv(drug_path)
        df['patient_id'] = df['patient_id'].astype(str)

        for _, row in df.iterrows():
            pid = str(row['patient_id'])
            if pid not in self.patient_id_to_idx:
                continue

            patient_idx = self.patient_id_to_idx[pid]
            bin_idx = int(row['bin_idx'])

            if 0 <= bin_idx < T:
                for drug_idx, drug_name in enumerate(self.cfg.DRUG_TYPES):
                    if drug_name in row:
                        self.drug_usage[patient_idx, bin_idx, drug_idx] = float(row[drug_name])

        print(f"  Loaded drugs: shape={self.drug_usage.shape}")

    def _load_demographics(self, age_scaler: Optional[RobustScaler] = None):
        """Load and normalize demographics."""
        N = self._n_patients

        if age_scaler is None and self.is_train:
            self.age_scaler = RobustScaler()
            age_scaled = self.age_scaler.fit_transform(self._raw_age.reshape(-1, 1)).flatten()
        elif age_scaler is not None:
            self.age_scaler = age_scaler
            age_scaled = self.age_scaler.transform(self._raw_age.reshape(-1, 1)).flatten()
        else:
            self.age_scaler = None
            age_scaled = (self._raw_age - 60) / 15

        self.demographics = np.stack([
            age_scaled.astype(np.float32),
            self._raw_gender.astype(np.float32)
        ], axis=1)

        print(f"  Loaded demographics: shape={self.demographics.shape}")

    def _load_images(self):
        """Load images."""
        image_path = os.path.join(self.data_path, "images.npy")
        image_ids_path = os.path.join(self.data_path, "image_patient_ids.npy")

        N = self._n_patients
        H = getattr(self.cfg, 'IMAGE_HEIGHT', 224)
        W = getattr(self.cfg, 'IMAGE_WIDTH', 224)
        C = self.cfg.IMAGE_INPUT_CHANNELS

        self.images = np.zeros((N, H, W, C), dtype=np.float32)
        self.image_mask = np.zeros(N, dtype=np.float32)

        if not os.path.exists(image_path) or not os.path.exists(image_ids_path):
            print(f"  Warning: Image data not found")
            return

        images_raw = np.load(image_path)
        image_ids_raw = np.load(image_ids_path, allow_pickle=True)
        image_ids_raw = [str(pid) for pid in image_ids_raw]

        image_id_to_raw_idx = {pid: i for i, pid in enumerate(image_ids_raw)}

        matched = 0
        for patient_idx, pid in enumerate(self.patient_ids):
            if pid in image_id_to_raw_idx:
                raw_idx = image_id_to_raw_idx[pid]
                self.images[patient_idx] = images_raw[raw_idx]
                self.image_mask[patient_idx] = 1.0
                matched += 1

        coverage = matched / N * 100
        print(f"  Loaded images: shape={self.images.shape}, coverage={coverage:.1f}%")

    def _load_expression(self):
        """Load raw gene expression vectors for dual-path student.

        Looks for expr_{split}.csv in ORIGINAL_TRAIN/VAL_PATH.
        Format: rows=patients, columns=genes (first col may be patient_id).
        Falls back to zeros if not found.
        """
        N = self._n_patients
        split = getattr(self, 'split', 'train')

        # Determine path
        if split == 'train':
            expr_path = os.path.join(self.cfg.ORIGINAL_TRAIN_PATH, 'expr_train.csv')
        else:
            expr_path = os.path.join(self.cfg.ORIGINAL_VAL_PATH, 'expr_val.csv')

        self.expression = np.zeros((N, 0), dtype=np.float32)
        self.expression_mask = np.zeros(N, dtype=np.float32)
        self._n_genes = 0

        if not os.path.exists(expr_path):
            print(f"  Expression data not found: {expr_path}")
            return

        import pandas as pd
        df = pd.read_csv(expr_path)

        # Detect patient_id column
        id_col = None
        for candidate in ['patient_id', 'PATIENT_ID', 'public_id', 'PUBLIC_ID', 'sample_id']:
            if candidate in df.columns:
                id_col = candidate
                break
        if id_col is None:
            # Assume first column is ID
            id_col = df.columns[0]

        gene_cols = [c for c in df.columns if c != id_col]
        self._n_genes = len(gene_cols)
        self._gene_names = gene_cols

        # Build lookup
        expr_ids = [str(x) for x in df[id_col]]
        expr_id_to_idx = {pid: i for i, pid in enumerate(expr_ids)}
        expr_matrix = df[gene_cols].values.astype(np.float32)

        # Z-score normalize per gene
        gene_means = np.nanmean(expr_matrix, axis=0)
        gene_stds = np.nanstd(expr_matrix, axis=0)
        gene_stds[gene_stds < 1e-8] = 1.0
        expr_matrix = (expr_matrix - gene_means) / gene_stds
        np.nan_to_num(expr_matrix, copy=False, nan=0.0)

        self.expression = np.zeros((N, self._n_genes), dtype=np.float32)
        self.expression_mask = np.zeros(N, dtype=np.float32)

        matched = 0
        for patient_idx, pid in enumerate(self.patient_ids):
            if pid in expr_id_to_idx:
                raw_idx = expr_id_to_idx[pid]
                self.expression[patient_idx] = expr_matrix[raw_idx]
                self.expression_mask[patient_idx] = 1.0
                matched += 1

        coverage = matched / N * 100
        print(f"  Loaded expression: {self._n_genes} genes, "
              f"shape={self.expression.shape}, coverage={coverage:.1f}%")

    def _load_mutation(self):
        """Load binary mutation matrix (patients x genes). Falls back to zeros if not found."""
        N = self._n_patients
        split = getattr(self, 'split', 'train')

        if split == 'train':
            mut_path = os.path.join(self.cfg.ORIGINAL_TRAIN_PATH, 'mut_train.csv')
        else:
            mut_path = os.path.join(self.cfg.ORIGINAL_VAL_PATH, 'mut_val.csv')

        self.mutation = np.zeros((N, 0), dtype=np.float32)
        self.mutation_mask = np.zeros(N, dtype=np.float32)
        self._n_mut_genes = 0

        if not os.path.exists(mut_path):
            print(f"  Mutation data not found: {mut_path}")
            return

        import pandas as pd
        df = pd.read_csv(mut_path)

        id_col = None
        for candidate in ['patient_id', 'PATIENT_ID', 'public_id', 'PUBLIC_ID', 'sample_id']:
            if candidate in df.columns:
                id_col = candidate
                break
        if id_col is None:
            id_col = df.columns[0]

        gene_cols = [c for c in df.columns if c != id_col]
        self._n_mut_genes = len(gene_cols)
        self._mut_gene_names = gene_cols

        mut_ids = [str(x) for x in df[id_col]]
        mut_id_to_idx = {pid: i for i, pid in enumerate(mut_ids)}
        mut_matrix = df[gene_cols].values.astype(np.float32)
        np.nan_to_num(mut_matrix, copy=False, nan=0.0)

        self.mutation = np.zeros((N, self._n_mut_genes), dtype=np.float32)
        self.mutation_mask = np.zeros(N, dtype=np.float32)

        matched = 0
        for patient_idx, pid in enumerate(self.patient_ids):
            if pid in mut_id_to_idx:
                raw_idx = mut_id_to_idx[pid]
                self.mutation[patient_idx] = mut_matrix[raw_idx]
                self.mutation_mask[patient_idx] = 1.0
                matched += 1

        coverage = matched / max(N, 1) * 100
        print(f"  Loaded mutation: {self._n_mut_genes} genes, "
              f"shape={self.mutation.shape}, coverage={coverage:.1f}%")

    def __len__(self) -> int:
        """Return number of patients."""
        return self._n_patients

    def get_sample_at_t(self, patient_idx: int, t_month: int) -> Dict[str, torch.Tensor]:
        """
 Get a sample for a specific (patient, t) pair.

 This is the core method for patient-level training.
 """
        cfg = self.cfg
        md = cfg.MISSING_DATA

        time_bin_days = cfg.TIME_BIN_SIZE_DAYS
        t_days = float(t_month * time_bin_days)

        # Compute residual time
        os_days = float(self.os_days_original[patient_idx] - t_days)
        os_status = float(self.os_status_original[patient_idx])

        if os_days <= 0:
            raise ValueError(
                f"Non-positive residual time: patient_idx={patient_idx}, "
                f"t_month={t_month}, os_days_original={self.os_days_original[patient_idx]}"
            )
        # Events beyond max_horizon are treated as censored at max_horizon
        if cfg.is_discrete_head():
            max_horizon = float(cfg.DISCRETE_HAZARD.MAX_HORIZON_DAYS)
            if os_days > max_horizon:
                os_days = max_horizon
                os_status = 0.0  # treat as censored at horizon boundary

        T = cfg.NUM_TIME_BINS
        L = cfg.NUM_LAB_TYPES
        D = cfg.NUM_DRUG_TYPES

        # Window mask (leakage prevention)
        window_mask = np.arange(T) < t_month

        # ===== Lab processing =====
        lab_obs_mask_patient = self.lab_obs_mask[patient_idx]

        if md.LAB_ATTEND_EMPTY_BINS:
            lab_attn_mask = window_mask.copy()
        else:
            lab_attn_mask = window_mask & lab_obs_mask_patient

        lab_values = self.lab_values[patient_idx].copy()
        lab_values[~window_mask] = 0

        lab_mask = self.lab_mask[patient_idx].copy()
        lab_mask[~window_mask] = 0

        if self.lab_tslo is not None:
            lab_tslo = self.lab_tslo[patient_idx].copy()
            lab_tslo[~window_mask] = 0
            lab_tslo = lab_tslo / md.TSLO_NORM_FACTOR
        else:
            lab_tslo = np.zeros((T, L), dtype=np.float32)

        lab_density = (lab_mask.sum(axis=-1) / L).astype(np.float32)
        lab_density[~window_mask] = 0

        lab_any = lab_obs_mask_patient.astype(np.float32)
        lab_any[~window_mask] = 0

        # ===== Drug processing =====
        drug_obs_mask_patient = self.drug_obs_mask[patient_idx]

        if md.DRUG_ATTEND_EMPTY_BINS:
            drug_attn_mask = window_mask.copy()
        else:
            drug_attn_mask = window_mask & drug_obs_mask_patient

        drug_usage = self.drug_usage[patient_idx].copy()
        drug_usage[~window_mask] = 0

        if self.drug_tslo is not None:
            drug_tslo = self.drug_tslo[patient_idx].copy()
            drug_tslo[~window_mask] = 0
            drug_tslo = drug_tslo / md.TSLO_NORM_FACTOR
        else:
            drug_tslo = np.zeros(T, dtype=np.float32)

        drug_density = (drug_usage.sum(axis=-1) / D).astype(np.float32)
        drug_density[~window_mask] = 0

        drug_any = drug_obs_mask_patient.astype(np.float32)
        drug_any[~window_mask] = 0

        demographics = self.demographics[patient_idx]
        image = self.images[patient_idx].transpose(2, 0, 1).astype(np.float32)
        image_mask = self.image_mask[patient_idx]

        return {
            'patient_id': self.patient_ids[patient_idx],
            'patient_idx': patient_idx,

            # Image
            'image': torch.from_numpy(image),
            'image_mask': torch.tensor(image_mask, dtype=torch.float32),

            # Labs
            'lab_values': torch.from_numpy(lab_values),
            'lab_mask': torch.from_numpy(lab_mask),
            'lab_obs_mask': torch.from_numpy(lab_obs_mask_patient.astype(np.float32)),
            'lab_attn_mask': torch.from_numpy(lab_attn_mask.astype(np.bool_)),
            'lab_tslo': torch.from_numpy(lab_tslo),
            'lab_density': torch.from_numpy(lab_density),
            'lab_any': torch.from_numpy(lab_any),

            # Drugs
            'drug_usage': torch.from_numpy(drug_usage),
            'drug_obs_mask': torch.from_numpy(drug_obs_mask_patient.astype(np.float32)),
            'drug_attn_mask': torch.from_numpy(drug_attn_mask.astype(np.bool_)),
            'drug_tslo': torch.from_numpy(drug_tslo),
            'drug_density': torch.from_numpy(drug_density),
            'drug_any': torch.from_numpy(drug_any),

            # Window mask
            'window_mask': torch.from_numpy(window_mask.astype(np.bool_)),
            'time_mask': torch.from_numpy(window_mask.astype(np.float32)),
            'drug_mask': torch.from_numpy(window_mask.astype(np.float32)),

            # Demographics
            'demographics': torch.from_numpy(demographics),

            # Time
            't_month': torch.tensor(t_month, dtype=torch.long),
            't_days': torch.tensor(t_days, dtype=torch.float32),

            # Outcomes
            'os_days': torch.tensor(os_days, dtype=torch.float32),
            'os_status': torch.tensor(os_status, dtype=torch.float32),

            # Expression (for dual-path student)
            'expression': torch.from_numpy(self.expression[patient_idx].copy()),
            'expression_mask': torch.tensor(self.expression_mask[patient_idx], dtype=torch.float32),

            'mutation': torch.from_numpy(self.mutation[patient_idx].copy()) if hasattr(self, 'mutation') and self.mutation.shape[1] > 0 else torch.zeros(0),
            'mutation_mask': torch.tensor(self.mutation_mask[patient_idx] if hasattr(self, 'mutation_mask') else 0.0, dtype=torch.float32),

            'summary_clinical': torch.from_numpy(
                self._extract_summary_clinical(patient_idx, t_month)
            ),
        }

    def _extract_summary_clinical(self, patient_idx: int, t_month: int) -> np.ndarray:
        """Extract last observed values for selected lab types within window.

        For each lab in SUMMARY_CLINICAL_LAB_INDICES, find the most recent
        observed value at or before t_month. If never observed, use 0.0.

        Returns:
            np.ndarray of shape (num_clinical_features,) with float32 values.
        """
        dist_cfg = self.cfg.DISTILLATION
        lab_indices = getattr(dist_cfg, 'SUMMARY_CLINICAL_LAB_INDICES', [0, 1, 4, 8, 9])
        n_features = len(lab_indices)
        result = np.zeros(n_features, dtype=np.float32)

        lab_values = self.lab_values[patient_idx]   # (T, L)
        lab_mask = self.lab_mask[patient_idx]         # (T, L)

        for i, lab_idx in enumerate(lab_indices):
            # Search backwards from t_month-1 (0-indexed) to find last observed
            for t in range(min(t_month, lab_values.shape[0]) - 1, -1, -1):
                if lab_mask[t, lab_idx] > 0:
                    result[i] = lab_values[t, lab_idx]
                    break
        return result

    def __getitem__(self, idx: Union[int, Tuple[int, int]]) -> Dict[str, torch.Tensor]:
        """
 Get item by index.

 If idx is int: returns sample at patient's max valid t (default behavior)
 If idx is (patient_idx, t_month): returns sample at specified t
 """
        if isinstance(idx, tuple):
            patient_idx, t_month = idx
            return self.get_sample_at_t(patient_idx, t_month)
        else:
            # Default: use max valid t
            patient_idx = idx
            t_month = self.max_valid_t[patient_idx]
            if t_month < self.cfg.MIN_T_MONTHS:
                t_month = self.cfg.MIN_T_MONTHS
            return self.get_sample_at_t(patient_idx, t_month)

    def get_normalization_stats(self) -> Dict:
        """Get normalization statistics for transfer to validation set."""
        return {
            'lab_stats': self.lab_stats,
            'age_scaler': self.age_scaler
        }

    def get_n_patients_by_t(self) -> Dict[int, int]:
        return self._n_patients_by_t

    def get_n_events_by_t(self) -> Dict[int, int]:
        return self._n_events_by_t

    def get_valid_t_list(self, patient_idx: int) -> List[int]:
        return self.valid_t_lists[patient_idx]

    def get_max_valid_t(self, patient_idx: int) -> int:
        return int(self.max_valid_t[patient_idx])


# ==================== Patient Epoch Sampler ====================

class PatientEpochSampler:
    """
 Assigns K t-values per patient per epoch and creates t-fixed batches.
    Now supports PATIENT_PASSES_PER_EPOCH (K) — each patient appears
 K times per epoch, each with a different t (without replacement when
 possible). This dramatically improves mid-t coverage.

 Each epoch:
 1. For each patient, sample K distinct t_months (or fewer if valid_ts < K)
 2. Group (patient_idx, t_month) pairs by t
 3. Yield batches of pairs, all with same t_month
 """

    def __init__(
        self,
        dataset: PatientSurvivalDataset,
        cfg: Config,
        batch_size: int = 64,
        min_events_per_batch: int = 2,
        random_seed: int = 42
    ):
        self.dataset = dataset
        self.cfg = cfg
        self.batch_size = batch_size
        self.min_events_per_batch = min_events_per_batch

        self.plt_cfg = cfg.PATIENT_LEVEL_TRAINING
        self._random_state = np.random.RandomState(random_seed)

        self._current_epoch = 0
        self._t_assignments = None  # Dict[int, List[int]]: patient_idx -> [t1, t2, ...]
        self._t_weights = self._compute_t_weights()

    def _compute_t_weights(self) -> Dict[int, float]:
        """Compute weights for t sampling based on strategy."""
        n_events = self.dataset.get_n_events_by_t()
        n_patients = self.dataset.get_n_patients_by_t()

        weights = {}
        alpha = self.cfg.BALANCED_T_ALPHA

        for t in self.cfg.T_GRID_MONTHS:
            n_ev = n_events.get(t, 0)
            n_pt = n_patients.get(t, 0)

            if n_ev >= 1 and n_pt >= 1:
                weights[t] = (n_ev ** alpha) * (1.0 / (n_pt ** (1 - alpha)))
            else:
                weights[t] = 0.0

        total = sum(weights.values())
        if total > 0:
            weights = {t: w / total for t, w in weights.items()}
        else:
            valid_ts = [t for t in self.cfg.T_GRID_MONTHS]
            weights = {t: 1.0 / len(valid_ts) for t in valid_ts}

        return weights

    def set_epoch(self, epoch: int):
        """Set current epoch (triggers t re-assignment if configured)."""
        self._current_epoch = epoch

        if self.plt_cfg.RESAMPLE_T_EACH_EPOCH or self._t_assignments is None:
            self._assign_t_to_patients()

    def _assign_t_to_patients(self):
        """
    Assign K t-values to each patient for this epoch.

 For each patient, generates up to K distinct t_months (without replacement
 when possible). First t is sampled via the configured strategy; remaining
 K-1 are drawn uniformly from remaining valid_ts.

 Stores: self._t_assignments = {patient_idx: [t1, t2, ...]}
 """
        strategy = self.plt_cfg.T_ASSIGNMENT_STRATEGY
        late_bias = self.plt_cfg.LATE_T_BIAS
        min_t = self.cfg.get_curriculum_min_t(self._current_epoch)
        K = getattr(self.plt_cfg, 'PATIENT_PASSES_PER_EPOCH', 1)

        # Get landmark mixture parameters
        p_landmark = getattr(self.plt_cfg, 'LANDMARK_MIX_PROB', 0.8)
        raw_weights = getattr(self.plt_cfg, 'LANDMARK_MIX_WEIGHTS', None)
        landmarks = list(self.cfg.PRIMARY_LANDMARKS)

        if raw_weights is not None and len(raw_weights) == len(landmarks):
            landmark_weights = np.array(raw_weights, dtype=np.float32)
        else:
            landmark_weights = np.ones(len(landmarks), dtype=np.float32)
        if landmark_weights.sum() > 0:
            landmark_weights = landmark_weights / landmark_weights.sum()

        n_patients = len(self.dataset)
        self._t_assignments = {}
        self._t_sample_counts = {}

        for patient_idx in range(n_patients):
            valid_ts = self.dataset.get_valid_t_list(patient_idx)
            valid_ts = [t for t in valid_ts if t >= min_t]

            if not valid_ts:
                self._t_assignments[patient_idx] = []
                continue

            # Sample up to K distinct t-values for this patient
            selected_ts = []
            remaining = list(valid_ts)

            for k in range(K):
                if not remaining:
                    break  # exhausted all valid t-values

                if k == 0:
                    # First pass: use configured strategy
                    t_selected = self._sample_one_t(
                        remaining, strategy, late_bias, p_landmark,
                        landmarks, landmark_weights
                    )
                else:
                    # Subsequent passes: uniform from remaining (diverse coverage)
                    t_selected = int(self._random_state.choice(remaining))

                selected_ts.append(t_selected)
                # Remove from remaining for without-replacement behavior
                if t_selected in remaining:
                    remaining.remove(t_selected)

            self._t_assignments[patient_idx] = selected_ts

            for t_sel in selected_ts:
                self._t_sample_counts[t_sel] = self._t_sample_counts.get(t_sel, 0) + 1

    def _sample_one_t(self, valid_ts, strategy, late_bias, p_landmark,
                      landmarks, landmark_weights):
        """Sample a single t from valid_ts using the configured strategy."""
        if strategy == 'latest':
            return max(valid_ts)

        elif strategy == 'random':
            return int(self._random_state.choice(valid_ts))

        elif strategy == 'curriculum_weighted':
            valid_landmarks = [t for t in landmarks if t in valid_ts]
            use_landmark = (
                len(valid_landmarks) > 0 and
                self._random_state.random() < p_landmark
            )

            if use_landmark:
                vlw = []
                for i, t in enumerate(landmarks):
                    if t in valid_landmarks:
                        vlw.append(landmark_weights[i])
                vlw = np.array(vlw, dtype=np.float32)
                if vlw.sum() > 0:
                    vlw = vlw / vlw.sum()
                    return int(self._random_state.choice(valid_landmarks, p=vlw))
                else:
                    return int(self._random_state.choice(valid_landmarks))
            else:
                weights = np.array([self._t_weights.get(t, 0) for t in valid_ts])
                if late_bias > 0:
                    positions = np.arange(len(valid_ts)) / max(len(valid_ts) - 1, 1)
                    late_w = positions ** late_bias
                    weights = weights * (1 - late_bias) + late_w * late_bias
                if weights.sum() > 0:
                    weights = weights / weights.sum()
                    return int(self._random_state.choice(valid_ts, p=weights))
                else:
                    return int(self._random_state.choice(valid_ts))

        elif strategy == 'event_biased':
            n_events = self.dataset.get_n_events_by_t()
            weights = np.array([n_events.get(t, 0) for t in valid_ts], dtype=np.float32)
            if weights.sum() > 0:
                weights = weights / weights.sum()
                return int(self._random_state.choice(valid_ts, p=weights))
            else:
                return int(self._random_state.choice(valid_ts))

        elif strategy == 'bin_balanced':
            bins_def = self.cfg.PATIENT_POOLED.BINS_MONTHS
            n_events_by_t = self.dataset.get_n_events_by_t()

            bin_to_valid = {}
            for t in valid_ts:
                for bi, (t_lo, t_hi) in enumerate(bins_def):
                    if t_lo <= t <= t_hi:
                        bin_to_valid.setdefault(bi, []).append(t)
                        break

            if bin_to_valid:
                chosen_bin = int(self._random_state.choice(list(bin_to_valid.keys())))
                ts_in_bin = bin_to_valid[chosen_bin]
                w = np.array([max(n_events_by_t.get(t, 0), 0.1) for t in ts_in_bin],
                             dtype=np.float32)
                w /= w.sum()
                return int(self._random_state.choice(ts_in_bin, p=w))
            else:
                return int(self._random_state.choice(valid_ts))

        else:
            return max(valid_ts)

    def get_t_sample_distribution(self) -> Dict[int, int]:
        """Get the t sampling distribution for the current epoch."""
        return getattr(self, '_t_sample_counts', {})

    def get_batches(self) -> List[List[Tuple[int, int]]]:
        """
 Generate list of batches for this epoch.
    Global event pool injection — when a t-group has 0 events, inject
 event patients from a precomputed pool (all patients with os_status==1
 whose t is valid). This eliminates wasted 0-event batches for Cox.
    Each patient may have K assigned t-values.
    Event-first packing within each t-group.
 """
        if self._t_assignments is None:
            self._assign_t_to_patients()

        # Group (patient_idx, t_month) pairs by t
        t_to_patients: Dict[int, List[int]] = {}
        for patient_idx, t_list in self._t_assignments.items():
            if not t_list:
                continue
            for t_month in t_list:
                if t_month not in t_to_patients:
                    t_to_patients[t_month] = []
                t_to_patients[t_month].append(patient_idx)
        is_cox = not self.cfg.is_discrete_head()
        event_pool_by_t: Dict[int, List[int]] = {}
        if is_cox:
            n_patients_total = len(self.dataset)
            for t_month in t_to_patients.keys():
                pool = []
                for p_idx in range(n_patients_total):
                    if self.dataset.os_status_original[p_idx] == 1:
                        valid_ts = self.dataset.get_valid_t_list(p_idx)
                        if t_month in valid_ts:
                            pool.append(p_idx)
                if pool:
                    event_pool_by_t[t_month] = pool

        # Create batches for each t
        all_batches = []

        for t_month in sorted(t_to_patients.keys()):
            patients = t_to_patients[t_month]
            event_patients = [p for p in patients if self.dataset._event_within_horizon(p, t_month)]
            non_event_patients = [p for p in patients if not self.dataset._event_within_horizon(p, t_month)]

            self._random_state.shuffle(event_patients)
            self._random_state.shuffle(non_event_patients)

            n_events_total = len(event_patients)

            if n_events_total == 0:
                pool = event_pool_by_t.get(t_month, [])
                if pool and is_cox:
                    # Inject min_events_per_batch events into each batch of non-event patients
                    min_ev = self.min_events_per_batch
                    for i in range(0, len(non_event_patients), self.batch_size - min_ev):
                        batch_non = non_event_patients[i:i + self.batch_size - min_ev]
                        if not batch_non:
                            break
                        # Sample events from pool (with replacement if pool is small)
                        n_inject = min(min_ev, self.batch_size - len(batch_non))
                        replace = len(pool) < n_inject
                        injected = list(self._random_state.choice(pool, size=n_inject, replace=replace))
                        batch_all = [(p, t_month) for p in injected + batch_non]
                        self._random_state.shuffle(batch_all)
                        all_batches.append(batch_all)
                else:
                    # Discrete head or no pool: create batches anyway (discrete learns from all)
                    for i in range(0, len(non_event_patients), self.batch_size):
                        batch_patients = non_event_patients[i:i + self.batch_size]
                        batch = [(p, t_month) for p in batch_patients]
                        all_batches.append(batch)
                continue
            # so each batch gets at least min_events_per_batch events
            n_total = len(patients)
            n_batches_needed = max(1, int(np.ceil(n_total / self.batch_size)))

            # Ensure we don't create more batches than we can fill with events
            min_ev = self.min_events_per_batch
            max_batches_with_events = max(1, n_events_total // min_ev) if min_ev > 0 else n_batches_needed
            n_batches_needed = min(n_batches_needed, max_batches_with_events)

            # Distribute event patients across batches (round-robin)
            batch_lists = [[] for _ in range(n_batches_needed)]
            for i, ep in enumerate(event_patients):
                batch_lists[i % n_batches_needed].append(ep)

            # Fill remaining slots with non-event patients
            non_event_idx = 0
            for b in range(n_batches_needed):
                remaining = self.batch_size - len(batch_lists[b])
                while remaining > 0 and non_event_idx < len(non_event_patients):
                    batch_lists[b].append(non_event_patients[non_event_idx])
                    non_event_idx += 1
                    remaining -= 1

            # Handle leftover non-event patients (create additional batches if needed)
            while non_event_idx < len(non_event_patients):
                overflow = []
                while len(overflow) < self.batch_size and non_event_idx < len(non_event_patients):
                    overflow.append(non_event_patients[non_event_idx])
                    non_event_idx += 1
                # Try to attach a few event patients to overflow batches too
                if event_patients and len(overflow) < self.batch_size:
                    # Recycle some event patients for training signal
                    n_recycle = min(min_ev, len(event_patients), self.batch_size - len(overflow))
                    recycled = list(self._random_state.choice(event_patients, size=n_recycle, replace=False))
                    overflow.extend(recycled)
                batch_lists.append(overflow)

            for bl in batch_lists:
                self._random_state.shuffle(bl)
                batch = [(p, t_month) for p in bl]
                all_batches.append(batch)

        # Shuffle batches across t values
        self._random_state.shuffle(all_batches)

        return all_batches

    def __iter__(self) -> Iterator[List[Tuple[int, int]]]:
        """Iterate over batches."""
        return iter(self.get_batches())

    def __len__(self) -> int:
        """Return number of batches."""
        return len(self.get_batches())


# ==================== Patient T-Fixed Batch Sampler ====================

class PatientTFixedBatchSampler(Sampler):
    """
 PyTorch-compatible batch sampler for patient-level training.

 Works with PatientEpochSampler to generate t-fixed batches.
 """

    def __init__(
        self,
        dataset: PatientSurvivalDataset,
        cfg: Config,
        batch_size: int = 64,
        min_events_per_batch: int = 2
    ):
        self.dataset = dataset
        self.cfg = cfg
        self.batch_size = batch_size
        self.min_events_per_batch = min_events_per_batch

        self.epoch_sampler = PatientEpochSampler(
            dataset=dataset,
            cfg=cfg,
            batch_size=batch_size,
            min_events_per_batch=min_events_per_batch,
            random_seed=cfg.PATIENT_LEVEL_TRAINING.RANDOM_SEED
        )

        self._current_epoch = 0
        self._batches = None

    def set_epoch(self, epoch: int):
        """Set epoch for sampler."""
        self._current_epoch = epoch
        self.epoch_sampler.set_epoch(epoch)
        self._batches = None

    def __iter__(self):
        """Iterate over batch indices."""
        self.epoch_sampler.set_epoch(self._current_epoch)
        self._batches = self.epoch_sampler.get_batches()

        for batch in self._batches:
            yield batch

    def __len__(self) -> int:
        """Return number of batches."""
        if self._batches is None:
            self.epoch_sampler.set_epoch(self._current_epoch)
            self._batches = self.epoch_sampler.get_batches()
        return len(self._batches)


# ==================== Patient Collate Function ====================

class DynamicSurvivalDataset(Dataset):
    """
 Dataset for dynamic-t survival analysis.


 """

    def __init__(
        self,
        cfg: Config,
        split: str = 'train',
        lab_stats: Optional[Dict] = None,
        age_scaler: Optional[RobustScaler] = None,
        fixed_t_month: Optional[int] = None,
        patient_subset: Optional[set] = None,
    ):
        self.cfg = cfg
        self.split = split
        self.is_train = (split == 'train')
        self.fixed_t_month = fixed_t_month
        self.patient_subset = patient_subset

        self.data_path = cfg.TRAIN_DATA_PATH if split == 'train' else cfg.VAL_DATA_PATH

        print(f"\n{'='*60}")
        mode_str = "Dynamic-t" if cfg.DYNAMIC_T_INPUT else "Landmark"
        t_str = f"(fixed t={fixed_t_month})" if fixed_t_month else "(random t)"
        print(f"Loading {split.upper()} dataset: {mode_str} {t_str}")
        print(f"{'='*60}")
        print(f"Data path: {self.data_path}")

        self._load_patient_info()
        if self.patient_subset is not None:
            self._filter_to_subset(self.patient_subset)

        self._load_labs(lab_stats)
        self._load_drugs()
        self._load_demographics(age_scaler)
        self._load_images()
        self._load_expression()
        self._load_mutation()

        self._precompute_obs_masks()
        self._precompute_tslo()

        if not self.fixed_t_month:
            self._apply_min_followup_filter()

        if self.fixed_t_month is not None:
            self._apply_fixed_t_filter()

        if self.is_train and self.fixed_t_month is None:
            self._t_sampling_weights = self._compute_t_sampling_weights()
        else:
            self._t_sampling_weights = None

        print(f"\nDataset ready: {len(self)} samples")
        raw_events = int(self.os_status_original.sum())
        if self.cfg.is_discrete_head() and self.fixed_t_month is not None:
            max_h = self.cfg.DISCRETE_HAZARD.MAX_HORIZON_DAYS
            t_days = self.fixed_t_month * self.cfg.TIME_BIN_SIZE_DAYS
            residuals = self.os_days_original - t_days
            within_h = int(((self.os_status_original == 1) & (residuals <= max_h)).sum())
            print(f"  Events (raw): {raw_events} ({raw_events/len(self)*100:.1f}%)")
            print(f"  Events (within {max_h}d horizon): {within_h}")
        else:
            print(f"  Events: {raw_events} ({self.os_status_original.mean()*100:.1f}%)")
        print(f"{'='*60}\n")

    def _load_patient_info(self):
        info_path = os.path.join(self.data_path, "patient_info.csv")

        if not os.path.exists(info_path):
            raise FileNotFoundError(f"Patient info not found: {info_path}")

        df = pd.read_csv(info_path)

        self.patient_ids = df[self.cfg.PATIENT_ID_COL].astype(str).tolist()
        self.patient_id_to_idx = {pid: i for i, pid in enumerate(self.patient_ids)}

        if 'os_days_original' in df.columns:
            self.os_days_original = df['os_days_original'].values.astype(np.float32)
        else:
            self.os_days_original = df[self.cfg.OS_DAYS_COL].values.astype(np.float32)

        self.os_status_original = df[self.cfg.OS_STATUS_COL].values.astype(np.float32)

        self._raw_age = df.get('age_years', pd.Series([60]*len(df))).values.astype(np.float32)
        self._raw_gender = df.get('gender_binary', pd.Series([0]*len(df))).values.astype(np.float32)

        self._n_patients = len(self.patient_ids)
        print(f"  Loaded patient info: {self._n_patients} patients")

    def _filter_to_subset(self, subset_pids: set):
        """Filter to patient subset (for CV fold support)."""
        keep_idx = [i for i, pid in enumerate(self.patient_ids) if pid in subset_pids]
        n_before = len(self.patient_ids)
        self.patient_ids = [self.patient_ids[i] for i in keep_idx]
        self.patient_id_to_idx = {pid: i for i, pid in enumerate(self.patient_ids)}
        self.os_days_original = self.os_days_original[keep_idx]
        self.os_status_original = self.os_status_original[keep_idx]
        self._raw_age = self._raw_age[keep_idx]
        self._raw_gender = self._raw_gender[keep_idx]
        self._n_patients = len(self.patient_ids)
        print(f"  Filtered to subset: {n_before} → {self._n_patients} patients")

    def _precompute_obs_masks(self):
        self.lab_obs_mask = (self.lab_mask.sum(axis=-1) > 0)
        self.drug_obs_mask = (self.drug_usage.sum(axis=-1) > 0)

    def _precompute_tslo(self):
        md = self.cfg.MISSING_DATA
        N = len(self.patient_ids)
        T = self.cfg.NUM_TIME_BINS
        L = self.cfg.NUM_LAB_TYPES

        max_val = md.TSLO_MAX_VALUE

        if md.USE_LAB_TSLO:
            self.lab_tslo = np.zeros((N, T, L), dtype=np.float32)
            for i in range(N):
                self.lab_tslo[i] = compute_tslo(self.lab_mask[i] > 0, max_value=max_val)
        else:
            self.lab_tslo = None

        if md.USE_DRUG_TSLO:
            self.drug_tslo = np.zeros((N, T), dtype=np.float32)
            for i in range(N):
                self.drug_tslo[i] = compute_tslo_any(self.drug_usage[i] > 0, max_value=max_val)
        else:
            self.drug_tslo = None

    def _apply_min_followup_filter(self):
        min_followup = self.cfg.MIN_T_MONTHS * self.cfg.TIME_BIN_SIZE_DAYS + self.cfg.POST_T_BUFFER_DAYS
        keep = self.os_days_original > min_followup

        n_before = len(self.patient_ids)

        self.patient_ids = [p for p, k in zip(self.patient_ids, keep) if k]
        self.patient_id_to_idx = {pid: i for i, pid in enumerate(self.patient_ids)}
        self.os_days_original = self.os_days_original[keep]
        self.os_status_original = self.os_status_original[keep]
        self._raw_age = self._raw_age[keep]
        self._raw_gender = self._raw_gender[keep]
        self.lab_values = self.lab_values[keep]
        self.lab_mask = self.lab_mask[keep]
        self.lab_obs_mask = self.lab_obs_mask[keep]
        self.drug_usage = self.drug_usage[keep]
        self.drug_obs_mask = self.drug_obs_mask[keep]
        self.demographics = self.demographics[keep]
        self.images = self.images[keep]
        self.image_mask = self.image_mask[keep]
        if hasattr(self, 'expression') and self.expression.shape[0] > 0:
            self.expression = self.expression[keep]
            self.expression_mask = self.expression_mask[keep]
        if hasattr(self, 'mutation') and self.mutation.shape[0] > 0:
            self.mutation = self.mutation[keep]
            self.mutation_mask = self.mutation_mask[keep]

        if self.lab_tslo is not None:
            self.lab_tslo = self.lab_tslo[keep]
        if self.drug_tslo is not None:
            self.drug_tslo = self.drug_tslo[keep]

        n_after = len(self.patient_ids)
        print(f"  Min followup filter: {n_before} -> {n_after}")

    def _apply_fixed_t_filter(self):
        t_days = self.fixed_t_month * self.cfg.TIME_BIN_SIZE_DAYS
        buf = self.cfg.POST_T_BUFFER_DAYS

        keep = (self.os_days_original - t_days) > buf

        n_before = len(self.patient_ids)

        self.patient_ids = [p for p, k in zip(self.patient_ids, keep) if k]
        self.patient_id_to_idx = {pid: i for i, pid in enumerate(self.patient_ids)}
        self.os_days_original = self.os_days_original[keep]
        self.os_status_original = self.os_status_original[keep]
        self._raw_age = self._raw_age[keep]
        self._raw_gender = self._raw_gender[keep]
        self.lab_values = self.lab_values[keep]
        self.lab_mask = self.lab_mask[keep]
        self.lab_obs_mask = self.lab_obs_mask[keep]
        self.drug_usage = self.drug_usage[keep]
        self.drug_obs_mask = self.drug_obs_mask[keep]
        self.demographics = self.demographics[keep]
        self.images = self.images[keep]
        self.image_mask = self.image_mask[keep]
        if hasattr(self, 'expression') and self.expression.shape[0] > 0:
            self.expression = self.expression[keep]
            self.expression_mask = self.expression_mask[keep]
        if hasattr(self, 'mutation') and self.mutation.shape[0] > 0:
            self.mutation = self.mutation[keep]
            self.mutation_mask = self.mutation_mask[keep]

        if self.lab_tslo is not None:
            self.lab_tslo = self.lab_tslo[keep]
        if self.drug_tslo is not None:
            self.drug_tslo = self.drug_tslo[keep]

        n_after = len(self.patient_ids)
        print(f"  Fixed-t filter (t={self.fixed_t_month}m): {n_before} -> {n_after}")

    def _compute_t_sampling_weights(self) -> Dict[int, float]:
        weights = {}
        for t in self.cfg.T_GRID_MONTHS:
            weights[t] = 1.0 / len(self.cfg.T_GRID_MONTHS)
        return weights

    def _load_labs(self, lab_stats):
        lab_path = os.path.join(self.data_path, "lab_timeseries.csv")

        N = self._n_patients
        T = self.cfg.NUM_TIME_BINS
        L = self.cfg.NUM_LAB_TYPES

        self.lab_values = np.zeros((N, T, L), dtype=np.float32)
        self.lab_mask = np.zeros((N, T, L), dtype=np.float32)

        if not os.path.exists(lab_path):
            self.lab_stats = None
            return

        df = pd.read_csv(lab_path)
        df['patient_id'] = df['patient_id'].astype(str)

        lab_name_to_idx = {name: i for i, name in enumerate(self.cfg.LAB_NAMES)}

        for _, row in df.iterrows():
            pid = str(row['patient_id'])
            if pid not in self.patient_id_to_idx:
                continue

            patient_idx = self.patient_id_to_idx[pid]
            bin_idx = int(row['bin_idx'])
            lab_name = row['lab_name']

            if lab_name not in lab_name_to_idx:
                continue

            lab_idx = lab_name_to_idx[lab_name]

            if 0 <= bin_idx < T and 0 <= lab_idx < L:
                self.lab_values[patient_idx, bin_idx, lab_idx] = float(row['lab_value'])
                self.lab_mask[patient_idx, bin_idx, lab_idx] = 1.0

        if lab_stats is None and self.is_train:
            self.lab_stats = {}
            for lab_idx, lab_name in enumerate(self.cfg.LAB_NAMES):
                mask = self.lab_mask[:, :, lab_idx] > 0
                if mask.sum() > 0:
                    values = self.lab_values[:, :, lab_idx][mask]
                    self.lab_stats[lab_name] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)) + 1e-8
                    }
                else:
                    self.lab_stats[lab_name] = {'mean': 0.0, 'std': 1.0}
        else:
            self.lab_stats = lab_stats

        if self.lab_stats is not None:
            for lab_idx, lab_name in enumerate(self.cfg.LAB_NAMES):
                if lab_name in self.lab_stats:
                    mean = self.lab_stats[lab_name]['mean']
                    std = self.lab_stats[lab_name]['std']
                    mask = self.lab_mask[:, :, lab_idx] > 0
                    self.lab_values[:, :, lab_idx][mask] = \
                        (self.lab_values[:, :, lab_idx][mask] - mean) / std

    def _load_drugs(self):
        drug_path = os.path.join(self.data_path, "drug_usage.csv")

        N = self._n_patients
        T = self.cfg.NUM_TIME_BINS
        D = self.cfg.NUM_DRUG_TYPES

        self.drug_usage = np.zeros((N, T, D), dtype=np.float32)

        if not os.path.exists(drug_path):
            return

        df = pd.read_csv(drug_path)
        df['patient_id'] = df['patient_id'].astype(str)

        for _, row in df.iterrows():
            pid = str(row['patient_id'])
            if pid not in self.patient_id_to_idx:
                continue

            patient_idx = self.patient_id_to_idx[pid]
            bin_idx = int(row['bin_idx'])

            if 0 <= bin_idx < T:
                for drug_idx, drug_name in enumerate(self.cfg.DRUG_TYPES):
                    if drug_name in row:
                        self.drug_usage[patient_idx, bin_idx, drug_idx] = float(row[drug_name])

    def _load_demographics(self, age_scaler):
        N = self._n_patients

        if age_scaler is None and self.is_train:
            self.age_scaler = RobustScaler()
            age_scaled = self.age_scaler.fit_transform(self._raw_age.reshape(-1, 1)).flatten()
        elif age_scaler is not None:
            self.age_scaler = age_scaler
            age_scaled = self.age_scaler.transform(self._raw_age.reshape(-1, 1)).flatten()
        else:
            self.age_scaler = None
            age_scaled = (self._raw_age - 60) / 15

        self.demographics = np.stack([
            age_scaled.astype(np.float32),
            self._raw_gender.astype(np.float32)
        ], axis=1)

    def _load_images(self):
        image_path = os.path.join(self.data_path, "images.npy")
        image_ids_path = os.path.join(self.data_path, "image_patient_ids.npy")

        N = self._n_patients
        H = getattr(self.cfg, 'IMAGE_HEIGHT', 224)
        W = getattr(self.cfg, 'IMAGE_WIDTH', 224)
        C = self.cfg.IMAGE_INPUT_CHANNELS

        self.images = np.zeros((N, H, W, C), dtype=np.float32)
        self.image_mask = np.zeros(N, dtype=np.float32)

        if not os.path.exists(image_path) or not os.path.exists(image_ids_path):
            return

        images_raw = np.load(image_path)
        image_ids_raw = np.load(image_ids_path, allow_pickle=True)
        image_ids_raw = [str(pid) for pid in image_ids_raw]

        image_id_to_raw_idx = {pid: i for i, pid in enumerate(image_ids_raw)}

        matched = 0
        for patient_idx, pid in enumerate(self.patient_ids):
            if pid in image_id_to_raw_idx:
                raw_idx = image_id_to_raw_idx[pid]
                self.images[patient_idx] = images_raw[raw_idx]
                self.image_mask[patient_idx] = 1.0
                matched += 1

    def _load_expression(self):
        """Load raw gene expression vectors (same logic as PatientSurvivalDataset)."""
        N = self._n_patients
        split = getattr(self, 'split', 'train')

        if split == 'train':
            expr_path = os.path.join(self.cfg.ORIGINAL_TRAIN_PATH, 'expr_train.csv')
        else:
            expr_path = os.path.join(self.cfg.ORIGINAL_VAL_PATH, 'expr_val.csv')

        self.expression = np.zeros((N, 0), dtype=np.float32)
        self.expression_mask = np.zeros(N, dtype=np.float32)
        self._n_genes = 0

        if not os.path.exists(expr_path):
            return

        import pandas as pd
        df = pd.read_csv(expr_path)

        id_col = None
        for candidate in ['patient_id', 'PATIENT_ID', 'public_id', 'PUBLIC_ID', 'sample_id']:
            if candidate in df.columns:
                id_col = candidate
                break
        if id_col is None:
            id_col = df.columns[0]

        gene_cols = [c for c in df.columns if c != id_col]
        self._n_genes = len(gene_cols)

        expr_ids = [str(x) for x in df[id_col]]
        expr_id_to_idx = {pid: i for i, pid in enumerate(expr_ids)}
        expr_matrix = df[gene_cols].values.astype(np.float32)

        gene_means = np.nanmean(expr_matrix, axis=0)
        gene_stds = np.nanstd(expr_matrix, axis=0)
        gene_stds[gene_stds < 1e-8] = 1.0
        expr_matrix = (expr_matrix - gene_means) / gene_stds
        np.nan_to_num(expr_matrix, copy=False, nan=0.0)

        self.expression = np.zeros((N, self._n_genes), dtype=np.float32)
        self.expression_mask = np.zeros(N, dtype=np.float32)

        matched = 0
        for patient_idx, pid in enumerate(self.patient_ids):
            if pid in expr_id_to_idx:
                raw_idx = expr_id_to_idx[pid]
                self.expression[patient_idx] = expr_matrix[raw_idx]
                self.expression_mask[patient_idx] = 1.0
                matched += 1

        coverage = matched / max(N, 1) * 100
        print(f"  Loaded expression: {self._n_genes} genes, coverage={coverage:.1f}%")

    def _load_mutation(self):
        """Load binary mutation matrix. Falls back to zeros if not found."""
        N = self._n_patients
        split = getattr(self, 'split', 'train')

        if split == 'train':
            mut_path = os.path.join(self.cfg.ORIGINAL_TRAIN_PATH, 'mut_train.csv')
        else:
            mut_path = os.path.join(self.cfg.ORIGINAL_VAL_PATH, 'mut_val.csv')

        self.mutation = np.zeros((N, 0), dtype=np.float32)
        self.mutation_mask = np.zeros(N, dtype=np.float32)
        self._n_mut_genes = 0

        if not os.path.exists(mut_path):
            print(f"  Mutation data not found: {mut_path}")
            return

        import pandas as pd
        df = pd.read_csv(mut_path)

        id_col = None
        for candidate in ['patient_id', 'PATIENT_ID', 'public_id', 'PUBLIC_ID', 'sample_id']:
            if candidate in df.columns:
                id_col = candidate
                break
        if id_col is None:
            id_col = df.columns[0]

        gene_cols = [c for c in df.columns if c != id_col]
        self._n_mut_genes = len(gene_cols)

        mut_ids = [str(x) for x in df[id_col]]
        mut_id_to_idx = {pid: i for i, pid in enumerate(mut_ids)}
        mut_matrix = df[gene_cols].values.astype(np.float32)
        np.nan_to_num(mut_matrix, copy=False, nan=0.0)

        self.mutation = np.zeros((N, self._n_mut_genes), dtype=np.float32)
        self.mutation_mask = np.zeros(N, dtype=np.float32)

        matched = 0
        for patient_idx, pid in enumerate(self.patient_ids):
            if pid in mut_id_to_idx:
                raw_idx = mut_id_to_idx[pid]
                self.mutation[patient_idx] = mut_matrix[raw_idx]
                self.mutation_mask[patient_idx] = 1.0
                matched += 1

        coverage = matched / max(N, 1) * 100
        print(f"  Loaded mutation: {self._n_mut_genes} genes, coverage={coverage:.1f}%")

    def __len__(self) -> int:
        return len(self.patient_ids)

    def _sample_t_month(self, idx: int) -> int:
        if self.fixed_t_month is not None:
            return int(self.fixed_t_month)

        time_bin_days = self.cfg.TIME_BIN_SIZE_DAYS
        max_days = self.os_days_original[idx] - self.cfg.POST_T_BUFFER_DAYS
        max_t = int(max_days // time_bin_days)
        max_t = min(max_t, self.cfg.MAX_T_MONTHS)
        max_t = max(max_t, 1)

        min_t = self.cfg.MIN_T_MONTHS

        if max_t < min_t:
            return min_t

        return int(np.random.randint(min_t, max_t + 1))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        md = cfg.MISSING_DATA

        t_month = self._sample_t_month(idx)
        time_bin_days = cfg.TIME_BIN_SIZE_DAYS
        t_days = float(t_month * time_bin_days)

        os_days = float(self.os_days_original[idx] - t_days)
        os_status = float(self.os_status_original[idx])

        if os_days <= 0:
            raise ValueError(
                f"Non-positive residual time in DynamicSurvivalDataset: "
                f"idx={idx}, fixed_t_month={self.fixed_t_month}, "
                f"os_days_original={self.os_days_original[idx]}, "
                f"t_month={t_month}, t_days={t_days}, residual={os_days}"
            )
        if cfg.is_discrete_head():
            max_horizon = float(cfg.DISCRETE_HAZARD.MAX_HORIZON_DAYS)
            if os_days > max_horizon:
                os_days = max_horizon
                os_status = 0.0

        T = cfg.NUM_TIME_BINS
        L = cfg.NUM_LAB_TYPES
        D = cfg.NUM_DRUG_TYPES

        window_mask = np.arange(T) < t_month

        lab_obs_mask_patient = self.lab_obs_mask[idx]

        if md.LAB_ATTEND_EMPTY_BINS:
            lab_attn_mask = window_mask.copy()
        else:
            lab_attn_mask = window_mask & lab_obs_mask_patient

        lab_values = self.lab_values[idx].copy()
        lab_values[~window_mask] = 0

        lab_mask = self.lab_mask[idx].copy()
        lab_mask[~window_mask] = 0

        if self.lab_tslo is not None:
            lab_tslo = self.lab_tslo[idx].copy()
            lab_tslo[~window_mask] = 0
            lab_tslo = lab_tslo / md.TSLO_NORM_FACTOR
        else:
            lab_tslo = np.zeros((T, L), dtype=np.float32)

        lab_density = (lab_mask.sum(axis=-1) / L).astype(np.float32)
        lab_density[~window_mask] = 0

        lab_any = lab_obs_mask_patient.astype(np.float32)
        lab_any[~window_mask] = 0

        drug_obs_mask_patient = self.drug_obs_mask[idx]

        if md.DRUG_ATTEND_EMPTY_BINS:
            drug_attn_mask = window_mask.copy()
        else:
            drug_attn_mask = window_mask & drug_obs_mask_patient

        drug_usage = self.drug_usage[idx].copy()
        drug_usage[~window_mask] = 0

        if self.drug_tslo is not None:
            drug_tslo = self.drug_tslo[idx].copy()
            drug_tslo[~window_mask] = 0
            drug_tslo = drug_tslo / md.TSLO_NORM_FACTOR
        else:
            drug_tslo = np.zeros(T, dtype=np.float32)

        drug_density = (drug_usage.sum(axis=-1) / D).astype(np.float32)
        drug_density[~window_mask] = 0

        drug_any = drug_obs_mask_patient.astype(np.float32)
        drug_any[~window_mask] = 0

        demographics = self.demographics[idx]
        image = self.images[idx].transpose(2, 0, 1).astype(np.float32)
        image_mask = self.image_mask[idx]
        lab_trend = None
        if getattr(cfg, 'USE_LAB_TREND_FEATURES', False):
            lab_trend = self._compute_lab_trends(lab_values, lab_mask, t_month, cfg)

        sample = {
            'patient_id': self.patient_ids[idx],

            'image': torch.from_numpy(image),
            'image_mask': torch.tensor(image_mask, dtype=torch.float32),

            'lab_values': torch.from_numpy(lab_values),
            'lab_mask': torch.from_numpy(lab_mask),
            'lab_obs_mask': torch.from_numpy(lab_obs_mask_patient.astype(np.float32)),
            'lab_attn_mask': torch.from_numpy(lab_attn_mask.astype(np.bool_)),
            'lab_tslo': torch.from_numpy(lab_tslo),
            'lab_density': torch.from_numpy(lab_density),
            'lab_any': torch.from_numpy(lab_any),

            'drug_usage': torch.from_numpy(drug_usage),
            'drug_obs_mask': torch.from_numpy(drug_obs_mask_patient.astype(np.float32)),
            'drug_attn_mask': torch.from_numpy(drug_attn_mask.astype(np.bool_)),
            'drug_tslo': torch.from_numpy(drug_tslo),
            'drug_density': torch.from_numpy(drug_density),
            'drug_any': torch.from_numpy(drug_any),

            'window_mask': torch.from_numpy(window_mask.astype(np.bool_)),
            'time_mask': torch.from_numpy(window_mask.astype(np.float32)),
            'drug_mask': torch.from_numpy(window_mask.astype(np.float32)),

            'demographics': torch.from_numpy(demographics),

            't_month': torch.tensor(t_month, dtype=torch.long),
            't_days': torch.tensor(t_days, dtype=torch.float32),

            'os_days': torch.tensor(os_days, dtype=torch.float32),
            'os_status': torch.tensor(os_status, dtype=torch.float32),

            # Expression (for dual-path student)
            'expression': torch.from_numpy(self.expression[idx].copy()) if hasattr(self, 'expression') and self.expression.shape[1] > 0 else torch.zeros(0),
            'expression_mask': torch.tensor(self.expression_mask[idx] if hasattr(self, 'expression_mask') else 0.0, dtype=torch.float32),

            'mutation': torch.from_numpy(self.mutation[idx].copy()) if hasattr(self, 'mutation') and self.mutation.shape[1] > 0 else torch.zeros(0),
            'mutation_mask': torch.tensor(self.mutation_mask[idx] if hasattr(self, 'mutation_mask') else 0.0, dtype=torch.float32),
        }
        if lab_trend is not None:
            sample['lab_trend'] = torch.from_numpy(lab_trend)

        return sample

    def get_normalization_stats(self) -> Dict:
        return {
            'lab_stats': self.lab_stats,
            'age_scaler': self.age_scaler
        }

    @staticmethod
    def _compute_lab_trends(lab_values: np.ndarray, lab_mask: np.ndarray,
                            t_month: int, cfg) -> np.ndarray:
        """Compute per-lab trend features from the observation window.

        For each lab type, compute over the last W observed time bins:
          - last_value: most recent observed value
          - delta: difference between last and second-to-last observed value
          - slope: linear regression slope over observed values
          - mean: mean of observed values in window
          - var: variance of observed values in window

        Returns:
            np.ndarray of shape (L * 5,) where L = num lab types
        """
        W = getattr(cfg, 'LAB_TREND_WINDOW', 3)
        L = cfg.NUM_LAB_TYPES
        feats = np.zeros(L * 5, dtype=np.float32)

        for j in range(L):
            # Get observed values within window for this lab
            vals_in_window = []
            for t in range(max(0, t_month - W), t_month):
                if lab_mask[t, j] > 0.5:
                    vals_in_window.append(lab_values[t, j])

            if len(vals_in_window) == 0:
                continue  # all zeros (no observed values)

            arr = np.array(vals_in_window, dtype=np.float32)
            base = j * 5
            feats[base + 0] = arr[-1]                         # last_value
            feats[base + 1] = arr[-1] - arr[-2] if len(arr) >= 2 else 0.0  # delta
            # slope via simple linear regression
            if len(arr) >= 2:
                x = np.arange(len(arr), dtype=np.float32)
                x_mean = x.mean()
                y_mean = arr.mean()
                denom = ((x - x_mean) ** 2).sum()
                feats[base + 2] = ((x - x_mean) * (arr - y_mean)).sum() / (denom + 1e-8)
            feats[base + 3] = arr.mean()                      # mean
            feats[base + 4] = arr.var() if len(arr) >= 2 else 0.0  # var

        return feats


# =============================================================================
# Convenience loader factory for evaluation / prediction
# =============================================================================

def create_eval_loader(
    cfg: Config,
    split: str = 'val',
    t_list: Optional[List[int]] = None,
    batch_size: Optional[int] = None,
) -> DataLoader:
    """Create a single DataLoader that iterates over all (patient, t) pairs.

    Concatenates DynamicSurvivalDataset instances (one per t) into a unified
    DataLoader suitable for predict.py and other evaluation code.

    Args:
        cfg: Configuration object.
        split: Dataset split ('val' or 'train').
        t_list: List of landmark months. Defaults to cfg.PRIMARY_LANDMARKS.
        batch_size: Override batch size. Defaults to cfg.BATCH_SIZE.

    Returns:
        A single DataLoader yielding batch dicts with 't_month' key set
        appropriately for each sample.
    """
    from .utils import load_normalization_stats

    if t_list is None:
        t_list = list(list(cfg.PRIMARY_LANDMARKS))
    if batch_size is None:
        batch_size = cfg.BATCH_SIZE

    lab_stats, age_scaler = load_normalization_stats(cfg)

    datasets = []
    for t in t_list:
        ds = DynamicSurvivalDataset(
            cfg, split=split, fixed_t_month=int(t),
            lab_stats=lab_stats, age_scaler=age_scaler,
        )
        if len(ds) > 0:
            datasets.append(ds)

    if not datasets:
        raise ValueError(
            f"No samples found for split='{split}' at t={t_list}. "
            f"Check that data exists in {cfg.VAL_DATA_PATH if split == 'val' else cfg.TRAIN_DATA_PATH}."
        )

    combined = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    return DataLoader(
        combined,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        worker_init_fn=worker_init_fn,
    )
