# -*- coding: utf-8 -*-
"""
Multi-Modal Survival Dataset

Features:
- Drug one-hot encoding (5 classes -> 5 dims)
- Lab time series with observation window filtering
- Administrative censoring for training labels
- Raw outcomes preserved for evaluation

Time handling:
- INPUT: Labs filtered to t_cut = OBS_WINDOW - BUFFER (no future leakage)
- OUTPUT: os_days/os_status admin-censored at ADMIN_CENSOR_DAYS (for Cox loss)
- RAW: os_days_raw/os_status_raw preserved (for evaluation metrics)

Fixed issues:
- Improved binary label logic for censored samples
- Better documentation of time handling
"""

import os
import warnings
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import RobustScaler, StandardScaler, LabelEncoder

from config import Config

warnings.filterwarnings("ignore")


def _safe_float(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


class MMRFMultiModalDataset(Dataset):
    """
    Dataset with Image + Clinical + Lab Time Series
    
    Features:
    - Drug is ONE-HOT encoded (5 classes -> 5 dims)
    - clinical_features: [age_scaled, gender, drug_onehot] = 7 dims
    - Administrative censoring applied to output labels
    - Explicit patient_id to image mapping
    - Lab normalization statistics computed on train and reused for val/test
    - All batch keys are always returned (zeros for disabled modalities)
    """

    def __init__(
        self,
        clinical_path: str,
        images_path: str,
        static_path: str,
        lab_timeseries_path: str = None,
        image_patient_ids_path: str = None,
        mode: str = "train",
        label_encoder: Optional[object] = None,
        scaler: Optional[object] = None,
        lab_norm_params: Optional[Dict[str, np.ndarray]] = None,
        cfg: Optional[Config] = None
    ):
        super().__init__()
        assert mode in ("train", "val", "test")
        self.mode = mode
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.lab_norm_params = lab_norm_params
        
        self.cfg = cfg if cfg is not None else Config()

        print(f"\n[{mode.upper()}] Loading data...")

        self.clinical_df = pd.read_csv(clinical_path)
        self.static_df_raw = pd.read_csv(static_path)

        pid_col = self.cfg.PATIENT_ID_COL
        self.static_df_raw = self.static_df_raw.merge(
            self.clinical_df[[pid_col]], on=pid_col, how="right"
        )

        # Load images with patient_id mapping
        self.images_raw = None
        self.image_patient_ids = None
        if self.cfg.USE_IMAGE and os.path.exists(images_path):
            print(f"  Loading images from {images_path}")
            self.images_raw = np.load(images_path)
            print(f"  Raw images shape: {self.images_raw.shape}")
            
            if image_patient_ids_path and os.path.exists(image_patient_ids_path):
                self.image_patient_ids = np.load(image_patient_ids_path, allow_pickle=True)
                print(f"  Loaded image patient_ids: {len(self.image_patient_ids)}")

        # Load lab time series
        self.lab_df = None
        if self.cfg.USE_LABS and lab_timeseries_path and os.path.exists(lab_timeseries_path):
            print(f"  Loading lab time series from {lab_timeseries_path}")
            self.lab_df = pd.read_csv(lab_timeseries_path)
            print(f"  Lab records: {len(self.lab_df)}")

        self._process_clinical_features()
        self._save_raw_followup()
        self._apply_time_cutoff()
        self._filter_samples()
        self._create_binary_labels()
        self._process_images()
        self._process_lab_data()
        self._finalize()

        print(f"  Final dataset size: {len(self)}")

    def _process_clinical_features(self):
        """
        Process clinical features with ONE-HOT drug encoding
        
        Output shape: [N, 7] = [age_scaled, gender, drug_0, drug_1, drug_2, drug_3, drug_4]
        """
        pid_col = self.cfg.PATIENT_ID_COL
        self.patient_ids = self.static_df_raw[pid_col].astype(str).values
        required_cols = ['age_years', 'gender_binary', 'drug_set']
        missing_cols = [c for c in required_cols if c not in self.static_df_raw.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
        df_features = self.static_df_raw[required_cols].copy()
    
        # Encode drug_set with LabelEncoder
        if self.mode == "train":
            self.label_encoder = LabelEncoder()
            drug_encoded = self.label_encoder.fit_transform(df_features['drug_set'].astype(str))
            print(f"  Treatment classes: {list(self.label_encoder.classes_)}")
        else:
            if self.label_encoder is None:
                raise ValueError("Label encoder not provided for validation/test set")
            
            # Handle unseen drug categories gracefully
            drug_values = df_features['drug_set'].astype(str).values
            known_classes = set(self.label_encoder.classes_)
            drug_encoded = np.zeros(len(drug_values), dtype=np.int64)
            unseen_count = 0
            
            for i, drug in enumerate(drug_values):
                if drug in known_classes:
                    drug_encoded[i] = self.label_encoder.transform([drug])[0]
                else:
                    drug_encoded[i] = 0
                    unseen_count += 1
            
            if unseen_count > 0:
                print(f"  [WARN] {unseen_count} samples with unseen drug categories mapped to class 0")
        
        n_drug_classes = len(self.label_encoder.classes_)
        print(f"  Number of drug classes: {n_drug_classes}")
        
        # ONE-HOT ENCODING for drug
        N = len(df_features)
        drug_onehot = np.zeros((N, n_drug_classes), dtype=np.float32)
        for i, drug_idx in enumerate(drug_encoded):
            drug_onehot[i, drug_idx] = 1.0
        
        print(f"  Drug one-hot shape: {drug_onehot.shape}")
        
        if n_drug_classes != self.cfg.NUM_DRUG_CLASSES:
            print(f"  [WARN] Drug classes ({n_drug_classes}) != config ({self.cfg.NUM_DRUG_CLASSES})")
        
        self.drug_indices = drug_encoded.astype(np.int64)
        
        # Process age and gender
        static_arr = df_features[['age_years', 'gender_binary']].values.astype(np.float32)
        static_arr = np.nan_to_num(static_arr, nan=0.0, posinf=0.0, neginf=0.0)

        age = static_arr[:, 0].reshape(-1, 1)
        gender = static_arr[:, 1].reshape(-1, 1)
        
        if self.mode == "train":
            if self.cfg.ROBUST_SCALER:
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            age_scaled = self.scaler.fit_transform(age)
        else:
            if self.scaler is not None:
                age_scaled = self.scaler.transform(age)
            else:
                age_scaled = age
        
        # Concatenate: [age_scaled, gender, drug_onehot]
        self.static_features = np.concatenate(
            [age_scaled, gender, drug_onehot], 
            axis=1
        ).astype(np.float32)
        
        self.gender_raw = gender.ravel().astype(int)
        self.age_raw = df_features['age_years'].values
        
        print(f"  Clinical features shape: {self.static_features.shape}")
        print(f"    - age_scaled: 1 dim")
        print(f"    - gender: 1 dim")
        print(f"    - drug_onehot: {n_drug_classes} dims")
        print(f"  Gender distribution: {np.bincount(self.gender_raw)}")
        print(f"  Age range: [{self.age_raw.min():.1f}, {self.age_raw.max():.1f}]")
        print(f"  Drug distribution: {np.bincount(self.drug_indices)}")

    def _save_raw_followup(self):
        """Save raw follow-up AND raw status before any truncation for evaluation"""
        os_days_col = self.cfg.OS_DAYS_COL
        os_status_col = self.cfg.OS_STATUS_COL
        
        self.os_days_raw = self.clinical_df[os_days_col].apply(_safe_float).values.copy()
        self.os_status_raw = self.clinical_df[os_status_col].apply(_safe_int).values.copy()
        
        print(f"  Saved raw follow-up and status (before admin censoring)")

    def _apply_time_cutoff(self):
        """
        Apply time-based constraints for model training.
        
        Two separate time constraints:
        1. INPUT: t_cut = OBS_WINDOW - BUFFER for feature filtering (lab data)
        2. OUTPUT: admin_censor for survival outcome truncation
        
        NOTE: This does NOT implement strict landmark analysis.
        """
        os_days_col = self.cfg.OS_DAYS_COL
        os_status_col = self.cfg.OS_STATUS_COL
        
        os_days_orig = self.clinical_df[os_days_col].apply(_safe_float).values
        os_status_orig = self.clinical_df[os_status_col].apply(_safe_int).values
        
        obs_win = self.cfg.OBS_WINDOW_DAYS
        buffer = self.cfg.BUFFER_DAYS
        admin_censor = self.cfg.ADMIN_CENSOR_DAYS
        
        # t_cut: INPUT feature cutoff (lab data up to this point)
        self.t_cut = np.full(len(os_days_orig), obs_win - buffer)
        
        # OUTPUT censoring: cap survival time at admin_censor
        self.os_days = np.minimum(os_days_orig, admin_censor).astype(np.float32)
        self.os_status = os_status_orig.copy()
        
        # Events beyond admin_censor become censored
        beyond_admin = os_days_orig > admin_censor
        self.os_status[beyond_admin] = 0
        
        n_censored_by_admin = beyond_admin.sum()
        n_events_preserved = (self.os_status == 1).sum()
        n_total = len(self.os_days)
        
        print(f"  Time constraints applied:")
        print(f"    - Input cutoff (t_cut): {obs_win - buffer} days")
        print(f"    - Output censoring (admin): {admin_censor} days")
        print(f"    - Events preserved: {n_events_preserved}/{n_total}")
        print(f"    - Samples admin-censored: {n_censored_by_admin}")

    def _filter_samples(self):
        """Filter out short censored follow-ups"""
        min_followup = self.cfg.MIN_CENSORED_FOLLOWUP_DAYS
        
        keep = (self.os_status == 1) | (self.os_days >= min_followup)
        
        self._filter_keep_mask = keep
        
        if not keep.all():
            n_remove = (~keep).sum()
            print(f"  Removing {n_remove} samples with short censored follow-up")
            
            self.patient_ids = self.patient_ids[keep]
            self.os_days = self.os_days[keep]
            self.os_status = self.os_status[keep]
            self.os_days_raw = self.os_days_raw[keep]
            self.os_status_raw = self.os_status_raw[keep]
            self.t_cut = self.t_cut[keep]
            self.static_features = self.static_features[keep]
            self.drug_indices = self.drug_indices[keep]

    def _create_binary_labels(self):
        """
        Create binary labels using RAW follow-up and RAW status
        
        Label definitions:
        - Label=1: Event occurred before t_star (definite positive)
        - Label=0: Survived past t_star (definite negative)
        - Mask=0: Censored before t_star (uncertain, exclude from binary loss)
        """
        N = len(self.patient_ids)
        t_star = self.cfg.BINARY_TIME_HORIZON
        
        self.binary_label = np.zeros(N, dtype=np.int64)
        self.binary_mask = np.zeros(N, dtype=np.int64)
        
        n_positive = 0
        n_negative = 0
        n_uncertain = 0
        
        for i in range(N):
            raw_time = self.os_days_raw[i]
            raw_status = self.os_status_raw[i]
            
            if raw_status == 1 and raw_time < t_star:
                # Event occurred before t_star -> definite positive
                self.binary_label[i] = 1
                self.binary_mask[i] = 1
                n_positive += 1
            elif raw_time >= t_star:
                # Survived past t_star (regardless of eventual status) -> definite negative
                self.binary_label[i] = 0
                self.binary_mask[i] = 1
                n_negative += 1
            else:
                # Censored before t_star -> uncertain outcome, exclude from binary loss
                # NOTE: We set label=0 but mask=0 so it won't contribute to loss
                self.binary_label[i] = 0
                self.binary_mask[i] = 0
                n_uncertain += 1
        
        print(f"  Binary labels (t_star={t_star} days):")
        print(f"    - Positive (event < t_star): {n_positive}")
        print(f"    - Negative (survived >= t_star): {n_negative}")
        print(f"    - Uncertain (censored < t_star, excluded): {n_uncertain}")
        print(f"    - Valid for binary loss: {n_positive + n_negative}/{N}")

    def _process_images(self):
        """
        Process images with MANDATORY patient_id alignment.
        
        If USE_IMAGE=True, we REQUIRE explicit patient_id mapping.
        """
        N = len(self.patient_ids)
        
        if self.cfg.USE_IMAGE and self.images_raw is not None:
            if self.image_patient_ids is None:
                raise ValueError(
                    "USE_IMAGE=True but no image_patient_ids_path provided!\n"
                    "Image-patient alignment without explicit mapping is FORBIDDEN.\n"
                    "Either:\n"
                    "  1. Provide image_patient_ids_path in config, OR\n"
                    "  2. Set USE_IMAGE=False if images are not available"
                )
            
            print(f"  Aligning images by patient_id (MANDATORY)...")
            
            img_pid_to_idx = {str(pid): idx for idx, pid in enumerate(self.image_patient_ids)}
            
            aligned_indices = []
            missing_patients = []
            
            for pid in self.patient_ids:
                pid_str = str(pid)
                if pid_str in img_pid_to_idx:
                    aligned_indices.append(img_pid_to_idx[pid_str])
                else:
                    missing_patients.append(pid_str)
                    aligned_indices.append(-1)
            
            if missing_patients:
                missing_ratio = len(missing_patients) / N
                print(f"  [WARN] {len(missing_patients)}/{N} ({missing_ratio:.1%}) patients missing images")
                if missing_ratio > 0.1:
                    print(f"  [WARN] High missing rate - consider checking data alignment")
            
            C = self.images_raw.shape[-1] if self.images_raw.ndim == 4 else 1
            H, W = self.images_raw.shape[1], self.images_raw.shape[2]
            
            aligned_images = np.zeros((N, H, W, C), dtype=np.float32)
            for new_idx, old_idx in enumerate(aligned_indices):
                if old_idx >= 0 and old_idx < len(self.images_raw):
                    if self.images_raw.ndim == 4:
                        aligned_images[new_idx] = self.images_raw[old_idx]
                    else:
                        aligned_images[new_idx, :, :, 0] = self.images_raw[old_idx]
            
            self.images_raw = aligned_images
            print(f"  Images aligned: {N} patients, {N - len(missing_patients)} with valid images")
            
            # Normalize images
            imgs = self.images_raw.astype(np.float32)
            for i in range(len(imgs)):
                img = imgs[i]
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    imgs[i] = (img - img_min) / (img_max - img_min)
            
            self.images = imgs
        else:
            C, H, W = self.cfg.IMAGE_CHANNELS, self.cfg.IMAGE_HEIGHT, self.cfg.IMAGE_WIDTH
            self.images = np.zeros((N, H, W, C), dtype=np.float32)
            if self.cfg.USE_IMAGE:
                print(f"  [warn] Using placeholder images")

    def _process_lab_data(self):
        """Process lab time series with consistent normalization"""
        N = len(self.patient_ids)
        T = self.cfg.MAX_LAB_TIMEPOINTS
        L = self.cfg.NUM_LAB_TYPES
        
        if self.cfg.USE_LABS and self.lab_df is not None:
            self.lab_values = np.zeros((N, T, L), dtype=np.float32)
            self.lab_mask = np.zeros((N, T, L), dtype=np.int64)
            
            pid_col = 'patient_id'
            lab_name_to_idx = {name: idx for idx, name in enumerate(self.cfg.LAB_NAMES)}
            
            if self.mode == "train":
                unique_labs = self.lab_df['lab_name'].unique()
                print(f"  Unique lab names in data: {len(unique_labs)}")
                matched = [lab for lab in unique_labs if lab in lab_name_to_idx]
                print(f"  Matched with config: {len(matched)}/{len(self.cfg.LAB_NAMES)}")
            
            patient_records_found = 0
            total_lab_entries = 0
            labs_filtered_by_tcut = 0
            
            for i, pid in enumerate(self.patient_ids):
                patient_t_cut = self.t_cut[i]
                
                patient_labs = self.lab_df[self.lab_df[pid_col].astype(str) == str(pid)]
                
                if len(patient_labs) > 0:
                    patient_records_found += 1
                    
                    bin_width = max(patient_t_cut / T, 1.0)
                    
                    for _, row in patient_labs.iterrows():
                        lab_name = row['lab_name']
                        day = row['days']
                        value = row['lab_value_transformed']
                        
                        if lab_name not in lab_name_to_idx:
                            continue
                        
                        total_lab_entries += 1
                        
                        if day > patient_t_cut:
                            labs_filtered_by_tcut += 1
                            continue
                        
                        if day < 0:
                            continue
                        
                        lab_idx = lab_name_to_idx[lab_name]
                        
                        time_bin = int(day // bin_width)
                        time_bin = min(max(time_bin, 0), T - 1)
                        
                        self.lab_values[i, time_bin, lab_idx] = value
                        self.lab_mask[i, time_bin, lab_idx] = 1
            
            self.lab_seq_mask = (self.lab_mask.sum(axis=-1) > 0).astype(np.int64)
            
            # Normalization
            if self.mode == "train":
                self.lab_norm_params = {
                    'mean': np.zeros(L, dtype=np.float32),
                    'std': np.zeros(L, dtype=np.float32)
                }
                
                for lab_idx in range(L):
                    all_vals = self.lab_values[:, :, lab_idx]
                    mask_vals = self.lab_mask[:, :, lab_idx]
                    valid_vals = all_vals[mask_vals == 1]
                    
                    if len(valid_vals) > 0:
                        self.lab_norm_params['mean'][lab_idx] = valid_vals.mean()
                        self.lab_norm_params['std'][lab_idx] = max(valid_vals.std(), 1e-6)
                    else:
                        self.lab_norm_params['mean'][lab_idx] = 0.0
                        self.lab_norm_params['std'][lab_idx] = 1.0
                
                print(f"  [TRAIN] Computed lab normalization params for {L} lab types")
            else:
                if self.lab_norm_params is None:
                    print(f"  [WARNING] No lab_norm_params provided for {self.mode} set!")
                    print(f"  [WARNING] Computing local stats (may cause distribution drift)")
                    self.lab_norm_params = {
                        'mean': np.zeros(L, dtype=np.float32),
                        'std': np.zeros(L, dtype=np.float32)
                    }
                    for lab_idx in range(L):
                        all_vals = self.lab_values[:, :, lab_idx]
                        mask_vals = self.lab_mask[:, :, lab_idx]
                        valid_vals = all_vals[mask_vals == 1]
                        if len(valid_vals) > 0:
                            self.lab_norm_params['mean'][lab_idx] = valid_vals.mean()
                            self.lab_norm_params['std'][lab_idx] = max(valid_vals.std(), 1e-6)
                        else:
                            self.lab_norm_params['mean'][lab_idx] = 0.0
                            self.lab_norm_params['std'][lab_idx] = 1.0
                else:
                    print(f"  [{self.mode.upper()}] Using train's lab normalization params")
            
            # Apply normalization
            for lab_idx in range(L):
                all_vals = self.lab_values[:, :, lab_idx]
                mask_vals = self.lab_mask[:, :, lab_idx]
                mean_val = self.lab_norm_params['mean'][lab_idx]
                std_val = self.lab_norm_params['std'][lab_idx]
                
                self.lab_values[:, :, lab_idx] = np.where(
                    mask_vals == 1,
                    (all_vals - mean_val) / std_val,
                    0.0
                )
            
            lab_coverage = self.lab_mask.sum() / self.lab_mask.size * 100
            
            print(f"  Processed lab data shape: values={self.lab_values.shape}, mask={self.lab_mask.shape}")
            print(f"  Patients with lab data: {patient_records_found}/{N}")
            print(f"  Total lab entries: {total_lab_entries}")
            print(f"  Labs filtered by t_cut: {labs_filtered_by_tcut}")
            print(f"  Lab coverage: {lab_coverage:.2f}% non-zero")
            
            if lab_coverage < 0.01:
                print(f"  [WARNING] Lab coverage is nearly zero!")
        else:
            self.lab_values = np.zeros((N, T, L), dtype=np.float32)
            self.lab_mask = np.zeros((N, T, L), dtype=np.int64)
            self.lab_seq_mask = np.zeros((N, T), dtype=np.int64)
            if self.mode == "train":
                self.lab_norm_params = {
                    'mean': np.zeros(L, dtype=np.float32),
                    'std': np.ones(L, dtype=np.float32)
                }
            if self.cfg.USE_LABS:
                print(f"  [warn] Using placeholder lab data")

    def _finalize(self):
        """Validate all arrays have consistent length"""
        N = len(self.patient_ids)
        assert len(self.os_days) == N, f"os_days mismatch: {len(self.os_days)} vs {N}"
        assert len(self.os_status) == N, f"os_status mismatch: {len(self.os_status)} vs {N}"
        assert len(self.os_days_raw) == N, f"os_days_raw mismatch: {len(self.os_days_raw)} vs {N}"
        assert len(self.os_status_raw) == N, f"os_status_raw mismatch: {len(self.os_status_raw)} vs {N}"
        assert len(self.static_features) == N, f"static_features mismatch: {len(self.static_features)} vs {N}"
        assert len(self.images) == N, f"images mismatch: {len(self.images)} vs {N}"
        assert len(self.lab_values) == N, f"lab_values mismatch: {len(self.lab_values)} vs {N}"
        assert len(self.lab_mask) == N, f"lab_mask mismatch: {len(self.lab_mask)} vs {N}"
        assert len(self.lab_seq_mask) == N, f"lab_seq_mask mismatch: {len(self.lab_seq_mask)} vs {N}"
        assert len(self.binary_label) == N, f"binary_label mismatch: {len(self.binary_label)} vs {N}"
        assert len(self.binary_mask) == N, f"binary_mask mismatch: {len(self.binary_mask)} vs {N}"
        assert len(self.drug_indices) == N, f"drug_indices mismatch: {len(self.drug_indices)} vs {N}"

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        """Return all batch keys"""
        # [H, W, C] -> [C, H, W]
        image = self.images[idx]
        image = np.transpose(image, (2, 0, 1))
        
        # Get lab data
        lab_values = self.lab_values[idx].copy()
        lab_mask = self.lab_mask[idx].copy()
        lab_seq_mask = self.lab_seq_mask[idx].copy()
        
        return {
            'image': torch.from_numpy(image).float(),
            'clinical_features': torch.from_numpy(self.static_features[idx]).float(),
            'lab_values': torch.from_numpy(lab_values).float(),
            'lab_mask': torch.from_numpy(lab_mask).long(),
            'lab_seq_mask': torch.from_numpy(lab_seq_mask).long(),
            'os_days': torch.tensor(self.os_days[idx], dtype=torch.float32),
            'os_status': torch.tensor(self.os_status[idx], dtype=torch.long),
            'binary_label': torch.tensor(self.binary_label[idx], dtype=torch.long),
            'binary_mask': torch.tensor(self.binary_mask[idx], dtype=torch.long),
            # RAW values for evaluation - MUST be consistent pair
            'os_days_raw': torch.tensor(self.os_days_raw[idx], dtype=torch.float32),
            'os_status_raw': torch.tensor(self.os_status_raw[idx], dtype=torch.long),
            'drug_index': torch.tensor(self.drug_indices[idx], dtype=torch.long),
            'patient_id': str(self.patient_ids[idx]),
        }
    
    def get_lab_norm_params(self) -> Dict[str, np.ndarray]:
        """Return lab normalization parameters for reuse in val/test"""
        return self.lab_norm_params


def create_dataloaders(cfg: Config):
    """Create train and validation dataloaders"""
    train_img_pids = getattr(cfg, 'TRAIN_IMAGE_PATIENT_IDS', None)
    val_img_pids = getattr(cfg, 'VAL_IMAGE_PATIENT_IDS', None)
    
    train_dataset = MMRFMultiModalDataset(
        clinical_path=cfg.TRAIN_CLINICAL,
        images_path=cfg.TRAIN_IMAGES,
        static_path=cfg.TRAIN_STATIC,
        lab_timeseries_path=cfg.TRAIN_LAB_TIMESERIES,
        image_patient_ids_path=train_img_pids,
        mode="train",
        cfg=cfg
    )
    
    lab_norm_params = train_dataset.get_lab_norm_params()
    
    val_dataset = MMRFMultiModalDataset(
        clinical_path=cfg.VAL_CLINICAL,
        images_path=cfg.VAL_IMAGES,
        static_path=cfg.VAL_STATIC,
        lab_timeseries_path=cfg.VAL_LAB_TIMESERIES,
        image_patient_ids_path=val_img_pids,
        mode="val",
        scaler=train_dataset.scaler,
        label_encoder=getattr(train_dataset, 'label_encoder', None),
        lab_norm_params=lab_norm_params,
        cfg=cfg
    )
    
    if cfg.EVENT_AWARE_SAMPLING:
        weights = np.ones(len(train_dataset))
        weights[train_dataset.os_status == 1] = cfg.EVENT_POS_WEIGHT
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.BATCH_SIZE,
            sampler=sampler,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY
    )
    
    return train_loader, val_loader, train_dataset, val_dataset


def create_eval_loader(dataset: MMRFMultiModalDataset, cfg: Config) -> DataLoader:
    """Create an evaluation-safe loader without WeightedRandomSampler"""
    return DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY
    )
