# -*- coding: utf-8 -*-
"""
Preprocessing Module

Data preprocessing and feature engineering for survival analysis.
"""


import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict

from .config import Config


def load_original_data(cfg: Config, split: str = 'train') -> Dict:
    """
 Load original data files.
 
 Args:
 cfg: Config object
 split: 'train' or 'val'
 
 Returns:
 Dictionary with all data components
 """
    if split == 'train':
        base_path = cfg.ORIGINAL_TRAIN_PATH
        clinical_path = os.path.join(base_path, "patient_train_clinical.csv")
        static_path = os.path.join(base_path, "static_train.csv")
        lab_path = os.path.join(base_path, "transformer_input_lab_final_train.csv")
        treatment_path = os.path.join(base_path, "treatment_sequence_train.json")
        image_path = cfg.ORIGINAL_TRAIN_IMAGES
        image_ids_path = cfg.ORIGINAL_TRAIN_IMAGE_IDS
    else:
        base_path = cfg.ORIGINAL_VAL_PATH
        clinical_path = os.path.join(base_path, "patient_val_clinical.csv")
        static_path = os.path.join(base_path, "static_val.csv")
        lab_path = os.path.join(base_path, "transformer_input_lab_final_val.csv")
        treatment_path = os.path.join(base_path, "treatment_sequence_val.json")
        image_path = cfg.ORIGINAL_VAL_IMAGES
        image_ids_path = cfg.ORIGINAL_VAL_IMAGE_IDS
    
    data = {}
    
    # Load clinical data
    if os.path.exists(clinical_path):
        data['clinical'] = pd.read_csv(clinical_path)
        print(f"  Loaded clinical: {len(data['clinical'])} patients")
    
    # Load static data (age, gender, drug)
    if os.path.exists(static_path):
        data['static'] = pd.read_csv(static_path)
        print(f"  Loaded static: {len(data['static'])} patients")
    
    # Load lab time series
    if os.path.exists(lab_path):
        data['labs'] = pd.read_csv(lab_path)
        print(f"  Loaded labs: {len(data['labs'])} records")
    
    # Load treatment sequences
    if os.path.exists(treatment_path):
        with open(treatment_path, 'r') as f:
            data['treatments'] = json.load(f)
        print(f"  Loaded treatments: {len(data['treatments'])} patients")
    else:
        data['treatments'] = {}
        print(f"  No treatment file found at {treatment_path}")
    
    # Load images
    if os.path.exists(image_path) and os.path.exists(image_ids_path):
        data['images'] = np.load(image_path)
        data['image_ids'] = np.load(image_ids_path, allow_pickle=True)
        print(f"  Loaded images: {data['images'].shape}")
    
    return data


def filter_patients_min_followup(
    clinical_df: pd.DataFrame,
    min_days: int = 30,
    os_days_col: str = 'os_days',
    patient_id_col: str = 'patient_id'
) -> pd.DataFrame:
    """
 Filter patients with minimal follow-up time (for dynamic-t mode).
 
 Only requires OS >= min_days (typically 30 days = 1 month).
 Does NOT filter by landmark.
 
 Args:
 clinical_df: Clinical data
 min_days: Minimum follow-up in days
 os_days_col: Column for OS
 patient_id_col: Column for patient ID
 
 Returns:
 Filtered DataFrame
 """
    df = clinical_df.copy()
    
    # Remove missing OS
    df = df[df[os_days_col].notna()].copy()
    
    # Filter by minimal follow-up
    df = df[df[os_days_col] >= min_days].copy()
    
    # Ensure patient_id is string
    df[patient_id_col] = df[patient_id_col].astype(str)
    
    n_original = len(clinical_df)
    n_filtered = len(df)
    n_events = int(df['os_status'].sum()) if 'os_status' in df.columns else 0
    
    print(f"  Minimal follow-up filtering (>= {min_days} days):")
    print(f"    Original: {n_original}")
    print(f"    Eligible: {n_filtered}")
    print(f"    Events: {n_events}")
    
    return df


def filter_patients_by_landmark(
    clinical_df: pd.DataFrame,
    landmark_days: int,
    min_post_landmark_days: int = 0,
    os_days_col: str = 'os_days',
    os_status_col: str = 'os_status',
    patient_id_col: str = 'patient_id'
) -> pd.DataFrame:
    """
 Filter patients who survived at least until the landmark time (legacy mode).
 """
    min_required = int(landmark_days) + int(min_post_landmark_days)
    eligible = clinical_df[os_days_col] >= min_required
    filtered_df = clinical_df[eligible].copy()
    
    n_original = len(clinical_df)
    n_filtered = len(filtered_df)
    n_events = (filtered_df[os_status_col] == 1).sum()
    
    print(f"  Landmark filtering ({landmark_days} days):")
    print(f"    Original: {n_original}")
    print(f"    Eligible: {n_filtered}")
    print(f"    Events: {n_events}")
    
    return filtered_df


def adjust_survival_times(
    clinical_df: pd.DataFrame,
    landmark_days: int,
    os_days_col: str = 'os_days'
) -> pd.DataFrame:
    """
 Adjust survival times relative to landmark (legacy mode).
 """
    df = clinical_df.copy()
    df['os_days_original'] = df[os_days_col]
    df[os_days_col] = df[os_days_col] - landmark_days
    
    print(f"  Adjusted survival times (subtracted {landmark_days} days):")
    print(f"    New range: [{df[os_days_col].min():.0f}, {df[os_days_col].max():.0f}]")
    
    return df


def process_lab_data_to_bins(
    lab_df: pd.DataFrame,
    eligible_patients: List[str],
    time_bins: List[Tuple[int, int]],
    patient_id_col: str = 'patient_id',
    days_col: str = 'days',
    lab_name_col: str = 'lab_name',
    value_col: str = 'lab_value_transformed'
) -> pd.DataFrame:
    """
 Process lab data into time bins.
 """
    # Detect the actual column names
    if patient_id_col not in lab_df.columns:
        if 'submitter_id' in lab_df.columns:
            patient_id_col = 'submitter_id'
        else:
            raise ValueError(f"Patient ID column not found. Available: {lab_df.columns.tolist()}")
    
    # Filter to eligible patients
    eligible_set = set(str(p) for p in eligible_patients)
    lab_df = lab_df[lab_df[patient_id_col].astype(str).isin(eligible_set)].copy()
    
    results = []
    
    for patient_id in eligible_patients:
        patient_id_str = str(patient_id)
        patient_labs = lab_df[lab_df[patient_id_col].astype(str) == patient_id_str]
        
        for bin_idx, (bin_start, bin_end) in enumerate(time_bins):
            bin_labs = patient_labs[
                (patient_labs[days_col] >= bin_start) & 
                (patient_labs[days_col] < bin_end)
            ]
            
            if len(bin_labs) == 0:
                continue
            
            for lab_name in bin_labs[lab_name_col].unique():
                lab_type_records = bin_labs[bin_labs[lab_name_col] == lab_name]
                latest_idx = lab_type_records[days_col].idxmax()
                latest_record = lab_type_records.loc[latest_idx]
                
                results.append({
                    'patient_id': patient_id_str,
                    'bin_idx': bin_idx,
                    'lab_name': lab_name,
                    'lab_value': latest_record[value_col],
                    'days': latest_record[days_col]
                })
    
    result_df = pd.DataFrame(results)
    
    if len(result_df) > 0:
        print(f"  Processed lab data into {len(time_bins)} bins:")
        print(f"    Total records: {len(result_df)}")
        print(f"    Patients with data: {result_df['patient_id'].nunique()}")
    else:
        print(" Warning: No lab records processed!")
    
    return result_df


def process_drug_usage_to_bins(
    treatment_dict: Dict,
    eligible_patients: List[str],
    time_bins: List[Tuple[int, int]],
    drug_types: List[str] = ['Bortezomib', 'Carfilzomib', 'IMiDs'],
    use_exposure_fraction: bool = True
) -> pd.DataFrame:
    """
 Process drug usage into time bins.
 
 Args:
 treatment_dict: Dictionary mapping patient_id to treatments
 eligible_patients: List of eligible patient IDs
 time_bins: List of (start_day, end_day) tuples
 drug_types: List of drug type names
 use_exposure_fraction: If True, store fraction of bin exposed (0-1).
 If False, store binary (0 or 1).
 
 Returns:
 DataFrame with drug usage per bin
 """
    drug_id_mapping = {
        1: ['Bortezomib'],
        2: ['Carfilzomib'],
        3: ['IMiDs'],
        4: ['Carfilzomib', 'IMiDs'],
        5: ['Bortezomib', 'IMiDs']
    }
    
    results = []
    
    for patient_id in eligible_patients:
        patient_id_str = str(patient_id)
        treatments = treatment_dict.get(patient_id_str, [])
        
        # Also try without str conversion for dict keys
        if not treatments:
            treatments = treatment_dict.get(patient_id, [])
        
        # Calculate treatment time ranges
        treatment_ranges = []
        current_day = 0
        
        for treatment in treatments:
            drug_id = treatment.get('drug_id', 0)
            duration = treatment.get('duration', 0)
            
            if drug_id > 0 and duration > 0:
                treatment_ranges.append({
                    'start': current_day,
                    'end': current_day + duration,
                    'drug_id': drug_id
                })
            
            current_day += duration
        
        # Check overlap with each time bin
        for bin_idx, (bin_start, bin_end) in enumerate(time_bins):
            bin_len = bin_end - bin_start
            
            # Track exposure days per drug type
            exposure_days = {drug: 0.0 for drug in drug_types}
            
            for tr in treatment_ranges:
                # Calculate overlap
                overlap_start = max(tr['start'], bin_start)
                overlap_end = min(tr['end'], bin_end)
                
                if overlap_start < overlap_end:
                    overlap_days = overlap_end - overlap_start
                    drug_id = tr['drug_id']
                    
                    if drug_id in drug_id_mapping:
                        for drug in drug_id_mapping[drug_id]:
                            if drug in exposure_days:
                                exposure_days[drug] += overlap_days
            
            # Convert to fraction or binary
            result = {'patient_id': patient_id_str, 'bin_idx': bin_idx}
            
            for drug in drug_types:
                if use_exposure_fraction:
                    # Fraction of bin exposed (0 to 1)
                    result[drug] = min(exposure_days[drug] / bin_len, 1.0)
                else:
                    # Binary: 1 if any exposure
                    result[drug] = 1.0 if exposure_days[drug] > 0 else 0.0
            
            results.append(result)
    
    result_df = pd.DataFrame(results)
    
    if len(result_df) > 0:
        print(f"  Processed drug usage into {len(time_bins)} bins:")
        for drug in drug_types:
            if use_exposure_fraction:
                mean_exp = result_df[drug].mean() * 100
                print(f"    {drug}: mean exposure = {mean_exp:.1f}%")
            else:
                usage_rate = result_df[drug].mean() * 100
                print(f"    {drug}: {usage_rate:.1f}% bins with usage")
    
    return result_df


def remap_images(
    original_images: np.ndarray,
    original_ids: np.ndarray,
    eligible_patients: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """
 Remap images to only include eligible patients.
 """
    original_ids_str = [str(pid) for pid in original_ids]
    eligible_set = set(str(p) for p in eligible_patients)
    
    eligible_indices = []
    eligible_ids_ordered = []
    
    for patient_id in eligible_patients:
        patient_id_str = str(patient_id)
        if patient_id_str in original_ids_str:
            idx = original_ids_str.index(patient_id_str)
            eligible_indices.append(idx)
            eligible_ids_ordered.append(patient_id_str)
    
    if len(eligible_indices) == 0:
        print(" Warning: No images found for eligible patients!")
        return np.array([]), np.array([])
    
    filtered_images = original_images[eligible_indices]
    filtered_ids = np.array(eligible_ids_ordered)
    
    print(f"  Remapped images:")
    print(f"    Original: {len(original_ids)} images")
    print(f"    Filtered: {len(filtered_ids)} images")
    print(f"    Coverage: {len(filtered_ids)/len(eligible_patients)*100:.1f}%")
    
    return filtered_images, filtered_ids


def prepare_patient_info_dynamic(
    clinical_df: pd.DataFrame,
    static_df: pd.DataFrame,
    patient_id_col: str = 'patient_id'
) -> pd.DataFrame:
    """
 Prepare patient info for dynamic-t mode.
 
 Does NOT subtract landmark from os_days.
 Stores original os_days.
 """
    # Merge clinical and static
    df = clinical_df.merge(
        static_df[[patient_id_col, 'age_years', 'gender_binary']],
        on=patient_id_col,
        how='left'
    )
    
    # Keep original os_days (no subtraction)
    result = df[[
        patient_id_col, 'os_days', 'os_status',
        'age_years', 'gender_binary'
    ]].copy()
    
    # Store original for reference
    result['os_days_original'] = result['os_days']
    
    # Fill missing demographics
    result['age_years'] = result['age_years'].fillna(result['age_years'].median())
    result['gender_binary'] = result['gender_binary'].fillna(0)
    
    # Ensure patient_id is string
    result[patient_id_col] = result[patient_id_col].astype(str)
    
    print(f"  Patient info prepared (dynamic mode):")
    print(f"    Patients: {len(result)}")
    print(f"    OS range: [{result['os_days'].min():.0f}, {result['os_days'].max():.0f}] days")
    print(f"    Events: {int(result['os_status'].sum())}")
    
    return result


def prepare_patient_info_landmark(
    clinical_df: pd.DataFrame,
    static_df: pd.DataFrame,
    landmark_days: int,
    patient_id_col: str = 'patient_id'
) -> pd.DataFrame:
    """
 Prepare patient info for landmark mode (legacy).
 """
    df = clinical_df.merge(
        static_df[[patient_id_col, 'age_years', 'gender_binary']],
        on=patient_id_col,
        how='left'
    )
    
    result = df[[
        patient_id_col, 'os_days', 'os_status', 'os_days_original',
        'age_years', 'gender_binary'
    ]].copy()
    
    result['age_years'] = result['age_years'].fillna(result['age_years'].median())
    result['gender_binary'] = result['gender_binary'].fillna(0)
    
    print(f"  Patient info prepared (landmark mode):")
    print(f"    Patients: {len(result)}")
    print(f"    Adjusted OS range: [{result['os_days'].min():.0f}, {result['os_days'].max():.0f}]")
    
    return result


def preprocess_dynamic_data(max_months: int = 24, split: str = 'train',
                            cfg: 'Config' = None):
    """
    Preprocess data for dynamic-t mode.

    Key differences from landmark mode:
    - No landmark filtering (only minimal follow-up >= 30 days)
    - No os_days subtraction (keep original)
    - Labs/drugs use full 0..MAX_T bins

    Args:
        max_months: Maximum t in months (e.g., 18)
        split: 'train' or 'val'
        cfg: Optional Config object. If provided, paths are taken from cfg
             instead of constructing a default Config.
    """
    print("\n" + "=" * 80)
    print(f"PREPROCESSING (DYNAMIC): max_t={max_months}m, Split: {split.upper()}")
    print("=" * 80)

    if cfg is None:
        cfg = Config(landmark_months=max_months, dynamic_mode=True)
    cfg.create_dirs()
    
    # Load original data
    print("\n[1/7] Loading original data...")
    data = load_original_data(cfg, split)
    
    if 'clinical' not in data:
        print("ERROR: Clinical data not found!")
        return
    
    # Filter by minimal follow-up (NOT by landmark)
    print("\n[2/7] Filtering patients by minimal follow-up...")
    filtered_clinical = filter_patients_min_followup(
        data['clinical'],
        min_days=cfg.TIME_BIN_SIZE_DAYS,  # 30 days = 1 month
        os_days_col=cfg.OS_DAYS_COL,
        patient_id_col=cfg.PATIENT_ID_COL
    )
    
    if len(filtered_clinical) == 0:
        print("ERROR: No patients pass filter!")
        return
    
    eligible_patients = filtered_clinical[cfg.PATIENT_ID_COL].astype(str).tolist()
    
    # Prepare patient info (NO os_days subtraction)
    print("\n[3/7] Preparing patient info (no landmark subtraction)...")
    if 'static' in data:
        patient_info = prepare_patient_info_dynamic(
            filtered_clinical,
            data['static'],
            patient_id_col=cfg.PATIENT_ID_COL
        )
    else:
        patient_info = filtered_clinical[[
            cfg.PATIENT_ID_COL, 'os_days', 'os_status'
        ]].copy()
        patient_info['os_days_original'] = patient_info['os_days']
        patient_info['age_years'] = 60
        patient_info['gender_binary'] = 0
    
    # Process lab data (all bins 0..MAX_T)
    print("\n[4/7] Processing lab data into bins (0..{})...".format(max_months))
    if 'labs' in data:
        lab_data = process_lab_data_to_bins(
            data['labs'],
            eligible_patients,
            cfg.TIME_BINS,
            patient_id_col='patient_id',
            days_col='days',
            lab_name_col='lab_name',
            value_col='lab_value_transformed'
        )
    else:
        lab_data = pd.DataFrame()
        print(" Warning: No lab data available")
    
    # Process drug usage (with exposure fraction for better signal)
    print("\n[5/7] Processing drug usage into bins...")
    if 'treatments' in data:
        drug_data = process_drug_usage_to_bins(
            data['treatments'],
            eligible_patients,
            cfg.TIME_BINS,
            drug_types=cfg.DRUG_TYPES,
            use_exposure_fraction=True  # Use fraction instead of binary
        )
    else:
        drug_data = pd.DataFrame()
        print(" Warning: No treatment data available")
    
    # Remap images
    print("\n[6/7] Remapping images to eligible patients...")
    if 'images' in data and 'image_ids' in data:
        filtered_images, filtered_image_ids = remap_images(
            data['images'],
            data['image_ids'],
            eligible_patients
        )
    else:
        filtered_images = np.array([])
        filtered_image_ids = np.array([])
        print(" Warning: No image data available")
    
    # Save processed data
    output_path = cfg.TRAIN_DATA_PATH if split == 'train' else cfg.VAL_DATA_PATH
    os.makedirs(output_path, exist_ok=True)
    
    print("\n[7/7] Saving processed data...")
    
    patient_info_path = os.path.join(output_path, "patient_info.csv")
    patient_info.to_csv(patient_info_path, index=False)
    print(f"  Saved: {patient_info_path}")
    
    if len(lab_data) > 0:
        lab_path = os.path.join(output_path, "lab_timeseries.csv")
        lab_data.to_csv(lab_path, index=False)
        print(f"  Saved: {lab_path}")
    
    if len(drug_data) > 0:
        drug_path = os.path.join(output_path, "drug_usage.csv")
        drug_data.to_csv(drug_path, index=False)
        print(f"  Saved: {drug_path}")
    
    if len(filtered_images) > 0:
        image_path = os.path.join(output_path, "images.npy")
        image_ids_path = os.path.join(output_path, "image_patient_ids.npy")
        np.save(image_path, filtered_images)
        np.save(image_ids_path, filtered_image_ids)
        print(f"  Saved: {image_path}")
    
    print("\n" + "=" * 80)
    print(f"PREPROCESSING COMPLETE (DYNAMIC): max_t={max_months}m, {split}")
    print(f"Output: {output_path}")
    print("=" * 80 + "\n")


def preprocess_landmark_data(landmark_months: int, split: str = 'train',
                             cfg: 'Config' = None):
    """
    Preprocess data for landmark mode (legacy).

    Args:
        landmark_months: Landmark time in months.
        split: 'train' or 'val'.
        cfg: Optional Config object. If provided, paths are taken from cfg.
    """
    print("\n" + "=" * 80)
    print(f"PREPROCESSING (LANDMARK): {landmark_months}m, Split: {split.upper()}")
    print("=" * 80)

    if cfg is None:
        cfg = Config(landmark_months=landmark_months, dynamic_mode=False)
    cfg.create_dirs()
    
    # Load original data
    print("\n[1/7] Loading original data...")
    data = load_original_data(cfg, split)
    
    if 'clinical' not in data:
        print("ERROR: Clinical data not found!")
        return
    
    # Filter by landmark
    print("\n[2/7] Filtering patients by landmark eligibility...")
    filtered_clinical = filter_patients_by_landmark(
        data['clinical'],
        cfg.LANDMARK_DAYS,
        min_post_landmark_days=cfg.POST_LANDMARK_BUFFER_DAYS,
        os_days_col=cfg.OS_DAYS_COL,
        os_status_col=cfg.OS_STATUS_COL,
        patient_id_col=cfg.PATIENT_ID_COL
    )
    
    if len(filtered_clinical) == 0:
        print("ERROR: No patients pass landmark filter!")
        return
    
    # Adjust survival times
    print("\n[3/7] Adjusting survival times relative to landmark...")
    adjusted_clinical = adjust_survival_times(
        filtered_clinical,
        cfg.LANDMARK_DAYS,
        os_days_col=cfg.OS_DAYS_COL
    )
    
    # Drop non-positive residual times
    adjusted_clinical = adjusted_clinical[adjusted_clinical[cfg.OS_DAYS_COL] > 0].copy()
    
    if len(adjusted_clinical) == 0:
        print("ERROR: No patients remain!")
        return
    
    eligible_patients = adjusted_clinical[cfg.PATIENT_ID_COL].astype(str).tolist()
    
    # Prepare patient info
    print("\n[4/7] Preparing patient info...")
    if 'static' in data:
        patient_info = prepare_patient_info_landmark(
            adjusted_clinical,
            data['static'],
            cfg.LANDMARK_DAYS,
            patient_id_col=cfg.PATIENT_ID_COL
        )
    else:
        patient_info = adjusted_clinical[[
            cfg.PATIENT_ID_COL, 'os_days', 'os_status', 'os_days_original'
        ]].copy()
        patient_info['age_years'] = 60
        patient_info['gender_binary'] = 0
    
    # Process lab data
    print("\n[5/7] Processing lab data...")
    if 'labs' in data:
        lab_data = process_lab_data_to_bins(
            data['labs'],
            eligible_patients,
            cfg.TIME_BINS,
            patient_id_col='patient_id',
            days_col='days',
            lab_name_col='lab_name',
            value_col='lab_value_transformed'
        )
    else:
        lab_data = pd.DataFrame()
    
    # Process drug usage
    print("\n[6/7] Processing drug usage...")
    if 'treatments' in data:
        drug_data = process_drug_usage_to_bins(
            data['treatments'],
            eligible_patients,
            cfg.TIME_BINS,
            drug_types=cfg.DRUG_TYPES,
            use_exposure_fraction=False  # Binary for legacy mode
        )
    else:
        drug_data = pd.DataFrame()
    
    # Remap images
    print("\n[7/7] Remapping images...")
    if 'images' in data and 'image_ids' in data:
        filtered_images, filtered_image_ids = remap_images(
            data['images'],
            data['image_ids'],
            eligible_patients
        )
    else:
        filtered_images = np.array([])
        filtered_image_ids = np.array([])
    
    # Save
    output_path = cfg.TRAIN_DATA_PATH if split == 'train' else cfg.VAL_DATA_PATH
    os.makedirs(output_path, exist_ok=True)
    
    print("\nSaving...")
    
    patient_info.to_csv(os.path.join(output_path, "patient_info.csv"), index=False)
    
    if len(lab_data) > 0:
        lab_data.to_csv(os.path.join(output_path, "lab_timeseries.csv"), index=False)
    
    if len(drug_data) > 0:
        drug_data.to_csv(os.path.join(output_path, "drug_usage.csv"), index=False)
    
    if len(filtered_images) > 0:
        np.save(os.path.join(output_path, "images.npy"), filtered_images)
        np.save(os.path.join(output_path, "image_patient_ids.npy"), filtered_image_ids)
    
    print("\n" + "=" * 80)
    print(f"PREPROCESSING COMPLETE: Landmark {landmark_months}m, {split}")
    print(f"Output: {output_path}")
    print("=" * 80 + "\n")


def preprocess_all_dynamic(max_months: int = 24, cfg: 'Config' = None):
    """Preprocess both train and val for dynamic-t mode.

    Args:
        max_months: Maximum observation time in months.
        cfg: Optional Config object with user-specified paths.
    """
    print("\n" + "#" * 80)
    print(f"PREPROCESSING ALL (DYNAMIC): max_t={max_months}m")
    print("#" * 80)
    
    for split in ['train', 'val']:
        try:
            preprocess_dynamic_data(max_months, split, cfg=cfg)
        except Exception as e:
            print(f"ERROR processing {split}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "#" * 80)
    print("DYNAMIC PREPROCESSING COMPLETE")
    print("#" * 80)


def preprocess_all_landmarks():
    """Preprocess all landmarks (legacy mode)."""
    from .config import LANDMARK_MONTHS_LIST
    
    print("\n" + "#" * 80)
    print("PREPROCESSING ALL LANDMARK DATASETS")
    print("#" * 80)
    
    for landmark_months in LANDMARK_MONTHS_LIST:
        for split in ['train', 'val']:
            try:
                preprocess_landmark_data(landmark_months, split)
            except Exception as e:
                print(f"ERROR: {e}")
                import traceback
                traceback.print_exc()
    
    print("\n" + "#" * 80)
    print("ALL LANDMARK PREPROCESSING COMPLETE")
    print("#" * 80)


def run_preprocessing(max_months_or_cfg: Union[int, 'Config'] = 18, mode: str = 'dynamic', 
                      split: Optional[str] = None, landmark_months: Optional[int] = None):
    """
 Unified preprocessing entry point.
 
 Args:
 max_months_or_cfg: Either max t in months (int) or Config object
 mode: 'dynamic' or 'landmark' (ignored if Config passed)
 split: 'train', 'val', or None (both)
 landmark_months: Landmark time for legacy mode (ignored if Config passed)
 
 Examples:
 # With int (simple)
 run_preprocessing(max_months=18, mode='dynamic')
 
 # With Config object
 cfg = get_dynamic_config(18)
 run_preprocessing(cfg, split='train')
 """
    # Handle Config object input
    if hasattr(max_months_or_cfg, 'MAX_T_MONTHS'):
        cfg = max_months_or_cfg
        max_months = cfg.MAX_T_MONTHS
        mode = 'dynamic' if cfg.DYNAMIC_T_INPUT else 'landmark'
        if not cfg.DYNAMIC_T_INPUT:
            landmark_months = cfg.LANDMARK_MONTHS
    else:
        max_months = max_months_or_cfg
    
    if mode == 'dynamic':
        if split is None:
            preprocess_all_dynamic(max_months, cfg=cfg if hasattr(max_months_or_cfg, 'MAX_T_MONTHS') else None)
        else:
            preprocess_dynamic_data(max_months, split,
                                    cfg=cfg if hasattr(max_months_or_cfg, 'MAX_T_MONTHS') else None)
    elif mode == 'landmark':
        _lm_cfg = cfg if hasattr(max_months_or_cfg, 'MAX_T_MONTHS') else None
        if landmark_months is None:
            preprocess_all_landmarks()
        elif split is None:
            for s in ['train', 'val']:
                preprocess_landmark_data(landmark_months, s, cfg=_lm_cfg)
        else:
            preprocess_landmark_data(landmark_months, split, cfg=_lm_cfg)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'dynamic' or 'landmark'.")


def compute_split_statistics(cfg, split: str = 'val', landmarks: Optional[List[int]] = None) -> Dict:
    """P1: Compute per-t estimability statistics for a split.
    
    Reports n, events, censored, event_rate, cases/controls for AUC@1y/2y
    at each landmark t. Useful for diagnosing why late-t metrics are unstable.
    
    Returns dict with per-t statistics and saves to split_statistics.json.
    """
    import pandas as pd
    
    if landmarks is None:
        landmarks = list(getattr(cfg, 'PRIMARY_LANDMARKS', [6, 12, 18]))
    
    pred_path = cfg.get_predictions_path(split)
    if not os.path.exists(pred_path):
        print(f"  [WARN] Predictions not found for split={split}: {pred_path}")
        return {}
    
    df = pd.read_csv(pred_path)
    t_col = 't_month' if 't_month' in df.columns else 't'
    
    stats = {}
    all_t = sorted(df[t_col].unique()) if t_col in df.columns else landmarks
    
    print(f"\n  --- Split Statistics ({split}) ---")
    print(f"  {'t':>3} {'n':>5} {'events':>7} {'censor':>7} {'ER':>6} {'1y_case':>8} {'1y_ctrl':>8}")
    
    for t in all_t:
        sub = df[df[t_col] == t] if t_col in df.columns else df
        n = len(sub)
        events = int(sub['os_status'].sum()) if 'os_status' in sub.columns else 0
        censored = n - events
        er = events / max(n, 1)
        
        # Cases/controls for AUC@1y (event within 365 days from t)
        if 'os_days' in sub.columns:
            case_1y = int(((sub['os_status'] == 1) & (sub['os_days'] <= 365)).sum())
            ctrl_1y = int(((sub['os_status'] == 0) | (sub['os_days'] > 365)).sum())
        else:
            case_1y, ctrl_1y = 0, 0
        
        t_stat = {
            'n': n, 'events': events, 'censored': censored,
            'event_rate': round(er, 4),
            'cases_1y': case_1y, 'controls_1y': ctrl_1y,
        }
        stats[int(t)] = t_stat
        
        flag = " [SPARSE]" if n < 20 or events < 5 else ""
        print(f"  {t:3d} {n:5d} {events:7d} {censored:7d} {er:6.1%} {case_1y:8d} {ctrl_1y:8d}{flag}")
    
    # Save to JSON
    out_path = os.path.join(os.path.dirname(pred_path), f'split_statistics_{split}.json')
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved: {out_path}")
    
    return stats


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess survival analysis data')
    parser.add_argument('--mode', type=str, default='dynamic',
                        choices=['dynamic', 'landmark'],
                        help='Preprocessing mode')
    parser.add_argument('--max_t', type=int, default=24,
                        help='Max t in months for dynamic mode')
    parser.add_argument('--landmark', type=int, default=None,
                        help='Landmark months for legacy mode')
    parser.add_argument('--split', type=str, default=None,
                        choices=['train', 'val'],
                        help='Split to process. If not specified, process both.')
    
    args = parser.parse_args()
    
    if args.mode == 'dynamic':
        if args.split is None:
            preprocess_all_dynamic(args.max_t)
        else:
            preprocess_dynamic_data(args.max_t, args.split)
    else:
        if args.landmark is None:
            preprocess_all_landmarks()
        elif args.split is None:
            for split in ['train', 'val']:
                preprocess_landmark_data(args.landmark, split)
        else:
            preprocess_landmark_data(args.landmark, args.split)
