# -*- coding: utf-8 -*-
"""
Configuration Module for Dynamic-t Survival Analysis

Manages all hyperparameters and paths for training and evaluation.
"""

import os
import copy
import json
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple, Union
from pathlib import Path


# =============================================================================
# Constants
# =============================================================================
LANDMARK_MONTHS_LIST = [6, 12]
PRIMARY_LANDMARKS_DEFAULT = (1, 6, 12)
TIME_BIN_SIZE_DAYS = 30


# =============================================================================
# Sub-Configuration Classes
# =============================================================================
@dataclass
class EarlyStoppingConfig:
    """Configuration for early stopping with EMA-smoothed metric.

    Key design: small val + late-t sparsity leads to high variance in raw
    val_auc_1y. EMA smoothing + minimum epoch gating prevents premature
    convergence ("false early best" syndrome).
    """
    PATIENCE: int = 80
    MONITOR: str = 'val_auc_1y_avg_landmarks'
    MODE: str = 'max'
    MIN_DELTA: float = 0.0

    # --- EMA smoothing for ES metric ---
    EMA_ALPHA: float = 0.35     # EMA weight for new value (lower = smoother)
    USE_EMA_FOR_ES: bool = True  # Compare EMA-smoothed metric for ES

    # --- Minimum epoch gating ---
    MIN_EPOCH: int = 80          # ES cannot trigger before this epoch (aligned with progressive unfreeze)

    # --- Plateau detection ---
    PLATEAU_WINDOW: int = 25
    PLATEAU_MIN_IMPROVEMENT: float = 0.003


@dataclass
class CVConfig:
    """Configuration for K-Fold Cross-Validation."""
    ENABLED: bool = False
    N_FOLDS: int = 5
    STRATIFY_BY_EVENT: bool = True
    RANDOM_SEED: int = 42

    # Use current val as held-out test; CV splits within train
    HOLDOUT_VAL_AS_TEST: bool = True
    # Per-fold training
    PER_FOLD_FIXED_EPOCHS: int = 179
    PER_FOLD_FIXED_EPOCHS_LAST_FOLD: int = 1
    PER_FOLD_PATIENCE: int = 80
    PER_FOLD_MAX_EPOCHS: int = 600
    PER_FOLD_MIN_EPOCH: int = 100
    # Ensemble mode for final test prediction
    ENSEMBLE_MODE: str = 'mean'  # 'mean' | 'median' | 'best_fold'


@dataclass
class ProgressiveUnfreezeConfig:
    """Progressive unfreezing schedule for pretrained image backbone (ULMFiT-style).

    Stages unfreeze deeper layers as training progresses, allowing the model
    to first learn the projection head, then fine-tune higher-level features,
    and finally adapt low-level features with very small LR.

    For ResNet: layer4 → layer3 → layer2 → layer1+conv1
    LR multipliers decrease for earlier (lower-level) layers.
    """
    ENABLED: bool = True
    STAGE1_EPOCH: int = 50     # unfreeze layer4
    STAGE2_EPOCH: int = 100     # unfreeze layer3
    STAGE3_EPOCH: int = 150    # unfreeze layer2+layer1+conv1 (full backbone)

    # Per-stage LR multipliers (relative to base_lr)
    STAGE1_LR_MULT: float = 0.01   # layer4
    STAGE2_LR_MULT: float = 0.005  # layer3
    STAGE3_LR_MULT: float = 0.001  # early layers

    # Whether to keep BN in eval mode even after unfreezing
    KEEP_BN_FROZEN: bool = True


@dataclass
class RiskStratificationConfig:
    """Configuration for risk stratification."""
    ENABLED: bool = True
    THRESHOLD_METHOD: str = 'per_t_quantile'
    FIXED_THRESHOLD: float = 0.5
    THRESHOLD_PERCENTILE: float = 80.0
    SCORE_TYPE: str = 'log_hazard'
    NUM_RISK_GROUPS: int = 2
    HIGH_RISK_LABEL: str = 'High Risk'
    LOW_RISK_LABEL: str = 'Low Risk'
    FIT_THRESHOLD_PER_T: bool = True
    MIN_SAMPLES_FOR_FIT: int = 30
    MIN_EVENTS_FOR_FIT: int = 5


@dataclass
class BreslowConfig:
    """Configuration for Breslow baseline hazard estimation."""
    FIT_AFTER_TRAINING: bool = True
    SAVE_ESTIMATOR: bool = True
    FIT_PER_T: bool = True
    T_LIST: Optional[List[int]] = None  # Defaults to PRIMARY_LANDMARKS
    ESTIMATOR_FILENAME: str = 'breslow_estimator.pkl'
    THRESHOLDS_FILENAME: str = 'risk_thresholds.json'
    NORMALIZATION_STATS_FILENAME: str = 'normalization_stats.pkl'
    MIN_SAMPLES_FOR_FIT: int = 20
    MIN_EVENTS_FOR_FIT: int = 5
    COMPUTE_NORMALIZED_RISK: bool = True
    NORMALIZATION_METHOD: str = 'survival_complement'


@dataclass
class CurriculumSamplingConfig:
    """
 Configuration for curriculum-style t-sampling .

 Adapted for patient-level training.
 """
    ENABLED: bool = True

    # Phase 1: Include early-t from start
    PHASE1_STRATEGY: str = 'events'
    PHASE1_END_EPOCH: int = 60
    PHASE1_MIN_T: int = 1

    PHASE2_STRATEGY: str = 'events'
    PHASE2_END_EPOCH: int = 120
    PHASE2_BALANCED_WEIGHT: float = 0.5
    PHASE2_MIN_T: int = 1

    PHASE3_STRATEGY: str = 'events'
    PHASE3_MIN_T: int = 1

    MIN_EVENTS_FOR_T: int = 5
    MIN_EVENTS_EARLY_T: int = 2
    MIN_EVENTS_MID_T: int = 3
    MIN_EVENTS_LATE_T: int = 5

    EARLY_T_THRESHOLD: int = 3
    MID_T_THRESHOLD: int = 12
    EARLY_T_MAX_PROB: float = 0.15


@dataclass
class BinnedValidationConfig:
    """
 Configuration for bin-stratified validation (PRIMARY ES metric).


 Bins :
 - bin0: t in [1, 6]  - early (most events, most data)
 - bin1: t in [7, 12] - mid (moderate events)
 - bin2: t in [13, 18] - late (sparse events, high variance)
 """
    ENABLED: bool = True
    T_SELECTION: str = 'random_fixed_seed'  
    RANDOM_SEED: int = 42
    MIN_EVENTS_FOR_POOLED: int = 10

    # Bin definitions — 2-bin → 3-bin for finer late-t monitoring
    BINS_MONTHS: Tuple[Tuple[int, int], ...] = ((1, 6), (7, 12), (13, 18))
    BIN_NAMES: Tuple[str, ...] = ("1-6m", "7-12m", "13-18m")

    # Horizons for IPCW AUC and Brier
    HORIZONS_DAYS: Tuple[float, ...] = (365.0, 730.0)  # 1y, 2y

    # Compute IPCW metrics
    COMPUTE_IPCW_AUC: bool = True
    COMPUTE_IPCW_BRIER: bool = True

    # Disable fixed-t logging since we now compute it every epoch
    LOG_FIXED_T_METRICS: bool = False
    FIXED_T_LOG_FREQUENCY: int = 10

    def get_bin_for_t(self, t_month: int) -> int:
        """Get bin index for a given t value."""
        for bin_idx, (t_min, t_max) in enumerate(self.BINS_MONTHS):
            if t_min <= t_month <= t_max:
                return bin_idx
        return len(self.BINS_MONTHS) - 1

    def get_bin_t_range(self, bin_idx: int) -> Tuple[int, int]:
        """Get (t_min, t_max) for a bin index."""
        if 0 <= bin_idx < len(self.BINS_MONTHS):
            return self.BINS_MONTHS[bin_idx]
        return self.BINS_MONTHS[-1]

    def get_bin_name(self, bin_idx: int) -> str:
        """Get human-readable name for a bin index."""
        if 0 <= bin_idx < len(self.BIN_NAMES):
            return self.BIN_NAMES[bin_idx]
        return f"bin{bin_idx}"

    def get_n_bins(self) -> int:
        """Get number of bins."""
        return len(self.BINS_MONTHS)




@dataclass
class PatientLevelTrainingConfig:
    """
 Updated: Configuration for patient-level training with landmark mixture.

 Patient-level training addresses the core issue of repeated pair sampling:
 - Each patient contributes exactly ONE (patient, t) pair per epoch
 - t is assigned based on strategy (latest, random, curriculum-weighted)
 - Batches are grouped by t for proper Cox partial likelihood

 - LANDMARK_MIX_PROB: Probability of sampling from PRIMARY_LANDMARKS
 - LANDMARK_MIX_WEIGHTS: Weights for [6, 12, 18] months when sampling landmarks

 Strategies:
 - curriculum_weighted: Sample t using curriculum weights with landmark mixture
 - bin_balanced: P2 — uniform bin selection then event-weighted t within bin
 - event_biased: Prefer t values with more events globally
 - latest: Use each patient's max valid t
 - random: Uniformly random from valid t range
 """
    ENABLED: bool = True
    T_ASSIGNMENT_STRATEGY: str = 'bin_balanced'
    RANDOM_SEED: int = 42
    RESAMPLE_T_EACH_EPOCH: bool = True
    MIN_EVENTS_PER_T_BUCKET: int = 2
    MERGE_SPARSE_T_VALUES: bool = True
    MERGE_T_WINDOW: int = 2
    LATE_T_BIAS: float = 0.1
    PATIENT_PASSES_PER_EPOCH: int = 3

    # Landmark mixture sampling
    # 0.85 caused t=7-11 to be barely trained, producing bin 7-12 C-index ~0.24
    LANDMARK_MIX_PROB: float = 0.0
    # Weights for landmarks (will be normalized if not summing to 1)
    # Must match len(PRIMARY_LANDMARKS). Call Config.sync_landmarks() after changing PRIMARY_LANDMARKS.
    LANDMARK_MIX_WEIGHTS: List[float] = field(default_factory=lambda: [0.5, 0.5])

    def set_landmark_weights(self, n_landmarks: int) -> None:
        """Auto-resize LANDMARK_MIX_WEIGHTS to match n_landmarks.

        If the current length already matches, this is a no-op.
        Otherwise, assigns uniform weights 1/n for each landmark.
        """
        if len(self.LANDMARK_MIX_WEIGHTS) == n_landmarks:
            return
        self.LANDMARK_MIX_WEIGHTS = [1.0 / n_landmarks] * n_landmarks



@dataclass
class MissingDataConfig:
    """ Configuration for missing data handling features."""
    LAB_ATTEND_EMPTY_BINS: bool = True
    DRUG_ATTEND_EMPTY_BINS: bool = True
    USE_LAB_TSLO: bool = True
    USE_DRUG_TSLO: bool = True
    TSLO_MAX_VALUE: int = 18
    TSLO_NORM_FACTOR: float = 18.0
    USE_LAB_DENSITY: bool = False
    USE_DRUG_DENSITY: bool = False
    USE_LAB_ANY_FLAG: bool = True
    USE_DRUG_ANY_FLAG: bool = True


@dataclass
class GatedFusionConfig:
    """ Configuration for gated multimodal fusion."""
    ENABLED: bool = False
    GATE_HIDDEN_DIM: int = 64
    USE_DENSITY_SUMMARY_IN_GATE: bool = False
    USE_TSLO_SUMMARY_IN_GATE: bool = True
    USE_T_EMBED_IN_GATE: bool = True
    GATE_DROPOUT: float = 0.30
    TEMPERATURE: float = 1.0
    GATE_ACTIVATION: str = 'softmax'

    # New parameters for modality balancing
    MIN_WEIGHT: float = 0.0   # Allow complete modality suppression (image may be noise)
    ENTROPY_REG: float = 0.0  # No forced balance — let gate learn freely

    @property
    def GATE_TEMPERATURE(self) -> float:
        return float(self.TEMPERATURE)

    @GATE_TEMPERATURE.setter
    def GATE_TEMPERATURE(self, v: float) -> None:
        self.TEMPERATURE = float(v)


# =============================================================================
# Discrete Hazard Head Configuration
# =============================================================================
@dataclass
class DistillationConfig:
    """Configuration for teacher-student knowledge distillation.

    Train a full-modality teacher, then distill into an image-only student.
    Cox head: MSE on risk scores.
    Discrete head: per-bin BCE on hazard probabilities + feature cosine alignment.
    """
    ENABLED: bool = False

    # Loss weights (L_total = ALPHA_SURV * L_surv + ALPHA_OUTPUT * L_output_distill
    #                         + ALPHA_FEATURE * L_feature_distill)
    ALPHA_SURV: float = 0.3
    ALPHA_OUTPUT: float = 0.5
    ALPHA_FEATURE: float = 0.2
    ALPHA_AUX_IMAGE: float = 0.15
    ALPHA_IMAGE_EMBED: float = 0.1

    # Teacher model path (defaults to best_model.pth from teacher training)
    TEACHER_CHECKPOINT: str = ''

    # Student architecture
    STUDENT_HIDDEN_DIM: int = 128
    STUDENT_DROPOUT: float = 0.3
    STUDENT_NUM_LAYERS: int = 2

    # Training
    STUDENT_LANDMARKS: Optional[List[int]] = None
    STUDENT_EPOCHS: int = 300
    STUDENT_LR: float = 3e-4
    STUDENT_WEIGHT_DECAY: float = 1e-3
    STUDENT_WARMUP_EPOCHS: int = 20
    STUDENT_PATIENCE: int = 60
    STUDENT_MIN_EPOCH: int = 80
    STUDENT_BATCH_SIZE: int = 48
    STUDENT_GRAD_ACCUM: int = 2

    # Temperature for discrete hazard distillation (KL divergence)
    TEMPERATURE: float = 2.0

    # Whether to initialize student image encoder from teacher
    INIT_FROM_TEACHER: bool = True

    # Student checkpoint filename
    STUDENT_FILENAME: str = 'student_model.pth'

    # --- Summary clinical features (baseline labs available externally) ---
    # If True, student receives image + summary clinical features (last observed lab values)
    # This is the recommended mode for external deployment where baseline labs are available.
    STUDENT_USE_SUMMARY_CLINICAL: bool = True
    STUDENT_NUM_CLINICAL_FEATURES: int = 5  # number of clinical features

    # Mapping: which of the 10 MMRF lab types to use as summary clinical features
    # These 5 labs are available in both MMRF and GSE24080:
    #   idx 0: Hemoglobin (HGB)
    #   idx 1: Creatinine (CREAT)
    #   idx 4: Albumin (ALB)
    #   idx 8: LDH
    #   idx 9: B2M
    SUMMARY_CLINICAL_LAB_INDICES: List[int] = field(default_factory=lambda: [0, 1, 4, 8, 9])
    SUMMARY_CLINICAL_LAB_NAMES: List[str] = field(
        default_factory=lambda: ['HGB', 'CREAT', 'ALB', 'LDH', 'B2M']
    )

    # Expression-only mode: zeroes mutation channel, disables summary clinical.
    # Use False (default) — clinical features improve external generalization.
    EXPRESSION_ONLY_MODE: bool = False

    # Expression MLP pathway — DISABLED by default.
    # Teacher model does NOT have an expression MLP; expression is encoded via DeepInsight CNN.
    # Adding a separate MLP undermines the DeepInsight image representation.
    STUDENT_USE_EXPRESSION: bool = False
    STUDENT_N_GENES: int = 0            # Auto-detected from data if 0
    STUDENT_EXPR_HIDDEN_DIM: int = 128  # Expression MLP output dimension


@dataclass
class ImageAugmentConfig:
    """Image augmentation for training.

    Critical for small datasets — bone marrow images have rotational/flip
    symmetry, so geometric augmentation is essentially free data.
    """
    ENABLED: bool = True
    RANDOM_HFLIP: bool = True
    RANDOM_VFLIP: bool = True
    RANDOM_ROTATION: bool = True       # 0/90/180/270 degree rotation
    GAUSSIAN_NOISE_STD: float = 0.02   # small noise; 0.0 to disable
    RANDOM_ERASING_PROB: float = 0.0   # patch erasing probability; 0.0 to disable
    RANDOM_ERASING_SCALE: tuple = (0.02, 0.15)  # erasing area ratio range
    CHANNEL_DROPOUT_PROB: float = 0.0  # prob of zeroing a channel (for external val robustness)


@dataclass
class DiscreteHazardConfig:
    """
 Configuration for discrete-time logistic hazard head.

 This head outputs per-bin hazard probabilities for K future time bins.
 It does NOT require Breslow estimation for absolute risk.

 Discrete hazard model:
 - Outputs: hazard_logits in R^{K} (one per bin)
 - p_k = sigmoid(hazard_logits_k) = P(event in bin k | survived to bin k)
 - S_k = Prod_{j<=k} (1 - p_j) = survival probability at end of bin k
 - 1-year risk = 1 - S_{12} (for monthly bins)
 """
    # Number of future bins to predict (24 = 24 months = 2 years)
    NUM_BINS: int = 24
    # Bin size in days
    BIN_SIZE_DAYS: int = 30

    # Loss function options
    USE_FOCAL_LOSS: bool = True
    FOCAL_GAMMA: float = 2.0     # Focal loss focusing parameter
    FOCAL_ALPHA: float = 0.6    # Reduced from 0.75: less aggressive, better calibration

    # Regularization
    HAZARD_SMOOTHNESS_REG: float = 3e-3

    # Label smoothing
    LABEL_SMOOTHING: float = 0.02

    # Positive class weight (to handle class imbalance)
    POS_WEIGHT: float = 1.5  # Reduced from 2.0: less aggressive upweighting improves calibration

    # Maximum prediction horizon in days
    MAX_HORIZON_DAYS: int = 730

    # Auxiliary 1-year binary classification head (multi-task)
    AUX_1Y_HEAD: bool = True      # Enable auxiliary head predicting I(event within 365d)
    AUX_1Y_WEIGHT: float = 0.3    # Weight for auxiliary loss (main discrete loss weight = 1.0)

    def get_num_bins(self) -> int:
        """SINGLE SOURCE OF TRUTH for number of discrete bins K.

        K = ceil(MAX_HORIZON_DAYS / BIN_SIZE_DAYS).
        NUM_BINS is kept as a user-visible default but this method always
        re-derives K from MAX_HORIZON_DAYS / BIN_SIZE_DAYS so that the
        time grid, model output dim, and loss all agree.
        """
        return int(np.ceil(self.MAX_HORIZON_DAYS / self.BIN_SIZE_DAYS))


# ==================== Main Config Class ====================

class Config:
    """Configuration for multimodal dynamic-t survival model.

    Training: Patient-level with curriculum sampling, AUC-based early stopping.
    Evaluation: Fixed landmarks with C-index and AUC@1y.
    """

    def __init__(self, landmark_months: int = 18, dynamic_mode: bool = True,
                 run_id: Optional[str] = None,
                 primary_landmarks: Optional[List[int]] = None):
        self.DYNAMIC_T_INPUT = dynamic_mode
        self.RUN_ID = run_id or datetime.now().strftime('%Y%m%d_%H%M%S')

        # =============================================================================
        # EXPERIMENT CONTROLS — set these BEFORE training; auto_refine will NOT override
        # any parameter listed in LOCKED_PARAMS.
        # =============================================================================
        self.SURVIVAL_HEAD_TYPE: str = 'cox'        # 'cox' or 'discrete'
        self.FUSION_TYPE: str = 'concat'            # 'concat', 'gated', or 'crossmodal'

        # Image encoder freeze strategy
        # 'full': all backbone frozen, only proj trainable
        # 'partial': conv1/bn1/layer1/layer2 frozen, layer3/layer4 trainable
        # 'progressive': start full-frozen, gradually unfreeze deeper layers
        # 'none': all trainable from start
        self.IMAGE_FREEZE_MODE: str = 'progressive'
        self.IMAGE_BACKBONE_LR_MULT: float = 0.01   # backbone LR = base_LR * this
        self.CNN_DROPOUT: float = 0.3

        # Progressive unfreeze schedule (only used when IMAGE_FREEZE_MODE='progressive')
        # Stage 0 (epoch 0+): only proj trainable
        # Stage 1 (epoch STAGE1+): layer4 unfrozen
        # Stage 2 (epoch STAGE2+): layer3+layer4 unfrozen
        # Stage 3 (epoch STAGE3+): full backbone unfrozen
        self.PROGRESSIVE_UNFREEZE = ProgressiveUnfreezeConfig()

        # Params that auto_refine must NOT override.
        # Add any param name here to protect it from apply_small_dataset_overrides.
        self.LOCKED_PARAMS: set = {
            'SURVIVAL_HEAD_TYPE',
            'FUSION_TYPE',
            'IMAGE_FREEZE_MODE',
            'IMAGE_BACKBONE_LR_MULT',
            'CNN_DROPOUT',
            'PROGRESSIVE_UNFREEZE',
            'PRIMARY_LANDMARKS',
        }

        # Whether auto_tune_small is allowed at all (set False to disable)
        self.AUTO_TUNE_SMALL_DATASET: bool = True
        # =============================================================================

        # ==================== Primary Landmarks (configurable) ====================
        if primary_landmarks is not None:
            self.PRIMARY_LANDMARKS = sorted(set(primary_landmarks))
        else:
            # Default [6, 12, 18], auto-filtered to <= landmark_months
            self.PRIMARY_LANDMARKS = [t for t in PRIMARY_LANDMARKS_DEFAULT if t <= landmark_months]
            if not self.PRIMARY_LANDMARKS:
                self.PRIMARY_LANDMARKS = [landmark_months]

        # ==================== Horizons ====================
        self.HORIZONS_DAYS: List[float] = [365.0, 730.0]
        self.PRIMARY_HORIZON_DAYS: float = 730.0

        # ==================== Time Grid ====================
        if self.DYNAMIC_T_INPUT:
            self.MAX_T_MONTHS = landmark_months
            self.MIN_T_MONTHS = 1
            self.T_GRID_MONTHS = list(range(self.MIN_T_MONTHS, self.MAX_T_MONTHS + 1))
            self.BALANCED_T_ALPHA = 0.2
            self.POST_T_BUFFER_DAYS = 30
            self.MONITOR_T_MONTH = 12
            # MONITOR_T_LIST now uses PRIMARY_LANDMARKS
            self.MONITOR_T_LIST = list(self.PRIMARY_LANDMARKS)
            # Compute fixed-t validation every epoch
            self.MULTI_T_VALIDATION_FREQUENCY = 1
            self.USE_T_EMBEDDING = True
            self.T_EMBED_DIM = 16
        else:
            assert landmark_months in LANDMARK_MONTHS_LIST
            self.MAX_T_MONTHS = landmark_months
            self.MIN_T_MONTHS = landmark_months
            self.T_GRID_MONTHS = [landmark_months]
            self.BALANCED_T_ALPHA = 0.2
            self.POST_T_BUFFER_DAYS = 30
            self.MONITOR_T_MONTH = landmark_months
            self.MONITOR_T_LIST = [landmark_months]
            self.MULTI_T_VALIDATION_FREQUENCY = 1
            self.USE_T_EMBEDDING = True
            self.T_EMBED_DIM = 0
        # Time bins
        self.LANDMARK_MONTHS = landmark_months
        self.TIME_BIN_SIZE_DAYS = int(TIME_BIN_SIZE_DAYS)
        self.LANDMARK_DAYS = self.month_to_days(landmark_months)
        self.POST_LANDMARK_BUFFER_DAYS = 30
        self.NUM_TIME_BINS = self.MAX_T_MONTHS
        self.TIME_BINS = [(i * self.TIME_BIN_SIZE_DAYS, (i + 1) * self.TIME_BIN_SIZE_DAYS)
                          for i in range(self.NUM_TIME_BINS)]


        # ==================== Sub-configurations ====================
        self.RISK_STRATIFICATION = RiskStratificationConfig()
        self.BRESLOW = BreslowConfig()
        # Set Breslow T_LIST to PRIMARY_LANDMARKS
        self.BRESLOW.T_LIST = list(self.PRIMARY_LANDMARKS)
        self.CURRICULUM_SAMPLING = CurriculumSamplingConfig()
        self.MISSING_DATA = MissingDataConfig()
        self.GATED_FUSION = GatedFusionConfig()
        self.PATIENT_POOLED = BinnedValidationConfig()
        self.PATIENT_LEVEL_TRAINING = PatientLevelTrainingConfig()
        # Early stopping config with AUC-based metric
        self.EARLY_STOPPING = EarlyStoppingConfig()

        # Cross-Validation config
        self.CV = CVConfig()

        # Distillation config
        self.DISTILLATION = DistillationConfig()

        # Image augmentation config
        self.IMAGE_AUGMENT = ImageAugmentConfig()

        # Stage tag
        self.BEST_MODEL_FILENAME: str = 'best_model.pth'

        # ==================== Paths ====================
        self.BASE_PATH = os.environ.get('MMRF_DATA_PATH', os.path.join(os.getcwd(), 'data'))
        # PREDICT_DIR is set after OUTPUT_DIR is computed (see below)

        self.ORIGINAL_TRAIN_PATH = os.path.join(self.BASE_PATH, "train")
        self.ORIGINAL_VAL_PATH = os.path.join(self.BASE_PATH, "val")
        self.ORIGINAL_TRAIN_IMAGES = os.path.join(self.ORIGINAL_TRAIN_PATH, "train_images.npy")
        self.ORIGINAL_TRAIN_IMAGE_IDS = os.path.join(self.ORIGINAL_TRAIN_PATH, "train_image_patient_ids.npy")
        self.ORIGINAL_VAL_IMAGES = os.path.join(self.ORIGINAL_VAL_PATH, "val_images.npy")
        self.ORIGINAL_VAL_IMAGE_IDS = os.path.join(self.ORIGINAL_VAL_PATH, "val_image_patient_ids.npy")

        if self.DYNAMIC_T_INPUT:
            self.LANDMARK_DATA_PATH = os.path.join(self.BASE_PATH, f"dynamic_{self.MAX_T_MONTHS}m")
        else:
            self.LANDMARK_DATA_PATH = os.path.join(self.BASE_PATH, f"landmark_{landmark_months}m")

        self.TRAIN_DATA_PATH = os.path.join(self.LANDMARK_DATA_PATH, "train")
        self.VAL_DATA_PATH = os.path.join(self.LANDMARK_DATA_PATH, "val")

        self.USE_RUN_ID_IN_PATH = False

        if self.DYNAMIC_T_INPUT:
            base_output = os.path.join(self.BASE_PATH, f"outputs_dynamic_{self.MAX_T_MONTHS}m")
        else:
            base_output = os.path.join(self.BASE_PATH, f"outputs_landmark_{landmark_months}m")

        if self.USE_RUN_ID_IN_PATH:
            self.OUTPUT_DIR = os.path.join(base_output, self.RUN_ID)
        else:
            self.OUTPUT_DIR = base_output

        # PREDICT_DIR unified under OUTPUT_DIR (avoids path mismatch)
        self.PREDICT_DIR = self.OUTPUT_DIR

        # Subdirectory structure
        self.CHECKPOINT_DIR = os.path.join(self.OUTPUT_DIR, "checkpoints")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        
        self.TRAINING_HISTORY_DIR = os.path.join(self.OUTPUT_DIR, "training_history")
        self.EXPLAIN_DIR = os.path.join(self.OUTPUT_DIR, "explain")
        self.SPLITS_DIR = os.path.join(self.OUTPUT_DIR, "splits")
        self.NORM_DIR = os.path.join(self.OUTPUT_DIR, "norm")
        self.RISK_DIR = os.path.join(self.OUTPUT_DIR, "risk")
        self.DYNAMIC_EVAL_DIR = os.path.join(self.RESULTS_DIR, "dynamic_eval")
        self.PREDICTIONS_DIR = os.path.join(self.RESULTS_DIR, "predictions")
        self.ABLATION_DIR = os.path.join(self.RESULTS_DIR, "ablation")
        
        self.PATHWAY_DIR = os.path.join(self.OUTPUT_DIR, "pathway")

        # Explain config
        self.EXPLAIN_TARGET = 'log_hazard'  # 'log_hazard' for Cox, 'risk_1y'/'risk_2y' for discrete
        self.EXPLAIN_TARGETS_DISCRETE = ['risk_1y', 'risk_2y']  # horizon-specific for discrete head

        # Gene coordinates
        self.IMAGE_TRANSFORMER_PATH = os.path.join(self.BASE_PATH, "img_transformer.obj")
        self.GENE_NAMES_PATH = os.path.join(self.BASE_PATH, "gene_names.csv")
# ==================== Data columns / shapes ====================
        self.PATIENT_ID_COL = 'patient_id'
        self.OS_DAYS_COL = 'os_days'
        self.OS_STATUS_COL = 'os_status'

        self.NUM_LAB_TYPES = 10
        self.LAB_NAMES = [
            'Hemoglobin', 'Creatinine', 'Calcium', 'Leukocytes', 'Albumin',
            'Serum Free Immunoglobulin Light Chain, Lambda',
            'Serum Free Immunoglobulin Light Chain, Kappa',
            'M Protein', 'Lactate Dehydrogenase', 'Beta 2 Microglobulin'
        ]

        self.NUM_DRUG_TYPES = 3
        self.DRUG_TYPES = ['Bortezomib', 'Carfilzomib', 'IMiDs']

        # ==================== Modalities ====================
        self.USE_IMAGE = True
        self.USE_LABS = True
        self.USE_DRUGS = True
        self.USE_DEMOGRAPHICS = False
        self.USE_MUTATION = False

        # ==================== Image Encoder ====================
        self.IMAGE_ENCODER = 'resnet18'
        self.IMAGE_INPUT_CHANNELS = 1
        self.IMAGE_OUT_DIM = 64
        self.IMAGE_PRETRAINED = True
        self.IMAGE_HEIGHT = 96
        self.IMAGE_WIDTH = 96
        self.COORD_FORMAT = 'xy'  # 'xy' or 'rc' for DeepInsight gene coords
        self.FREEZE_IMAGE_BACKBONE = True
        self.UNFREEZE_EPOCH = 10_000  
        self.FREEZE_IMAGE_BN_STATS = True
        # IMAGE_FREEZE_MODE, IMAGE_BACKBONE_LR_MULT, CNN_DROPOUT set in EXPERIMENT CONTROLS
        self.IMAGE_LR_MULT: float = 1.0  # Overall image encoder LR = base_LR * this
        self.CNN_HIDDEN_DIMS = [64, 128, 256]

        # ==================== Mutation Encoder ====================
        self.N_MUT_GENES = 5000
        self.MUTATION_OUT_DIM = 64
        self.MUTATION_DROPOUT = 0.3

        # ==================== Auxiliary Image Loss ====================
        # Direct CNN supervision: bypasses fusion to give the image encoder
        # a clean gradient signal.  Without this, image gradients are diluted
        # through the fusion layer, causing "modality laziness" where the CNN
        # never learns survival-discriminative features.
        self.AUX_IMAGE_LOSS_ENABLED: bool = True
        self.AUX_IMAGE_LOSS_WEIGHT: float = 0.3    # λ_img * CoxPH(image_only_risk)
        self.AUX_IMAGE_HIDDEN_DIM: int = 32         # small MLP to prevent overfitting
        self.AUX_IMAGE_DROPOUT: float = 0.3
        self.AUX_IMAGE_WARMUP_EPOCHS: int = 0       # delay aux loss (0 = always on)
        self.AUX_IMAGE_LOSS_RAMPDOWN: bool = False   # CONSTANT weight (paper: never decay)

        # Auxiliary tabular survival head (monitors clinical branch for OGM-GE)
        self.AUX_TABULAR_LOSS_ENABLED: bool = True
        self.AUX_TABULAR_LOSS_WEIGHT: float = 0.05   # low (clinical already dominant)
        self.AUX_TABULAR_HIDDEN_DIM: int = 32

        # ==================== Lab Encoder ====================
        self.LAB_EMBED_DIM = 128
        self.LAB_TRANSFORMER_HIDDEN_DIM = 256
        self.LAB_TRANSFORMER_DROPOUT = 0.2
        # Lab Transformer capacity knobs
        self.LAB_NUM_HEADS = 4
        self.LAB_NUM_LAYERS = 2
        # Feedforward dim inside TransformerEncoderLayer
        self.LAB_FF_DIM = self.LAB_TRANSFORMER_HIDDEN_DIM

        # Whether to restrict attention to window_mask (recommended True)
        self.LAB_USE_WINDOW_IN_ATTENTION = True
        self.DRUG_USE_WINDOW_IN_ATTENTION = True
        # Set to None to use full sequence. Helps short/long t behave uniformly.
        self.ATTENTION_WINDOW_MONTHS = 6
        self.USE_LAB_TREND_FEATURES = True
        self.LAB_TREND_WINDOW = 3             # Compute trends over last N time bins
        self.LAB_TREND_DIM = 64               # MLP output dim for trend features
        self.LABEL_SMOOTHING = 0.0            # Label smoothing for discrete head (0.0 = off)
        self.INPUT_NOISE_STD = 0.0            # Gaussian noise on lab/drug inputs (0.0 = off)
        self.FEATURE_DROPOUT = 0.20

        # ==================== Drug Encoder ====================
        self.DRUG_EMBED_DIM = 64
        self.DRUG_NUM_HEADS = 4
        self.DRUG_FF_DIM = 128
        self.DRUG_NUM_LAYERS = 2
        self.DRUG_ENCODER_DROPOUT = 0.2  # unchanged

        # ==================== Model Selection ====================
        # Set to True to use EnhancedDynamicSurvivalModel with:
        # - Dual-stream lab encoder (values vs missingness separation)
        # - Temporal attention with learnable decay
        # - Continuous time embedding for irregular sampling
        self.USE_ENHANCED_MODEL = True

        # Enhanced model specific options (only used when USE_ENHANCED_MODEL=True)
        self.USE_DRUG_LAB_CROSS_ATTENTION = False

        # ==================== Demographics Encoder ====================
        self.DEMOGRAPHIC_INPUT_DIM = 2
        self.DEMOGRAPHIC_HIDDEN_DIM = 32
        self.DEMOGRAPHIC_DROPOUT = 0.2

        # ==================== Fusion ====================
        self.FUSION_HIDDEN_DIM = 128
        self.FUSION_NUM_HEADS = 4
        self.FUSION_DROPOUT = 0.35

        # ==================== Training ====================
        self.BATCH_SIZE = 48
        self.GRAD_ACCUM_STEPS = 4

        # Training dataset mode
        self.TRAIN_DATASET_MODE = 'patient'

        # Batches per epoch
        self.TRAIN_NUM_BATCHES_PER_EPOCH = None
        self.TRAIN_NUM_BATCHES_PER_EPOCH_PAIR = 110

        self.NUM_EPOCHS = 400

        self.LEARNING_RATE = 1e-4
        self.WEIGHT_DECAY = 0.01
        self.MIN_LR = 1e-7
        self.WARMUP_EPOCHS = 30

        self.USE_LR_SCHEDULER = True
        self.SCHEDULER_TYPE = 'plateau'
        self.PLATEAU_FACTOR = 0.5
        self.PLATEAU_PATIENCE = 15
        self.PLATEAU_MIN_LR = 1e-7

        self.GRAD_CLIP = 1.0
        self.GRADIENT_CLIP_NORM = 1.0

        # Early stopping now configured via EARLY_STOPPING dataclass
        self.EARLY_STOPPING_PATIENCE = 80
        self.MONITOR_METRIC = self.EARLY_STOPPING.MONITOR
        self.MONITOR_MODE = 'max'
        # Landmarks used for OBSERVATION (reported metrics, NOT driving ES)
        self.EARLY_STOP_LANDMARKS = (6, 12)  # Observation-only: reported alongside ES metric

        # ==================== 2y Guardrail  ====================
        # Prevent model from sacrificing 2y while optimizing 1y
        self.GUARDRAIL_2Y_ENABLED = True
        self.GUARDRAIL_2Y_DROP_THRESHOLD = 0.03  # veto if smoothed 2y drops > this
        self.GUARDRAIL_2Y_LANDMARKS = (6, 12)    # only stable landmarks for 2y check
        self.GUARDRAIL_2Y_EMA_ALPHA = 0.3
        self.GUARDRAIL_2Y_CONSEC_DROPS = 2
        self.GUARDRAIL_2Y_MIN_CASES = 5
        self.GUARDRAIL_2Y_MIN_CONTROLS = 5

        # ==================== Modality Dropout (Deploy-Aware) ====================
        # Mode: 'deploy_aware' (recommended) = jointly drop ALL clinical (labs+drugs)
        #        to simulate external validation where only image is available.
        #        'independent' / 'single' = per-modality dropout
        self.USE_MODALITY_DROPOUT = True
        self.MODALITY_DROPOUT_PROB = 0.50
        self.MODALITY_DROPOUT_MODE = 'deploy_aware'  # KEY: joint clinical drop
        self.MODALITY_DROPOUT_START_EPOCH = 1
        self.ALLOW_DROP_IMAGE = False   # NEVER drop deployment modality
        self.ALLOW_DROP_LABS = True
        self.ALLOW_DROP_DRUGS = True
        self.MASK_AWARE_MODALITY_DROPOUT = True

        # Deploy-aware joint dropout config
        self.DEPLOY_SIMULATE_PROB = 0.50     # prob of dropping ALL clinical per batch
        self.DEPLOY_LOSS_UPWEIGHT = 1.0      # no upweight (aux heads + OGM-GE already strengthen image signal)
                                              # ensures degraded batches drive real gradient

        # Per-modality dropout probabilities (only used in independent/single mode)
        self.IMAGE_DROPOUT_PROB = 0.0
        self.LABS_DROPOUT_PROB = 0.50
        self.DRUGS_DROPOUT_PROB = 0.50

        # ==================== OGM-GE Gradient Modulation ====================
        self.OGM_GE_ENABLED = True
        self.OGM_GE_ALPHA = 0.25        # conservative for small datasets; tune in [0.1, 0.5]
        self.OGM_GE_NOISE_SCALE = 0.0   # disabled: gradient suppression alone suffices for N≈640
        self.OGM_GE_START_EPOCH = 10    # skip warmup

        # Feature normalization in fusion (prevents modality dominance)
        self.FUSION_FEATURE_NORM = True

        # AMP and Logging
        self.AMP = False
        self.LOG_INTERVAL = 10
        self.LOG_EPOCH_INTERVAL = 1
        self.SAVE_CHECKPOINT_EVERY = 20
        self.TENSORBOARD = True

        # ==================== t-fixed batch training ====================
        self.T_FIXED_BATCH = True
        self.T_SAMPLING_WEIGHTS = 'balanced'
        self.MIN_EVENTS_PER_BATCH = 6

        # Loss

        # ==================== Survival Head Type ====================
        # SURVIVAL_HEAD_TYPE set in EXPERIMENT CONTROLS block above
        # Options: 'cox' (default) or 'discrete'
        # 'cox': Cox proportional hazards with Breslow estimator
        # 'discrete': Discrete-time logistic hazard (Nnet-survival style)

        # Discrete hazard head configuration (only used when SURVIVAL_HEAD_TYPE='discrete')
        self.DISCRETE_HAZARD = DiscreteHazardConfig()

        # Monitoring


        if self.is_discrete_head():
            self.PATIENT_POOLED.COMPUTE_IPCW_BRIER = False  # calibration only

        self.MULTI_T_WEIGHT_BY_EVENTS = True
        self.MULTI_T_WEIGHT_SQRT = True
        self.MONITOR_SMOOTHING_WINDOW = 10
        self.TRAIN_EVAL_FREQUENCY = 5
        self.BRESLOW_FIT_BATCH_SIZE = 128
        self.LOG_BIN_METRICS = False  # Set True to show per-bin C in epoch log

        # Ablation / Benchmark
        self.ABLATION_EPOCHS = 100
        self.ABLATION_WARMUP_EPOCHS = 5
        self.ABLATION_EARLY_STOPPING = 25
        self.BENCHMARK_T_LIST = list(self.PRIMARY_LANDMARKS)  # Use PRIMARY_LANDMARKS

        # Evaluation
        self.EVAL_HORIZONS_DAYS = list(self.HORIZONS_DAYS)
        self.MIN_SAMPLES_FOR_METRIC = 10
        self.MIN_EVENTS_FOR_METRIC = 3
        self.COMPUTE_CI = False
        self.CI_N_BOOTSTRAP = 200  # Number of bootstrap iterations for CI

        # Explainability
        self.EXPLAIN_N_SAMPLES = 200
        self.EXPLAIN_SPLIT = 'train'

        # Strict mode flags

        # Plot Style
        self.PLOT_STYLE = {
            'risk': '#E74C3C',
            'protective': '#3498DB',
            'neutral': '#95A5A6',
            'multimodal': '#2ECC71',
        }

        # System
        self.DEVICE = 'cuda'
        self.RANDOM_SEED = 42
        self.NUM_WORKERS = 4

        # Training control: skip training if best model exists
        self.FORCE_TRAIN = False

    # ==================== Path Reconstruction ====================

    def _update_paths(self) -> None:
        """Reconstruct all derived paths from BASE_PATH and OUTPUT_DIR.

        Call after modifying cfg.BASE_PATH or cfg.OUTPUT_DIR to propagate
        changes to all dependent path attributes.
        """
        self.ORIGINAL_TRAIN_PATH = os.path.join(self.BASE_PATH, "train")
        self.ORIGINAL_VAL_PATH = os.path.join(self.BASE_PATH, "val")
        self.ORIGINAL_TRAIN_IMAGES = os.path.join(self.ORIGINAL_TRAIN_PATH, "train_images.npy")
        self.ORIGINAL_TRAIN_IMAGE_IDS = os.path.join(self.ORIGINAL_TRAIN_PATH, "train_image_patient_ids.npy")
        self.ORIGINAL_VAL_IMAGES = os.path.join(self.ORIGINAL_VAL_PATH, "val_images.npy")
        self.ORIGINAL_VAL_IMAGE_IDS = os.path.join(self.ORIGINAL_VAL_PATH, "val_image_patient_ids.npy")

        if self.DYNAMIC_T_INPUT:
            self.LANDMARK_DATA_PATH = os.path.join(self.BASE_PATH, f"dynamic_{self.MAX_T_MONTHS}m")
        else:
            self.LANDMARK_DATA_PATH = os.path.join(self.BASE_PATH, f"landmark_{self.LANDMARK_MONTHS}m")

        self.TRAIN_DATA_PATH = os.path.join(self.LANDMARK_DATA_PATH, "train")
        self.VAL_DATA_PATH = os.path.join(self.LANDMARK_DATA_PATH, "val")

        self.IMAGE_TRANSFORMER_PATH = os.path.join(self.BASE_PATH, "img_transformer.obj")
        self.GENE_NAMES_PATH = os.path.join(self.BASE_PATH, "gene_names.csv")

        if self.DYNAMIC_T_INPUT:
            base_output = os.path.join(self.BASE_PATH, f"outputs_dynamic_{self.MAX_T_MONTHS}m")
        else:
            base_output = os.path.join(self.BASE_PATH, f"outputs_landmark_{self.LANDMARK_MONTHS}m")
        if self.USE_RUN_ID_IN_PATH:
            self.OUTPUT_DIR = os.path.join(base_output, self.RUN_ID)
        else:
            self.OUTPUT_DIR = base_output

        self.PREDICT_DIR = self.OUTPUT_DIR
        self.CHECKPOINT_DIR = os.path.join(self.OUTPUT_DIR, "checkpoints")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        
        self.TRAINING_HISTORY_DIR = os.path.join(self.OUTPUT_DIR, "training_history")
        self.EXPLAIN_DIR = os.path.join(self.OUTPUT_DIR, "explain")
        self.SPLITS_DIR = os.path.join(self.OUTPUT_DIR, "splits")
        self.NORM_DIR = os.path.join(self.OUTPUT_DIR, "norm")
        self.RISK_DIR = os.path.join(self.OUTPUT_DIR, "risk")
        self.DYNAMIC_EVAL_DIR = os.path.join(self.RESULTS_DIR, "dynamic_eval")
        self.PREDICTIONS_DIR = os.path.join(self.RESULTS_DIR, "predictions")
        self.ABLATION_DIR = os.path.join(self.RESULTS_DIR, "ablation")
        
        self.PATHWAY_DIR = os.path.join(self.OUTPUT_DIR, "pathway")

    # ==================== Path Validation Methods ====================

    def validate_paths(self, verbose: bool = True) -> bool:
        """Validate that all required data paths exist."""
        required_paths = [
            ('BASE_PATH / DATA_DIR', self.BASE_PATH),
            ('TRAIN_DATA_PATH', self.TRAIN_DATA_PATH),
            ('VAL_DATA_PATH', self.VAL_DATA_PATH),
        ]

        optional_paths = [
            ('IMAGE_TRANSFORMER_PATH', self.IMAGE_TRANSFORMER_PATH),
            ('GENE_NAMES_PATH', self.GENE_NAMES_PATH),
        ]

        missing_required = []
        missing_optional = []

        for name, path in required_paths:
            if not os.path.exists(path):
                missing_required.append((name, path))

        for name, path in optional_paths:
            if not os.path.exists(path):
                missing_optional.append((name, path))

        if verbose:
            print("\n" + "=" * 70)
            print("PATH VALIDATION")
            print("=" * 70)

            print("\nRequired paths:")
            for name, path in required_paths:
                status = "[OK]" if os.path.exists(path) else "[MISSING] MISSING"
                print(f"  [{status}] {name}")
                print(f"         {path}")

            if missing_optional:
                print("\nOptional paths (missing):")
                for name, path in missing_optional:
                    print(f"  [?] {name}")
                    print(f"      {path}")

            if missing_required:
                print("\n" + "-" * 70)
                print("[WARNING] To fix missing paths, either:")
                print(" 1. Set environment variable: export MMRF_DATA_PATH=/your/data/path")
                print(" 2. Or modify BASE_PATH in config.py")
                print("-" * 70)

            print("=" * 70 + "\n")

        return len(missing_required) == 0

    def print_paths(self) -> None:
        """Print all configured paths for debugging."""
        print("\n" + "=" * 70)
        print("CONFIGURED PATHS")
        print("=" * 70)

        path_groups = [
            ("Data Paths", [
                ('DATA_DIR', self.DATA_DIR),
                ('BASE_PATH', self.BASE_PATH),
                ('TRAIN_DATA_PATH', self.TRAIN_DATA_PATH),
                ('VAL_DATA_PATH', self.VAL_DATA_PATH),
            ]),
            ("Output Paths", [
                ('OUTPUT_DIR', self.OUTPUT_DIR),
                ('CHECKPOINT_DIR', self.CHECKPOINT_DIR),
                ('RESULTS_DIR', self.RESULTS_DIR),
            ]),
        ]

        for group_name, paths in path_groups:
            print(f"\n{group_name}:")
            for name, path in paths:
                exists = os.path.exists(path)
                status = "[OK]" if exists else "[MISSING]"
                print(f"  [{status}] {name}: {path}")

        print("=" * 70 + "\n")

    def get_data_status(self) -> Dict[str, Any]:
        """Get comprehensive data status for debugging."""
        def check_path(path: str) -> Dict[str, Any]:
            if not os.path.exists(path):
                return {'exists': False, 'path': path}

            if os.path.isdir(path):
                try:
                    files = os.listdir(path)
                    return {
                        'exists': True,
                        'type': 'directory',
                        'path': path,
                        'n_files': len(files),
                        'files': files[:10]
                    }
                except PermissionError:
                    return {'exists': True, 'type': 'directory', 'path': path, 'error': 'permission denied'}
            else:
                size_mb = os.path.getsize(path) / (1024 * 1024)
                return {
                    'exists': True,
                    'type': 'file',
                    'path': path,
                    'size_mb': round(size_mb, 2)
                }

        return {
            'base_path': check_path(self.BASE_PATH),
            'train_data': check_path(self.TRAIN_DATA_PATH),
            'val_data': check_path(self.VAL_DATA_PATH),
            'output_dir': check_path(self.OUTPUT_DIR),
        }

    # ==================== Path Methods ====================

    def get_splits_path(self) -> str:
        return os.path.join(self.SPLITS_DIR, 'splits.json')

    def get_normalization_stats_path(self) -> str:
        return os.path.join(self.NORM_DIR, self.BRESLOW.NORMALIZATION_STATS_FILENAME)

    def get_breslow_path(self, t_month: Optional[int] = None) -> str:
        if t_month is not None and self.BRESLOW.FIT_PER_T:
            base_name = f'breslow_t{t_month}.pkl'
            return os.path.join(self.RISK_DIR, base_name)
        return os.path.join(self.RISK_DIR, 'breslow.pkl')

    def get_unified_thresholds_path(self) -> str:
        return os.path.join(self.RISK_DIR, 'thresholds_unified.json')

    def get_optimal_thresholds_path(self) -> str:
        """Path for optimal thresholds (fit on train predictions via logrank/youden)."""
        return os.path.join(self.RISK_DIR, 'thresholds_optimal.json')

    def get_predictions_path(self, split: str = 'val') -> str:
        """Canonical path for predictions CSV.  split in {'train', 'val'}."""
        assert split in ('train', 'val'), f"split must be 'train' or 'val', got '{split}'"
        return os.path.join(self.PREDICTIONS_DIR, f'predictions_{split}.csv')

    def get_best_model_path(self) -> str:
        return os.path.join(self.CHECKPOINT_DIR, self.BEST_MODEL_FILENAME)

    def get_student_model_path(self) -> str:
        return os.path.join(self.CHECKPOINT_DIR, self.DISTILLATION.STUDENT_FILENAME)

    def get_evaluation_summary_path(self) -> str:
        return os.path.join(self.DYNAMIC_EVAL_DIR, 'summary_val.json')

    def get_effective_config_path(self) -> str:
        return os.path.join(self.DYNAMIC_EVAL_DIR, 'effective_config.json')

    def get_evaluation_csv_path(self) -> str:
        return os.path.join(self.DYNAMIC_EVAL_DIR, 'metrics_vs_t_val.csv')

    def get_landmark_metrics_path(self) -> str:
        """Path for landmark-specific metrics."""
        return os.path.join(self.DYNAMIC_EVAL_DIR, 'metrics_landmarks.csv')

    def get_landmark_predictions_path(self) -> str:
        """Path for landmark predictions."""
        return os.path.join(self.DYNAMIC_EVAL_DIR, 'predictions_landmarks.csv')

    def get_ablation_dir(self) -> str:
        return self.ABLATION_DIR

    def get_pathway_dir(self, tag: str = 'full') -> str:
        return os.path.join(self.PATHWAY_DIR, tag)

    def find_gene_importance_file(self, tag: str = 'full') -> Optional[str]:
        candidates = [
            os.path.join(self.EXPLAIN_DIR, 'gene_importance_signed.csv'),
            os.path.join(self.EXPLAIN_DIR, f'gene_importance_agg_{tag}.csv'),
            os.path.join(self.EXPLAIN_DIR, f'gene_importance_{tag}.csv'),
            os.path.join(self.EXPLAIN_DIR, 'gene_importance_agg.csv'),
            os.path.join(self.EXPLAIN_DIR, 'gene_importance.csv'),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return None

    # ==================== Helper Methods ====================

    def create_dirs(self):
        """Create all output directories for a full pipeline run.

        For CV fold or ablation fold training, use create_training_dirs()
        instead to avoid creating empty subdirectories.
        """
        dirs = [
            self.OUTPUT_DIR, self.CHECKPOINT_DIR, self.RESULTS_DIR,
            self.TRAINING_HISTORY_DIR, self.EXPLAIN_DIR,
            self.NORM_DIR, self.RISK_DIR,
            self.DYNAMIC_EVAL_DIR, self.PREDICTIONS_DIR,
            self.ABLATION_DIR,
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def create_training_dirs(self):
        """Create only the directories needed for model training."""
        dirs = [
            self.OUTPUT_DIR,
            self.CHECKPOINT_DIR,
            self.NORM_DIR,
            self.RISK_DIR,
            self.TRAINING_HISTORY_DIR,
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def get_breslow_t_list(self, stage: Optional[str] = None) -> List[int]:
        """Get list of t values for Breslow estimation."""
        if self.BRESLOW.T_LIST:
            return self.BRESLOW.T_LIST
        return self.PRIMARY_LANDMARKS

    def get_eval_t_list(self) -> List[int]:
        """Get list of t values for evaluation."""
        if self.DYNAMIC_T_INPUT:
            return list(range(self.MIN_T_MONTHS, self.MAX_T_MONTHS + 1))
        return [self.LANDMARK_MONTHS]

    def should_use_modality_dropout(self, epoch: int) -> bool:
        """Check if modality dropout should be applied at given epoch."""
        return (self.USE_MODALITY_DROPOUT and
                epoch >= self.MODALITY_DROPOUT_START_EPOCH)

    def get_aux_image_weight(self, epoch: int, total_epochs: int) -> float:
        """Get effective auxiliary image loss weight with warmup/rampdown.

        Schedule:
          - Before AUX_IMAGE_WARMUP_EPOCHS: weight = 0
          - After warmup: weight = AUX_IMAGE_LOSS_WEIGHT
          - If AUX_IMAGE_LOSS_RAMPDOWN: linearly decay to 0 over last 50% of training
            (lets the fused model take over once the CNN has learned good features)
        """
        if not getattr(self, 'AUX_IMAGE_LOSS_ENABLED', False):
            return 0.0
        warmup = getattr(self, 'AUX_IMAGE_WARMUP_EPOCHS', 0)
        if epoch < warmup:
            return 0.0
        w = getattr(self, 'AUX_IMAGE_LOSS_WEIGHT', 0.3)
        if getattr(self, 'AUX_IMAGE_LOSS_RAMPDOWN', True) and total_epochs > 0:
            midpoint = total_epochs * 0.5
            if epoch > midpoint:
                decay = 1.0 - (epoch - midpoint) / (total_epochs - midpoint + 1e-8)
                w *= max(0.0, decay)
        return w

    def is_patient_level_training(self) -> bool:
        """Check if patient-level training is enabled."""
        return (self.TRAIN_DATASET_MODE == 'patient' and
                self.PATIENT_LEVEL_TRAINING.ENABLED)

    # ==================== Properties ====================

    @property
    def DATA_DIR(self) -> str:
        """Alias for BASE_PATH (data root directory)."""
        return self.BASE_PATH

    @DATA_DIR.setter
    def DATA_DIR(self, value: str) -> None:
        self.BASE_PATH = value

    # ==================== Survival Head Helpers ====================

    def is_cox_head(self) -> bool:
        """ Check if using Cox head."""
        return getattr(self, 'SURVIVAL_HEAD_TYPE', 'cox').lower() == 'cox'

    def is_discrete_head(self) -> bool:
        """ Check if using discrete hazard head."""
        return getattr(self, 'SURVIVAL_HEAD_TYPE', 'cox').lower() == 'discrete'

    def get_discrete_times_days(self) -> 'np.ndarray':
        """Return the evaluation time grid in days for discrete head (length K).

        This is the SINGLE SOURCE OF TRUTH for time discretization.
        Each entry is the right edge of the corresponding bin (left-closed, right-open).
        """
        dh = self.DISCRETE_HAZARD
        K = dh.get_num_bins()
        return np.array([(i + 1) * dh.BIN_SIZE_DAYS for i in range(K)], dtype=np.float64)

    def get_discrete_time_grid(self) -> 'np.ndarray':
        """Backward-compatible alias used by evaluate.py (right edges in days)."""
        return self.get_discrete_times_days()

    def get_calibration_time_grid_days(self) -> 'np.ndarray':
        """Unified calibration time grid covering all evaluation horizons.

        Single source of truth for Brier/IBS computation for both Cox and
        discrete heads. Covers max(HORIZONS_DAYS) with TIME_BIN_SIZE_DAYS steps.
        """
        t_max = float(max(self.HORIZONS_DAYS))
        step = float(self.TIME_BIN_SIZE_DAYS)
        K = int(np.ceil(t_max / step))
        grid = np.array([(i + 1) * step for i in range(K)], dtype=np.float64)
        # Fail-fast: grid must cover all horizons
        if grid[-1] < t_max:
            raise ValueError(
                f"Calibration time grid max ({grid[-1]}) < max horizon ({t_max}). "
                f"Increase TIME_BIN_SIZE_DAYS coverage or DISCRETE_HAZARD.MAX_HORIZON_DAYS."
            )
        return grid

    def discretize_time(self, durations_days: 'np.ndarray') -> 'np.ndarray':
        """Map durations in days to discrete bin indices (left-closed, right-open).

        Bin i covers [i * BIN_SIZE_DAYS, (i+1) * BIN_SIZE_DAYS).
        Clamped to [0, K-1].
        """
        dh = self.DISCRETE_HAZARD
        K = dh.get_num_bins()
        bins = np.floor(np.asarray(durations_days, dtype=np.float64) / dh.BIN_SIZE_DAYS).astype(int)
        return np.clip(bins, 0, K - 1)

    def get_manifest_path(self) -> str:
        """Path for artifact manifest JSON."""
        return os.path.join(self.OUTPUT_DIR, 'manifest.json')

    def month_to_days(self, months: float) -> float:
        """Convert months to days using TIME_BIN_SIZE_DAYS.

        All month-to-day conversions should use this (or cfg.TIME_BIN_SIZE_DAYS
        directly) instead of scattered 30/30.44 magic numbers.
        """
        return months * self.TIME_BIN_SIZE_DAYS

    def get_head_output_dim(self) -> int:
        """ Get output dimension for survival head."""
        if self.is_discrete_head():
            return self.DISCRETE_HAZARD.get_num_bins()
        return 1  # Cox head outputs single log-hazard

    def get_effective_batches_per_epoch(self, n_patients: int) -> int:
        """Get effective number of batches per epoch."""
        if self.TRAIN_NUM_BATCHES_PER_EPOCH is not None:
            return self.TRAIN_NUM_BATCHES_PER_EPOCH

        if self.is_patient_level_training():
            passes = self.PATIENT_LEVEL_TRAINING.PATIENT_PASSES_PER_EPOCH
            return int(np.ceil(n_patients * passes / self.BATCH_SIZE))
        else:
            return self.TRAIN_NUM_BATCHES_PER_EPOCH_PAIR

    def get_curriculum_min_t(self, epoch: int) -> int:
        """Get minimum t value for curriculum at given epoch."""
        cs = self.CURRICULUM_SAMPLING

        if not cs.ENABLED:
            return self.MIN_T_MONTHS

        if epoch <= cs.PHASE1_END_EPOCH:
            return cs.PHASE1_MIN_T
        elif epoch <= cs.PHASE2_END_EPOCH:
            return cs.PHASE2_MIN_T
        else:
            return cs.PHASE3_MIN_T

    def get_min_events_for_t(self, t_month: int) -> int:
        """Get minimum events required for t value."""
        cs = self.CURRICULUM_SAMPLING

        if t_month < cs.EARLY_T_THRESHOLD:
            return cs.MIN_EVENTS_EARLY_T
        elif t_month < cs.MID_T_THRESHOLD:
            return cs.MIN_EVENTS_MID_T
        else:
            return cs.MIN_EVENTS_LATE_T

    def dump_effective_config(self) -> str:
        """Save effective config to JSON for reproducibility."""
        path = self.get_effective_config_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

        print(f"Effective config saved to: {path}")
        return path

    # ==================== Validation ====================

    def validate(self, stage: str = 'train') -> bool:
        """Validate configuration."""
        errors = []
        warnings = []

        # Discrete head contract validation
        if self.is_discrete_head():
            dh = self.DISCRETE_HAZARD
            times_days = self.get_discrete_times_days()
            required_horizons = getattr(self, 'HORIZONS_DAYS', [365.0, 730.0])
            max_grid = float(times_days[-1]) if len(times_days) > 0 else 0.0
            max_horizon = max(required_horizons) if required_horizons else 730.0
            if max_grid < max_horizon:
                errors.append(
                    f"Discrete head: max(times_days)={max_grid} < max(HORIZONS_DAYS)={max_horizon}. "
                    f"Increase DISCRETE_HAZARD.MAX_HORIZON_DAYS (currently {dh.MAX_HORIZON_DAYS}) "
                    f"or DISCRETE_HAZARD.NUM_BINS (currently {dh.NUM_BINS})."
                )
            if dh.BIN_SIZE_DAYS != self.TIME_BIN_SIZE_DAYS:
                warnings.append(
                    f"DISCRETE_HAZARD.BIN_SIZE_DAYS ({dh.BIN_SIZE_DAYS}) != "
                    f"Config.TIME_BIN_SIZE_DAYS ({self.TIME_BIN_SIZE_DAYS}). "
                    f"Ensure this is intentional."
                )

        # Updated whitelist with new metrics
        valid_metrics = [
            'val_c_avg_landmarks',
            'val_c_overall_landmarks',
            'val_auc_1y_avg_landmarks',
            'val_auc_1y_avg_es',
            'val_auc_2y_avg_landmarks',
            'val_c_weighted',
            'val_patient_pooled_c',
            'val_c_avg',
            'val_auc_1y',
        ]

        if self.MONITOR_METRIC not in valid_metrics:
            warnings.append(
                f"MONITOR_METRIC '{self.MONITOR_METRIC}' not in standard list: {valid_metrics}"
            )

        # Validate paths exist for training
        if stage == 'train':
            if not os.path.exists(self.TRAIN_DATA_PATH):
                warnings.append(f"Train data path does not exist: {self.TRAIN_DATA_PATH}")

        # Validate PRIMARY_LANDMARKS
        for t in self.PRIMARY_LANDMARKS:
            if t < 1 or t > self.MAX_T_MONTHS:
                errors.append(f"PRIMARY_LANDMARKS t={t} out of range [1, {self.MAX_T_MONTHS}]")

        # Validate LANDMARK_MIX_WEIGHTS
        plt_cfg = self.PATIENT_LEVEL_TRAINING
        if len(plt_cfg.LANDMARK_MIX_WEIGHTS) != len(self.PRIMARY_LANDMARKS):
            errors.append(
                f"LANDMARK_MIX_WEIGHTS length ({len(plt_cfg.LANDMARK_MIX_WEIGHTS)}) "
                f"must match PRIMARY_LANDMARKS length ({len(self.PRIMARY_LANDMARKS)})"
            )

        # Print results
        if warnings:
            for w in warnings:
                print(f"[WARNING] {w}")

        if errors:
            msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            raise ValueError(msg)

        return True

    def validate_time_params(self) -> bool:
        """Validate time-related parameters for consistency.

        Checks:
        - max(PRIMARY_LANDMARKS) <= MAX_T_MONTHS
        - All landmarks are positive integers
        - get_eval_t_list() doesn't exceed MAX_T_MONTHS
        """
        errors = []

        # Deduplicate and sort
        self.PRIMARY_LANDMARKS = sorted(set(self.PRIMARY_LANDMARKS))

        # All positive integers
        for t in self.PRIMARY_LANDMARKS:
            if not isinstance(t, int) or t < 1:
                errors.append(f"PRIMARY_LANDMARKS contains non-positive or non-int: {t}")

        # Max landmark <= MAX_T_MONTHS
        if self.PRIMARY_LANDMARKS and max(self.PRIMARY_LANDMARKS) > self.MAX_T_MONTHS:
            errors.append(
                f"max(PRIMARY_LANDMARKS)={max(self.PRIMARY_LANDMARKS)} > "
                f"MAX_T_MONTHS={self.MAX_T_MONTHS}"
            )

        # Eval t list bounded
        eval_ts = self.get_eval_t_list()
        if eval_ts and max(eval_ts) > self.MAX_T_MONTHS:
            errors.append(f"get_eval_t_list() max={max(eval_ts)} > MAX_T_MONTHS={self.MAX_T_MONTHS}")

        # Discrete head: time grid must cover evaluation horizons
        if self.is_discrete_head():
            times_days = self.get_discrete_times_days()
            required_horizons = getattr(self, 'HORIZONS_DAYS', [365.0, 730.0])
            max_grid = float(times_days[-1]) if len(times_days) > 0 else 0.0
            max_horizon = max(required_horizons) if required_horizons else 730.0
            if max_grid < max_horizon:
                errors.append(
                    f"Discrete time grid max={max_grid} days does not cover "
                    f"max evaluation horizon={max_horizon} days"
                )

        # Breslow T_LIST consistency
        if self.BRESLOW.T_LIST:
            for t in self.BRESLOW.T_LIST:
                if t > self.MAX_T_MONTHS:
                    errors.append(f"BRESLOW.T_LIST contains t={t} > MAX_T_MONTHS={self.MAX_T_MONTHS}")

        if errors:
            for e in errors:
                print(f"[TIME PARAM ERROR] {e}")
            return False

        print(f"[OK] Time params validated: PRIMARY_LANDMARKS={self.PRIMARY_LANDMARKS}, "
              f"MAX_T={self.MAX_T_MONTHS}, eval_t_range=[{min(eval_ts)},{max(eval_ts)}]")
        return True

    def sync_landmarks(self) -> None:
        """Synchronize all dependent settings after PRIMARY_LANDMARKS is changed.

        Call this after modifying cfg.PRIMARY_LANDMARKS (and optionally
        cfg.MAX_T_MONTHS) to propagate changes to:
          - LANDMARK_MIX_WEIGHTS (auto-resize)
          - MAX_T_MONTHS (enlarge if needed)
          - T_GRID_MONTHS, NUM_TIME_BINS, TIME_BINS
          - MONITOR_T_LIST, BRESLOW.T_LIST
          - BENCHMARK_T_LIST
          - PATIENT_POOLED.BINS_MONTHS / BIN_NAMES
          - Data and output directory paths

        Example:
            cfg = get_dynamic_config(max_t_months=24)
            cfg.PRIMARY_LANDMARKS = [6, 12, 18, 24]
            cfg.sync_landmarks()
        """
        landmarks = sorted(set(self.PRIMARY_LANDMARKS))
        self.PRIMARY_LANDMARKS = landmarks
        n_lm = len(landmarks)

        # 1. Resize landmark weights
        plt_cfg = self.PATIENT_LEVEL_TRAINING
        plt_cfg.set_landmark_weights(n_lm)

        # 2. Ensure MAX_T_MONTHS covers the largest landmark
        max_lm = max(landmarks) if landmarks else self.MAX_T_MONTHS
        if max_lm > self.MAX_T_MONTHS:
            self.MAX_T_MONTHS = max_lm

        # 3. Rebuild time grid
        if self.DYNAMIC_T_INPUT:
            self.T_GRID_MONTHS = list(range(self.MIN_T_MONTHS, self.MAX_T_MONTHS + 1))
        else:
            self.T_GRID_MONTHS = [self.MAX_T_MONTHS]

        # 4. Rebuild time bins
        self.NUM_TIME_BINS = self.MAX_T_MONTHS
        self.TIME_BINS = [
            (i * self.TIME_BIN_SIZE_DAYS, (i + 1) * self.TIME_BIN_SIZE_DAYS)
            for i in range(self.NUM_TIME_BINS)
        ]

        # 5. Sync monitor / Breslow / benchmark lists
        self.MONITOR_T_LIST = list(landmarks)
        self.BRESLOW.T_LIST = list(landmarks)
        self.BENCHMARK_T_LIST = list(landmarks)

        # 6. Extend BINS_MONTHS if max landmark exceeds current ceiling
        pp = self.PATIENT_POOLED
        current_bins = list(pp.BINS_MONTHS)
        if current_bins:
            current_max = max(t_max for _, t_max in current_bins)
        else:
            current_max = 0
        if max_lm > current_max:
            new_bin = (current_max + 1, max_lm)
            current_bins.append(new_bin)
            pp.BINS_MONTHS = tuple(current_bins)
            names = list(pp.BIN_NAMES)
            names.append(f"{current_max}-{max_lm}m")
            pp.BIN_NAMES = tuple(names)

        # 7. Rebuild data/output paths for new MAX_T_MONTHS
        if self.DYNAMIC_T_INPUT:
            self.LANDMARK_DATA_PATH = os.path.join(self.BASE_PATH, f"dynamic_{self.MAX_T_MONTHS}m")
        else:
            self.LANDMARK_DATA_PATH = os.path.join(
                self.BASE_PATH, f"landmark_{self.MAX_T_MONTHS}m")
        self.TRAIN_DATA_PATH = os.path.join(self.LANDMARK_DATA_PATH, "train")
        self.VAL_DATA_PATH = os.path.join(self.LANDMARK_DATA_PATH, "val")

        if self.DYNAMIC_T_INPUT:
            base_output = os.path.join(self.BASE_PATH, f"outputs_dynamic_{self.MAX_T_MONTHS}m")
        else:
            base_output = os.path.join(
                self.BASE_PATH, f"outputs_landmark_{self.MAX_T_MONTHS}m")
        if self.USE_RUN_ID_IN_PATH:
            self.OUTPUT_DIR = os.path.join(base_output, self.RUN_ID)
        else:
            self.OUTPUT_DIR = base_output

        self.PREDICT_DIR = self.OUTPUT_DIR
        self.CHECKPOINT_DIR = os.path.join(self.OUTPUT_DIR, "checkpoints")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        
        self.TRAINING_HISTORY_DIR = os.path.join(self.OUTPUT_DIR, "training_history")
        self.EXPLAIN_DIR = os.path.join(self.OUTPUT_DIR, "explain")
        self.SPLITS_DIR = os.path.join(self.OUTPUT_DIR, "splits")
        self.NORM_DIR = os.path.join(self.OUTPUT_DIR, "norm")
        self.RISK_DIR = os.path.join(self.OUTPUT_DIR, "risk")
        self.DYNAMIC_EVAL_DIR = os.path.join(self.RESULTS_DIR, "dynamic_eval")
        self.PREDICTIONS_DIR = os.path.join(self.RESULTS_DIR, "predictions")
        self.ABLATION_DIR = os.path.join(self.RESULTS_DIR, "ablation")
        
        self.PATHWAY_DIR = os.path.join(self.OUTPUT_DIR, "pathway")

        print(f"[sync_landmarks] PRIMARY_LANDMARKS={self.PRIMARY_LANDMARKS}")
        print(f"  LANDMARK_MIX_WEIGHTS={plt_cfg.LANDMARK_MIX_WEIGHTS}")
        print(f"  MAX_T_MONTHS={self.MAX_T_MONTHS}")
        print(f"  NUM_TIME_BINS={self.NUM_TIME_BINS}")
        print(f"  T_GRID_MONTHS=[{min(self.T_GRID_MONTHS)}..{max(self.T_GRID_MONTHS)}]")
        print(f"  BINS_MONTHS={pp.BINS_MONTHS}")
        print(f"  LANDMARK_DATA_PATH={self.LANDMARK_DATA_PATH}")
        print(f"  OUTPUT_DIR={self.OUTPUT_DIR}")

    def get_discrete_bin_index_for_horizon(self, horizon_days: float) -> int:
        """Get the bin index corresponding to a given horizon in days.

        Uses the discrete time grid (right-edge bins) to find the closest
        bin. Returns clamped to [0, K-1].
        """
        times = self.get_discrete_times_days()
        idx = int(np.searchsorted(times, horizon_days, side='left'))
        return min(idx, len(times) - 1)

    def clone(self) -> 'Config':
        cfg2 = Config(landmark_months=self.MAX_T_MONTHS, dynamic_mode=self.DYNAMIC_T_INPUT,
                      run_id=self.RUN_ID)
        for k, v in self.__dict__.items():
            setattr(cfg2, k, copy.deepcopy(v))
        return cfg2


    # ==================== Serialization ====================

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if isinstance(value, (RiskStratificationConfig, BreslowConfig, CurriculumSamplingConfig,
                                  MissingDataConfig, GatedFusionConfig,
                                  BinnedValidationConfig, PatientLevelTrainingConfig,
                                  EarlyStoppingConfig, DiscreteHazardConfig, DistillationConfig,
                                  ProgressiveUnfreezeConfig, CVConfig, ImageAugmentConfig)):
                result[key] = asdict(value)
            elif not key.startswith('_'):
                result[key] = value
        return result

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Config':
        cfg = cls()
        for key, value in d.items():
            if hasattr(cfg, key):
                if key == 'PATIENT_POOLED':
                    for k, v in value.items():
                        setattr(cfg.PATIENT_POOLED, k, v)
                elif key == 'PATIENT_LEVEL_TRAINING':
                    for k, v in value.items():
                        setattr(cfg.PATIENT_LEVEL_TRAINING, k, v)
                elif key == 'RISK_STRATIFICATION':
                    for k, v in value.items():
                        setattr(cfg.RISK_STRATIFICATION, k, v)
                elif key == 'BRESLOW':
                    for k, v in value.items():
                        setattr(cfg.BRESLOW, k, v)
                elif key == 'CURRICULUM_SAMPLING':
                    for k, v in value.items():
                        setattr(cfg.CURRICULUM_SAMPLING, k, v)
                elif key == 'MISSING_DATA':
                    for k, v in value.items():
                        setattr(cfg.MISSING_DATA, k, v)
                elif key == 'GATED_FUSION':
                    for k, v in value.items():
                        setattr(cfg.GATED_FUSION, k, v)
                elif key == 'EARLY_STOPPING':
                    for k, v in value.items():
                        setattr(cfg.EARLY_STOPPING, k, v)
                elif key == 'DISCRETE_HAZARD':
                    for k, v in value.items():
                        setattr(cfg.DISCRETE_HAZARD, k, v)
                elif key == 'DISTILLATION':
                    for k, v in value.items():
                        setattr(cfg.DISTILLATION, k, v)
                elif key == 'CV':
                    for k, v in value.items():
                        setattr(cfg.CV, k, v)
                elif key == 'PROGRESSIVE_UNFREEZE':
                    for k, v in value.items():
                        setattr(cfg.PROGRESSIVE_UNFREEZE, k, v)
                elif key == 'IMAGE_AUGMENT':
                    for k, v in value.items():
                        setattr(cfg.IMAGE_AUGMENT, k, v)
                else:
                    setattr(cfg, key, value)
        return cfg

    def print_config(self):
        print("\n" + "=" * 80)
        mode_str = f"Dynamic-t (max_t={self.MAX_T_MONTHS}m)" if self.DYNAMIC_T_INPUT else f"Landmark {self.LANDMARK_MONTHS}m"
        print(f"CONFIGURATION: {mode_str}")
        print("=" * 80)

        print(f"\n--- Run ID: {self.RUN_ID} ---")

        # Show DATA_DIR
        print(f"\n--- Data Paths ---")
        print(f"DATA_DIR: {self.DATA_DIR}")
        print(f"TRAIN_DATA_PATH: {self.TRAIN_DATA_PATH}")
        print(f"VAL_DATA_PATH: {self.VAL_DATA_PATH}")
        print(f"OUTPUT_DIR: {self.OUTPUT_DIR}")

        # Highlight PRIMARY_LANDMARKS and new features
        print(f"\n--- Primary Landmarks (OBSERVATION ONLY) ---")
        print(f"PRIMARY_LANDMARKS: {self.PRIMARY_LANDMARKS} (reported, not driving ES)")
        print(f"Early Stop Metric: {self.EARLY_STOPPING.MONITOR} (pan-t)")
        print(f"Landmark Mix Prob: {self.PATIENT_LEVEL_TRAINING.LANDMARK_MIX_PROB}")
        print(f"Landmark Mix Weights: {self.PATIENT_LEVEL_TRAINING.LANDMARK_MIX_WEIGHTS}")

        # Survival Head Type
        print(f"\n--- Survival Head ---")
        print(f"Head Type: {getattr(self, 'SURVIVAL_HEAD_TYPE', 'cox').upper()}")
        if self.is_discrete_head():
            dh = self.DISCRETE_HAZARD
            K = dh.get_num_bins()
            print(f"  Num Bins (K): {K} (from ceil({dh.MAX_HORIZON_DAYS}/{dh.BIN_SIZE_DAYS}))")
            print(f"  Bin Size: {dh.BIN_SIZE_DAYS} days")
            print(f"  Max Horizon: {dh.MAX_HORIZON_DAYS} days")
            print(f"  Focal Loss: {dh.USE_FOCAL_LOSS}")
            if dh.AUX_1Y_HEAD:
                print(f"  Aux 1y Head: weight={dh.AUX_1Y_WEIGHT}")
        else:
            print(f"  (Requires Breslow for absolute risk)")

        if self.DYNAMIC_T_INPUT:
            print(f"t range: {self.MIN_T_MONTHS}..{self.MAX_T_MONTHS} months")
            print(f"Monitor t list: {self.MONITOR_T_LIST}")

        print(f"\n--- Training Mode ---")
        print(f"Dataset Mode: {self.TRAIN_DATASET_MODE}")
        if self.is_patient_level_training():
            plt_cfg = self.PATIENT_LEVEL_TRAINING
            print(f"Patient-Level Training: ENABLED")
            print(f"  T Assignment: {plt_cfg.T_ASSIGNMENT_STRATEGY}")
            print(f"  Resample each epoch: {plt_cfg.RESAMPLE_T_EACH_EPOCH}")
            print(f"  Late-t bias: {plt_cfg.LATE_T_BIAS}")
            print(f"  Landmark Mix: {plt_cfg.LANDMARK_MIX_PROB*100:.0f}% from {self.PRIMARY_LANDMARKS}")
        else:
            print(f"Patient-Level Training: DISABLED (using pair sampling)")

        print(f"\n--- Training Parameters ---")
        print(f"LR: {self.LEARNING_RATE} (warmup: {self.WARMUP_EPOCHS} epochs)")
        print(f"Weight Decay: {self.WEIGHT_DECAY}")
        print(f"Early Stop Patience: {self.EARLY_STOPPING.PATIENCE}")

        print(f"\n--- Binned Validation (PRIMARY ES metric) ---")
        pp = self.PATIENT_POOLED
        print(f"Enabled: {pp.ENABLED}")
        print(f"T Selection: {pp.T_SELECTION}")
        print(f"Bins: {pp.BINS_MONTHS} -> {pp.BIN_NAMES}")
        print(f"IPCW AUC: {pp.COMPUTE_IPCW_AUC}, IPCW Brier: {pp.COMPUTE_IPCW_BRIER}")
        print(f"Primary ES metric: {self.EARLY_STOPPING.MONITOR} (pan-t)")
        print(f"Landmarks {self.PRIMARY_LANDMARKS} are OBSERVATION-ONLY")

        print(f"\n--- Modality Dropout ---")
        print(f"Enabled: {self.USE_MODALITY_DROPOUT}")
        print(f"Prob: {self.MODALITY_DROPOUT_PROB} (start epoch: {self.MODALITY_DROPOUT_START_EPOCH})")
        print(f"Drop Image: {self.ALLOW_DROP_IMAGE}, Drop Drugs: {self.ALLOW_DROP_DRUGS}")

        print(f"\n--- Auxiliary Image Loss ---")
        print(f"Enabled: {getattr(self, 'AUX_IMAGE_LOSS_ENABLED', False)}")
        if getattr(self, 'AUX_IMAGE_LOSS_ENABLED', False):
            print(f"Weight: {self.AUX_IMAGE_LOSS_WEIGHT} | Hidden: {self.AUX_IMAGE_HIDDEN_DIM}")
            print(f"Warmup: {self.AUX_IMAGE_WARMUP_EPOCHS} epochs | Rampdown: {self.AUX_IMAGE_LOSS_RAMPDOWN}")

        print(f"\n--- Gated Fusion ---")
        gf = self.GATED_FUSION
        print(f"Gate Hidden: {gf.GATE_HIDDEN_DIM} | Dropout: {gf.GATE_DROPOUT}")
        print(f"T Embed Dim: {self.T_EMBED_DIM}")

        print(f"\n--- Distillation ---")
        dd = self.DISTILLATION
        print(f"Enabled: {dd.ENABLED}")
        if dd.ENABLED:
            print(f"Alpha (surv/output/feature/aux_img/img_embed): "
                  f"{dd.ALPHA_SURV}/{dd.ALPHA_OUTPUT}/{dd.ALPHA_FEATURE}/"
                  f"{dd.ALPHA_AUX_IMAGE}/{dd.ALPHA_IMAGE_EMBED}")
            print(f"Student: epochs={dd.STUDENT_EPOCHS}, lr={dd.STUDENT_LR}, "
                  f"min_epoch={dd.STUDENT_MIN_EPOCH}")
            print(f"Init from teacher: {dd.INIT_FROM_TEACHER}")

        print("=" * 80 + "\n")


# ==================== Factory Functions ====================


def get_dynamic_config(max_t_months: int = 18, run_id: Optional[str] = None) -> Config:
    return Config(landmark_months=max_t_months, dynamic_mode=True, run_id=run_id)
