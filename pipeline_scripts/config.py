# -*- coding: utf-8 -*-
"""
Configuration for Multi-modal Survival Analysis
"""

import os
import torch


class Config:
    """Central configuration class with instance attributes"""
    
    def __init__(self):
        # ========================================================================
        # Modality Toggles
        # ========================================================================
        self.USE_IMAGE: bool = True
        self.USE_CLINICAL: bool = True
        self.USE_LABS: bool = True

        # ========================================================================
        # Modality Dropout Configuration
        # ========================================================================
        self.USE_MODALITY_DROPOUT: bool = True
        self.MODALITY_DROPOUT_PROB: float = 0.3
        self.MODALITY_DROPOUT_START_EPOCH: int = 30
        
        self.ALLOW_DROP_IMAGE: bool = True
        self.ALLOW_DROP_CLINICAL: bool = True
        self.ALLOW_DROP_LABS: bool = True
        
        self.MODALITY_DROPOUT_MODE: str = 'single'
        self.ABLATION_DISABLE_DROPOUT: bool = True
        self.ABLATION_PAD_MISSING_MODALITIES: bool = False

        # ========================================================================
        # Time Window Configuration (Leakage Prevention)
        # ========================================================================
        self.OBS_WINDOW_DAYS = 365
        self.BUFFER_DAYS = 30
        self.STRICT_TIME_CUTOFF = False
        
        # Landmark analysis settings
        self.USE_LANDMARK_ANALYSIS = False
        self.LANDMARK_TIME_DAYS = 0
        
        # ========================================================================
        # Path Configuration
        # ========================================================================
        self.BASE_PATH = "/Usersdata2/shangru/mmrf_rna"
        self.TRAIN_DATA_PATH = os.path.join(self.BASE_PATH, "train")
        self.VAL_DATA_PATH = os.path.join(self.BASE_PATH, "val")

        self.TRAIN_CLINICAL = os.path.join(self.TRAIN_DATA_PATH, "patient_train_clinical.csv")
        self.TRAIN_IMAGES = os.path.join(self.TRAIN_DATA_PATH, "train_images.npy")
        self.TRAIN_STATIC = os.path.join(self.TRAIN_DATA_PATH, "static_train.csv")
        self.TRAIN_LAB_TIMESERIES = os.path.join(self.TRAIN_DATA_PATH, "transformer_input_lab_final_train.csv")
        self.TRAIN_IMAGE_PATIENT_IDS = os.path.join(self.TRAIN_DATA_PATH, "train_image_patient_ids.npy")

        self.VAL_CLINICAL = os.path.join(self.VAL_DATA_PATH, "patient_val_clinical.csv")
        self.VAL_IMAGES = os.path.join(self.VAL_DATA_PATH, "val_images.npy")
        self.VAL_STATIC = os.path.join(self.VAL_DATA_PATH, "static_val.csv")
        self.VAL_LAB_TIMESERIES = os.path.join(self.VAL_DATA_PATH, "transformer_input_lab_final_val.csv")
        self.VAL_IMAGE_PATIENT_IDS = os.path.join(self.VAL_DATA_PATH, "val_image_patient_ids.npy")

        self.IMAGE_TRANSFORMER_PATH = os.path.join(self.BASE_PATH, "img_transformer.obj")
        self.GENE_NAMES_PATH = os.path.join(self.BASE_PATH, "gene_names.csv")

        self.OUTPUT_DIR = os.path.join(self.BASE_PATH, "outputs")
        self.CHECKPOINT_DIR = os.path.join(self.OUTPUT_DIR, "checkpoints")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        self.LOGS_DIR = os.path.join(self.OUTPUT_DIR, "logs")
        self.EXPLAIN_DIR = os.path.join(self.OUTPUT_DIR, "explain")
        self.PLOT_DIR = os.path.join(self.OUTPUT_DIR, "plots")

        self.BEST_MODEL_FILENAME = "best_model.pth"
        self.BEST_MODEL_PATH = os.path.join(self.CHECKPOINT_DIR, self.BEST_MODEL_FILENAME)

        self.GENE_IMPORTANCE_DIR = os.path.join(self.EXPLAIN_DIR, "gene_importance")
        self.IMAGE_ATTR_DIR = os.path.join(self.EXPLAIN_DIR, "image_attribution")
        
        # ========================================================================
        # Survival Analysis Configuration
        # ========================================================================
        self.OS_STATUS_COL = "os_status"
        self.OS_DAYS_COL = "os_days"
        self.PATIENT_ID_COL = "patient_id"
        self.BINARY_THRESHOLD_DAYS = 730
        self.MAX_FOLLOWUP_DAYS = 3650
        self.MIN_CENSORED_FOLLOWUP_DAYS = 30
        self.ADMIN_CENSOR_DAYS = 3650

        # ========================================================================
        # Data Processing Configuration
        # ========================================================================
        self.EVENT_AWARE_SAMPLING = True
        self.EVENT_POS_WEIGHT = 1
        self.ROBUST_SCALER = True

        # ========================================================================
        # Lab Time Series Configuration
        # ========================================================================
        self.LAB_NAMES = [
            "Creatinine",
            "Beta 2 Microglobulin",
            "Serum Free Immunoglobulin Light Chain, Kappa",
            "Hemoglobin",
            "Calcium",
            "Albumin",
            "Serum Free Immunoglobulin Light Chain, Lambda",
            "Lactate Dehydrogenase",
            "M Protein",
            "Leukocytes"
        ]
        self.NUM_LAB_TYPES = len(self.LAB_NAMES)
        self.MAX_LAB_TIMEPOINTS = 5
        self.LAB_EMBED_DIM = 128
        self.LAB_VALUE_DIM = 1
        
        self.LAB_TRANSFORMER_HIDDEN_DIM = 128
        self.LAB_TRANSFORMER_DROPOUT = 0.5
        self.LAB_TRANSFORMER_NUM_HEADS = 8
        self.LAB_TRANSFORMER_NUM_LAYERS = 3

        # ========================================================================
        # Image Encoder Configuration
        # ========================================================================
        self.IMAGE_INPUT_CHANNELS = 2
        self.IMAGE_CHANNELS = 2
        self.IMAGE_WIDTH = 224
        self.IMAGE_HEIGHT = 224
        self.CNN_HIDDEN_DIMS = [64, 128, 256]
        self.CNN_DROPOUT = 0.1

        # ========================================================================
        # Static Clinical Configuration
        # ========================================================================
        self.NUM_DRUG_CLASSES = 5
        self.STATIC_CLINICAL_INPUT_DIM = 2 + self.NUM_DRUG_CLASSES
        self.STATIC_CLINICAL_HIDDEN_DIM = 64
        self.STATIC_CLINICAL_DROPOUT = 0.1

        # ========================================================================
        # Multi-modal Fusion Configuration
        # ========================================================================
        self.FUSION_HIDDEN_DIM = 256
        self.FUSION_NUM_HEADS = 8
        self.FUSION_DROPOUT = 0.1
        self.OUTPUT_DIM = 1

        # ========================================================================
        # Training Configuration
        # ========================================================================
        self.BATCH_SIZE = 32
        self.NUM_EPOCHS = 1000
        
        self.LEARNING_RATE = 5e-5
        self.WARMUP_EPOCHS = 50
        self.MIN_LR = 1e-5
        
        self.WEIGHT_DECAY = 1.5e-5
        self.OPTIMIZER = "AdamW"
        self.SCHEDULER = "CosineAnnealingLR"
        self.T_MAX = 200
        
        # ========================================================================
        # Loss Configuration
        # ========================================================================      
        self.COX_LOSS_WEIGHT = 2.0
        self.BINARY_LOSS_WEIGHT_START = 0.2
        self.BINARY_LOSS_WEIGHT_END = 0.3
        self.BINARY_LOSS_RAMPUP_EPOCHS = 20
        
        self.GRAD_CLIP = 1.0
        self.AMP = True
        self.TENSORBOARD = True

        # ========================================================================
        # Validation and Checkpointing
        # ========================================================================
        self.BINARY_TIME_HORIZON = self.BINARY_THRESHOLD_DAYS
        self.TD_AUC_TIME_POINTS = [730]
        self.EVAL_RISK_MODE = 'breslow'
        self.EVAL_TD_AUC_DURING_TRAIN = False
        
        self.SAVE_TOP_K = 3
        self.MONITOR_METRIC = "c_index"
        self.MONITOR_MODE = "max"
        self.EARLY_STOPPING_PATIENCE = 100
        self.SAVE_CHECKPOINT_EVERY = 20
        self.SAVE_BEST_ONLY = False
        self.LOG_INTERVAL = 50
        self.LOG_EPOCH_INTERVAL = 10

        # ========================================================================
        # Explainability Configuration
        # ========================================================================
        self.IG_STEPS = 50
        self.IG_N_SAMPLES = 32
        self.SHAP_N_SAMPLES = 100
        self.SHAP_BACKGROUND_SIZE = 50
        self.GENE_TOP_N = 50

        # ========================================================================
        # Ablation Study Configuration
        # ========================================================================
        self.ABLATION_EPOCHS = 10
        self.ABLATION_EARLY_STOPPING = 10
        self.ABLATION_WARMUP_EPOCHS = 0
        self.ABLATION_EXPLAIN_SAMPLES = 30
        
        self.ABLATION_RUN_BENCHMARKS = True
        self.ABLATION_USE_ENCODER_EMBEDDINGS = True
        self.ABLATION_RUN_ALL_MODALITY = True

        # ========================================================================
        # Baseline Method Configurations
        # ========================================================================
        self.BASELINE_COXPH_PENALIZER = 0.00001
        self.BASELINE_COXPH_MAX_FEATURES = 500
        
        self.BASELINE_RSF_N_ESTIMATORS = 20
        self.BASELINE_RSF_MAX_DEPTH = 5
        self.BASELINE_RSF_MIN_SAMPLES_SPLIT = 30
        self.BASELINE_RSF_MIN_SAMPLES_LEAF = 10
        self.BASELINE_RSF_MAX_FEATURES = 10

        self.BASELINE_DEEPSURV_HIDDEN_DIMS = [64, 32]
        self.BASELINE_DEEPSURV_DROPOUT = 0.7
        self.BASELINE_DEEPSURV_LR = 0.0001
        self.BASELINE_DEEPSURV_EPOCHS = 50
        self.BASELINE_DEEPSURV_WEIGHT_DECAY = 1e-4
        self.BASELINE_DEEPSURV_MAX_FEATURES = 20
        
        self.BASELINE_GBSURV_N_ESTIMATORS = 10
        self.BASELINE_GBSURV_LEARNING_RATE = 0.001
        self.BASELINE_GBSURV_MAX_DEPTH = 3
        self.BASELINE_GBSURV_MIN_SAMPLES_SPLIT = 10
        self.BASELINE_GBSURV_MIN_SAMPLES_LEAF = 5
        self.BASELINE_GBSURV_SUBSAMPLE = 0.8
        self.BASELINE_GBSURV_MAX_FEATURES = 30

        # ========================================================================
        # Analysis Configuration
        # ========================================================================
        self.KM_RISK_GROUPS = 2

        self.DRUG_CLASS_LABELS = [
            "Bortezomib-based",
            "Carfilzomib-based",
            "IMIDs-based",
            "combined IMIDs/carfilzomib-based",
            "combined bortezomib/IMIDs-based",
        ]

        # ========================================================================
        # Miscellaneous
        # ========================================================================
        self.RANDOM_SEED = 42
        self.SEED = self.RANDOM_SEED
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.NUM_WORKERS = 0
        self.PIN_MEMORY = True
        
        # Aliases for backward compatibility
        self.td_auc_times_days = self.TD_AUC_TIME_POINTS
        self.SAVE_METRIC = self.MONITOR_METRIC
        self.BINARY_LOSS_WEIGHT = self.BINARY_LOSS_WEIGHT_START

    # ========================================================================
    # Instance Methods
    # ========================================================================
    
    def create_dirs(self):
        """Create all necessary output directories"""
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR, exist_ok=True)
        os.makedirs(self.LOGS_DIR, exist_ok=True)
        os.makedirs(self.EXPLAIN_DIR, exist_ok=True)
        os.makedirs(self.GENE_IMPORTANCE_DIR, exist_ok=True)
        os.makedirs(self.IMAGE_ATTR_DIR, exist_ok=True)
        os.makedirs(self.PLOT_DIR, exist_ok=True)
    
    def num_enabled_modalities(self) -> int:
        """Count number of enabled modalities"""
        count = 0
        if self.USE_IMAGE:
            count += 1
        if self.USE_CLINICAL:
            count += 1
        if self.USE_LABS:
            count += 1
        return count
    
    def count_active_modalities(self) -> int:
        """Alias for num_enabled_modalities()"""
        return self.num_enabled_modalities()

    def print_config(self):
        """Print configuration summary"""
        print("\n" + "-" * 80)
        print("CONFIGURATION SUMMARY")
        print("-" * 80)
        print(f"Device: {self.DEVICE}")
        print(f"Base Path: {self.BASE_PATH}")
        print(f"Output Directory: {self.OUTPUT_DIR}")
        print(f"Modalities: Image={self.USE_IMAGE}, Clinical={self.USE_CLINICAL}, Labs={self.USE_LABS}")
        print(f"Active Modality Count: {self.num_enabled_modalities()}")
        print(f"Observation Window: {self.OBS_WINDOW_DAYS}d, Buffer: {self.BUFFER_DAYS}d")
        
        print(f"\nClinical Feature Configuration:")
        print(f"  Drug Classes: {self.NUM_DRUG_CLASSES}")
        print(f"  Clinical Input Dim: {self.STATIC_CLINICAL_INPUT_DIM} (age + gender + drug_onehot)")
        
        print(f"\nModality Dropout Configuration:")
        print(f"  Enabled: {self.USE_MODALITY_DROPOUT}")
        if self.USE_MODALITY_DROPOUT:
            print(f"  Dropout Probability: {self.MODALITY_DROPOUT_PROB}")
            print(f"  Start Epoch: {self.MODALITY_DROPOUT_START_EPOCH}")
            print(f"  Mode: {self.MODALITY_DROPOUT_MODE}")
            print(f"  Droppable: Image={self.ALLOW_DROP_IMAGE}, " +
                  f"Clinical={self.ALLOW_DROP_CLINICAL}, Labs={self.ALLOW_DROP_LABS}")
            if self.num_enabled_modalities() <= 1:
                print(f"  [WARNING] Auto-disabled: Only {self.num_enabled_modalities()} modality active")
        
        print(f"\nTraining Configuration:")
        print(f"  Epochs: {self.NUM_EPOCHS}")
        print(f"  Warmup Epochs: {self.WARMUP_EPOCHS}")
        print(f"  Learning Rate: {self.LEARNING_RATE} -> {self.MIN_LR}")
        print(f"  T_MAX: {self.T_MAX}")
        print(f"  Batch Size: {self.BATCH_SIZE}")
        
        print(f"\nRegularization:")
        print(f"  Weight Decay: {self.WEIGHT_DECAY}")
        print(f"  Dropout: CNN={self.CNN_DROPOUT}, Lab={self.LAB_TRANSFORMER_DROPOUT}, Fusion={self.FUSION_DROPOUT}")
        
        print(f"\nValidation:")
        print(f"  Monitor Metric: {self.MONITOR_METRIC} ({self.MONITOR_MODE})")
        print(f"  Early Stopping Patience: {self.EARLY_STOPPING_PATIENCE}")
        print(f"  TD-AUC Time Points: {self.TD_AUC_TIME_POINTS}")
        
        print(f"\nAblation Study:")
        print(f"  Run Benchmarks: {self.ABLATION_RUN_BENCHMARKS}")
        print(f"  Use Encoder Embeddings: {self.ABLATION_USE_ENCODER_EMBEDDINGS}")
        print(f"  All-Modality Baselines: {self.ABLATION_RUN_ALL_MODALITY}")
        
        print(f"\nBaseline Configurations:")
        print(f"  CoxPH: penalizer={self.BASELINE_COXPH_PENALIZER}")
        print(f"  RSF: n_estimators={self.BASELINE_RSF_N_ESTIMATORS}, max_depth={self.BASELINE_RSF_MAX_DEPTH}")
        print(f"  DeepSurv: hidden={self.BASELINE_DEEPSURV_HIDDEN_DIMS}, dropout={self.BASELINE_DEEPSURV_DROPOUT}")
        print(f"  GBSurv: n_estimators={self.BASELINE_GBSURV_N_ESTIMATORS}, max_depth={self.BASELINE_GBSURV_MAX_DEPTH}")
        
        print("-" * 80 + "\n")

    def set_global_seed(self, seed: int = None):
        """Set random seed for reproducibility"""
        import random as _random
        import numpy as _np
        
        s = self.SEED if seed is None else seed
        _random.seed(s)
        _np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    
    def get_binary_loss_weight(self, epoch: int) -> float:
        """
        Get binary loss weight for current epoch with gradual ramp-up.
        
        Returns 0.0 if DISABLE_BINARY_LOSS is True.
        """   
        if epoch < self.BINARY_LOSS_RAMPUP_EPOCHS:
            progress = epoch / self.BINARY_LOSS_RAMPUP_EPOCHS
            return self.BINARY_LOSS_WEIGHT_START + \
                   (self.BINARY_LOSS_WEIGHT_END - self.BINARY_LOSS_WEIGHT_START) * progress
        return self.BINARY_LOSS_WEIGHT_END
    
    def should_use_modality_dropout(self, epoch: int) -> bool:
        """Determine whether to use modality dropout for current epoch"""
        if not self.USE_MODALITY_DROPOUT:
            return False
        
        if epoch < self.MODALITY_DROPOUT_START_EPOCH:
            return False
        
        if self.num_enabled_modalities() <= 1:
            return False
        
        droppable_count = 0
        if self.USE_IMAGE and self.ALLOW_DROP_IMAGE:
            droppable_count += 1
        if self.USE_CLINICAL and self.ALLOW_DROP_CLINICAL:
            droppable_count += 1
        if self.USE_LABS and self.ALLOW_DROP_LABS:
            droppable_count += 1
        
        if droppable_count <= 1:
            return False
        
        return True
    
    def get_ablation_config(self, quick_mode: bool = False):
        """Get configuration for ablation study"""
        if quick_mode:
            return {
                'num_epochs': 50,
                'warmup_epochs': 10,
                'early_stopping_patience': 15,
                'explain_samples': 20,
                'disable_dropout': self.ABLATION_DISABLE_DROPOUT
            }
        else:
            return {
                'num_epochs': self.ABLATION_EPOCHS,
                'warmup_epochs': self.ABLATION_WARMUP_EPOCHS,
                'early_stopping_patience': self.ABLATION_EARLY_STOPPING,
                'explain_samples': self.ABLATION_EXPLAIN_SAMPLES,
                'disable_dropout': self.ABLATION_DISABLE_DROPOUT
            }
    
    def get_modality_config_string(self) -> str:
        """Get a string describing current modality configuration"""
        parts = []
        if self.USE_IMAGE:
            parts.append("Image")
        if self.USE_CLINICAL:
            parts.append("Clinical")
        if self.USE_LABS:
            parts.append("Labs")
        return "+".join(parts) if parts else "None"