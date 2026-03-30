# MMRF Multimodal Dynamic Survival Analysis

Dynamic-*t* survival prediction for newly diagnosed multiple myeloma (NDMM) using multimodal data from the MMRF CoMMpass dataset (~750 patients, 624 train / 128 val). The model ingests DeepInsight-transformed gene expression images, longitudinal laboratory time series, and drug treatment histories through modality-specific encoders, fusing them via a missingness-aware gated mechanism to predict overall survival risk at any landmark *t* ∈ [1, 18] months.

## Key Results

**Internal Validation (5-fold CV on held-out val, mean ± std):**

| Metric | Proposed | DeepSurv | RSF | MLP (clinical) | GBSA |
|--------|----------|----------|-----|----------------|------|
| C-index | **0.773 ± 0.024** | 0.633 | 0.636 | 0.626 | 0.618 |
| AUC@1y | **0.789 ± 0.021** | 0.656 | 0.639 | 0.643 | 0.613 |
| AUC@2y | **0.798 ± 0.034** | 0.634 | 0.605 | 0.618 | 0.631 |

**Best fold (fold 2) held-out val evaluation:**

| Landmark | C-index | AUC@1y | AUC@2y | n (events) |
|----------|---------|--------|--------|------------|
| t = 6 m | 0.793 | 0.813 | 0.816 | 111 (17) |
| t = 12 m | 0.819 | 0.818 | 0.837 | 99 (10) |
| **Average** | **0.806** | **0.815** | **0.826** | — |

**External Validation (GSE24080, N=507, student model at t=1m):**

| Model | C-index | AUC@1y | AUC@2y |
|-------|---------|--------|--------|
| **Proposed** (image+clinical) | **0.672** | **0.740** | **0.721** |
| DeepSurv (all) | 0.645 | 0.680 | 0.671 |
| MLP (clinical) | 0.628 | 0.666 | 0.649 |
| RSF (clinical) | 0.610 | 0.665 | 0.633 |

## Project Structure

```
mmrf/
├── __init__.py              # Package entry point
├── config.py                # All hyperparameters, paths, sub-configurations (dataclass-based)
├── preprocess.py            # Data preprocessing and feature engineering
├── dataset.py               # PyTorch datasets, TSLO computation, patient-level sampling
├── model.py                 # All model architectures:
│                            #   EnhancedDynamicSurvivalModel (dual-stream lab encoder)
│                            #   DynamicSurvivalModel (base, single-stream)
│                            #   ImageOnlyStudentModel (for distillation)
│                            #   OmicsOnlyModel (ablation baseline)
│                            #   Image encoders: LightweightCNN, ResNet, timm registry
│                            #   Fusion: GatedFusion, ConcatFusion, CrossModalFusion
│                            #   Heads: Cox PH, DiscreteHazardHead
├── train.py                 # Training loop, deploy-aware dropout, curriculum sampling
├── evaluate.py              # Evaluation metrics (C-index, IPCW AUC, Brier score)
├── predict.py               # Inference API (SurvivalPredictor, batch/single prediction)
├── cv.py                    # 5-fold cross-validation pipeline (train → eval → ensemble)
├── analysis.py              # Benchmark (DeepSurv, RSF, ElasticNet, GBSA, MLP), ablation, pathway enrichment
├── explain.py               # Integrated Gradients, DeepInsight→gene mapping, temporal lab/drug attribution
├── risk.py                  # Risk stratification (logrank-optimal thresholds, Breslow estimators)
├── utils.py                 # Loss functions (CoxPH, discrete focal), Breslow/KM estimators,
│                            #   EarlyStopping, WarmupCosineScheduler, IPCW metrics
├── visualization.py         # Training curves, KM plots, gene importance, benchmark bar charts
├── main_pipeline.py         # CLI entry point and end-to-end orchestration

external_validation_gse24080.ipynb  # External validation on GSE24080 (N=509)
mmrf_tutorial.ipynb                 # Full pipeline tutorial notebook
README.md                           # This file
```

## Architecture

### Overview

The model operates in a **dynamic-*t*** paradigm: given a prediction time *t* (1–18 months post-diagnosis), it observes all data available up to *t* and predicts residual survival risk over the next 1–2 years.

### Modality Encoders

**Image Encoder** — LightweightCNN (5-block CNN, ~1M params, fully trainable) processes DeepInsight-transformed gene expression images (96×96, single channel). Image LR is scaled by `IMAGE_LR_MULT=0.1` relative to the base LR. An auxiliary image survival head (weight=0.15) provides direct CNN supervision, bypassing fusion to prevent modality laziness. Alternative backbones (ResNet-18/34/50, timm models) are also supported.

**Lab Encoder** — Dual-stream Transformer architecture (via `EnhancedDynamicSurvivalModel`):
- *Value stream*: Processes 10 lab types × *t* time bins with temporal attention using learnable decay bias and continuous time embeddings for irregular sampling.
- *Missingness stream*: Independently encodes observation patterns (TSLO, density, any-observation flags) with higher dropout to prevent overfitting on missingness.
- *Stream fusion*: Gated combination with bounded missingness influence (5–40% weight range).

**Drug Encoder** — Transformer over 3 drug categories (Bortezomib, Carfilzomib, IMiDs) × *t* time bins, with TSLO and observation density features.

### Fusion & Prediction

Modality representations are combined via **gated fusion** — missingness-aware gates conditioned on TSLO summaries and time embedding weight each modality adaptively — then projected through a 128-dim hidden layer to the survival head. Concatenation and cross-modal attention fusion are also supported.

The default survival head is **Cox PH** (single log-hazard output), requiring Breslow baseline estimators for absolute risk calibration. An alternative **discrete-time hazard** head (24 monthly bins, 2-year horizon, parameter-sharing via time embedding) can output calibrated survival curves directly.

### Training Techniques

- **Patient-level training**: Each patient contributes exactly *K* (patient, *t*) pairs per epoch (default K=3) with curriculum-weighted *t*-sampling, avoiding repeated pair oversampling.
- **Deploy-aware modality dropout** (p=0.30): Jointly drops all clinical data (labs + drugs) to simulate external deployment with image-only input. Image is never dropped.
- **Auxiliary survival heads**: Per-modality (image w=0.15, tabular w=0.10) survival heads provide undiluted gradient signals to individual encoders.
- **Curriculum sampling**: Three-phase schedule transitioning from event-rich early *t* to balanced pan-*t* coverage.
- **EMA-smoothed early stopping**: Monitors average AUC@1y across landmarks with exponential smoothing (α=0.35) and minimum epoch gating (epoch 80+) to prevent premature convergence.
- **5-fold cross-validation**: Stratified by event status; best fold promoted to main checkpoint.

### Knowledge Distillation

A multimodal teacher is distilled into an **image + summary clinical** student model for external deployment:
- Student receives DeepInsight images + 5 baseline lab values (HGB, CREAT, ALB, LDH, B2M).
- Multi-objective distillation: survival loss (α=0.3) + output KD (α=0.5) + feature alignment (α=0.2).
- Student image encoder initialized from teacher weights.
- Best student C-index (avg landmarks) on val: **0.831** at epoch 86.

### Explainability

- **Integrated Gradients** on DeepInsight images → reverse-mapped to gene-level importance via pyDeepInsight coordinates.
- **Temporal lab/drug attribution**: Signed gradient attribution across time bins reveals which clinical measurements at which time points drive risk predictions.
- **Pathway enrichment**: Over-representation analysis (ORA) and pre-ranked GSEA on top risk/protective genes against MSigDB Hallmark and Reactome gene sets.
- **Risk-stratified drug treatment patterns**: Visualization of treatment histories by risk group.

## Quick Start

### Installation

```bash
pip install -e ".[full]"
```

### Environment Setup

```bash
export MMRF_DATA_PATH=/path/to/mmrf_data
```

### Run Full Pipeline

```bash
python -m mmrf.main_pipeline --all --device cuda
```

### Step-by-Step

```bash
# Training (skips if checkpoint exists; use --force_train to retrain)
python -m mmrf.main_pipeline --train --device cuda

# Evaluation (auto-generates predictions/thresholds if missing)
python -m mmrf.main_pipeline --evaluate --device cuda

# Explainability (Integrated Gradients + gene importance)
python -m mmrf.main_pipeline --explain --device cuda --n_explain_samples 200

# Pathway enrichment analysis
python -m mmrf.main_pipeline --pathway --device cuda

# Modality ablation study
python -m mmrf.main_pipeline --ablation --device cuda

# Benchmark comparison (DeepSurv, RSF, ElasticNet, GBSA, MLP)
python -m mmrf.main_pipeline --benchmark --device cuda

# Knowledge distillation (teacher → image+clinical student)
python -m mmrf.main_pipeline --distill --device cuda
```

### Python API

```python
from mmrf.config import Config, get_dynamic_config
from mmrf.train import train_dynamic_model
from mmrf.predict import SurvivalPredictor
from mmrf.evaluate import run_complete_evaluation
from mmrf.cv import run_cv_pipeline, evaluate_cv_folds_on_val

cfg = get_dynamic_config(max_t_months=18)
cfg.create_dirs()

# Train
result = train_dynamic_model(cfg)

# Predict
predictor = SurvivalPredictor.from_checkpoint(cfg, cfg.get_best_model_path())
results = predictor.predict_batch(val_loader)

# Evaluate
metrics = run_complete_evaluation(cfg, device='cuda')

# Cross-validation
cv_results = run_cv_pipeline(cfg, device='cuda', n_folds=5)
val_metrics = evaluate_cv_folds_on_val(cfg, device='cuda')
```

## Data Directory Layout

```
mmrf_data/
├── train/
│   ├── train_images.npy              # DeepInsight gene expression images (N_train, 96, 96, 1)
│   └── train_image_patient_ids.npy   # Patient IDs corresponding to images
├── val/
│   ├── val_images.npy
│   └── val_image_patient_ids.npy
├── dynamic_18m/                      # Preprocessed landmark data (per time bin)
│   ├── train/
│   │   ├── patient_info.csv          # patient_id, os_days, os_status
│   │   ├── lab_values.npy            # (N, T, 10) lab measurements
│   │   ├── lab_masks.npy             # (N, T, 10) observation masks
│   │   ├── drug_usage.npy            # (N, T, 3) drug exposure flags
│   │   └── drug_masks.npy            # (N, T, 3) drug observation masks
│   └── val/
│       └── ...
├── img_transformer.obj               # pyDeepInsight ImageTransformer (gene→pixel mapping)
└── gene_names.csv                    # Gene name mapping for explainability
```

## Output Directory Layout

```
outputs_dynamic_18m/
├── manifest.json                          # Artifact inventory with existence checks
├── pipeline_summary.json                  # Pipeline run metadata
├── checkpoints/
│   ├── best_model.pth                     # Best teacher model checkpoint
│   └── student_model.pth                  # Distilled student model
├── norm/
│   └── normalization_stats.pkl            # Lab/age normalization statistics (fitted on train)
├── risk/
│   ├── breslow_t6.pkl, breslow_t12.pkl    # Per-landmark Breslow estimators (Cox head)
│   ├── thresholds_optimal.json            # Logrank-optimized risk thresholds
│   └── thresholds_unified.json            # Copy of optimal thresholds
├── results/
│   ├── predictions/                       # Train/val risk predictions per landmark
│   ├── dynamic_eval/                      # Evaluation summary, per-t metrics
│   ├── km/                                # Kaplan-Meier survival curve plots
│   ├── calibration/                       # Calibration plots
│   ├── ablation/                          # Modality ablation results
│   └── benchmark/                         # Baseline comparison results
├── cv/                                    # Per-fold models, metrics, splits
├── training_history/                      # Per-epoch metrics and training curves
├── explain/                               # Gene importance, IG attribution maps
├── benchmark_models/                      # Exported baseline models for external validation
└── pathway/                               # Pathway enrichment (ORA, GSEA) results
```

## Configuration

Key parameters used in the reported experiments:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SURVIVAL_HEAD_TYPE` | `'cox'` | Cox proportional hazards |
| `PRIMARY_LANDMARKS` | `[6, 12]` | Evaluation landmark time points (months) |
| `MAX_T_MONTHS` | `18` | Maximum prediction horizon |
| `IMAGE_ENCODER` | `'lightweight_cnn'` | 5-block CNN (~1M params) |
| `IMAGE_INPUT_CHANNELS` | `1` | Expression channel only |
| `IMAGE_FREEZE_MODE` | `'none'` | Fully trainable from start |
| `IMAGE_LR_MULT` | `0.1` | Image encoder LR = base_LR × 0.1 |
| `FUSION_TYPE` | `'gated'` | Missingness-aware gated fusion |
| `MODALITY_DROPOUT_MODE` | `'deploy_aware'` | Joint clinical dropout |
| `DEPLOY_SIMULATE_PROB` | `0.30` | Probability of dropping all clinical inputs |
| `AUX_IMAGE_LOSS_WEIGHT` | `0.15` | Auxiliary image survival head weight |
| `AUX_TABULAR_LOSS_WEIGHT` | `0.10` | Auxiliary tabular survival head weight |
| `OGM_GE_ENABLED` | `False` | Gradient modulation disabled |
| `BATCH_SIZE` | `48` | Training batch size |
| `GRAD_ACCUM_STEPS` | `4` | Gradient accumulation (effective batch = 192) |
| `NUM_EPOCHS` | `600` | Maximum training epochs per fold |
| `LEARNING_RATE` | `1e-4` | Base learning rate (AdamW) |
| `EARLY_STOPPING.PATIENCE` | `80` | EMA-smoothed early stopping patience |
| `EARLY_STOPPING.MIN_EPOCH` | `80/100` | Min epoch before ES (80 main / 100 per-fold CV) |
| `CV.N_FOLDS` | `5` | Stratified cross-validation folds |

## External Validation

The external validation notebook (`external_validation_gse24080.ipynb`) validates the distilled student model on the independent **GSE24080 (UAMS-565)** cohort:
- N=509 patients, 159 events, 4834 overlapping genes.
- Student model receives DeepInsight images reconstructed from GSE24080 expression data + 5 summary clinical features (HGB, CREAT, ALB, LDH, B2M).
- Benchmark baselines (DeepSurv, MLP, RSF, GBSA) are also evaluated on this cohort for comparison.
- Multi-landmark evaluation shows consistent discrimination across t=1, 3, 6, 9, 12 months.

## Dependencies

Core: `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`

Optional (for full pipeline):
- `lifelines` — Kaplan-Meier estimation, logrank tests
- `scikit-survival` (sksurv) — Random Survival Forest, IPCW metrics
- `pyDeepInsight` — Gene expression → image transformation and reverse mapping
- `gseapy` — Pathway enrichment (ORA against MSigDB)
- `timm` — Extended image backbone registry (EfficientNet, ConvNeXt, ViT, etc.)

## Citation

If you use this code, please cite the associated manuscript (in preparation).
