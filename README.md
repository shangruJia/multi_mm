# MMRF Multimodal Dynamic Survival Analysis

Dynamic-*t* survival prediction for newly diagnosed multiple myeloma (NDMM) using multimodal data from the MMRF CoMMpass dataset (~750 patients, 624 train / 128 val). The model ingests DeepInsight-transformed gene expression images, longitudinal laboratory time series, and drug treatment histories through modality-specific encoders, fusing them via a missingness-aware gated mechanism to predict overall survival risk at any landmark *t* ∈ [1, 18] months.

> **Manuscript:** *Dynamic multimodal survival prediction in multiple myeloma integrating gene expression, longitudinal laboratory measurements, and treatment history* (Briefings in Bioinformatics, BIB-26-0891). This repository contains the full pipeline plus all analyses added during the major revision — see [`REVISION_CHANGES.md`](REVISION_CHANGES.md) and [`revision_experiments.ipynb`](revision_experiments.ipynb).

## Key Results

**Internal Validation (5-fold CV on held-out val, mean ± std):**

| Metric | Proposed | DeepSurv | RSF | MLP (clinical) | GBSA |
|--------|----------|----------|-----|----------------|------|
| C-index | **0.773 ± 0.024** | 0.633 | 0.636 | 0.626 | 0.618 |
| AUC@1y | **0.789 ± 0.021** | 0.656 | 0.639 | 0.643 | 0.613 |
| AUC@2y | **0.798 ± 0.034** | 0.634 | 0.605 | 0.618 | 0.631 |

**Best fold (fold 2) held-out val evaluation, with bootstrap 95% CI:**

| Landmark | C-index (95% CI) | AUC@1y | AUC@2y | n (events) |
|----------|------------------|--------|--------|------------|
| t = 6 m | 0.793 (0.713–0.882) | 0.813 | 0.816 | 111 (17) |
| t = 12 m | 0.819 (0.709–0.913) | 0.818 | 0.837 | 99 (10) |
| **Average** | **0.806** | **0.815** | **0.826** | — |

**External Validation (GSE24080, N=507, distilled student at t=1m):**

| Model | C-index | AUC@1y | AUC@2y |
|-------|---------|--------|--------|
| **Proposed** (image+clinical) | **0.672** | **0.740** | **0.721** |
| DeepSurv (all) | 0.645 | 0.680 | 0.671 |
| MLP (clinical) | 0.628 | 0.666 | 0.649 |
| RSF (clinical) | 0.610 | 0.665 | 0.633 |

### Revision analyses (reviewer-requested)

**Same-input baselines — paired bootstrap ΔC (proposed − comparator), 2000 resamples:**

| Comparator | ΔC @ t=6 (p) | ΔC @ t=12 (p) | Mean over landmarks |
|------------|--------------|---------------|---------------------|
| ISS staging | +0.163 (0.006) | +0.084 (0.080) | +0.123 |
| ISS + baseline LDH | +0.211 | +0.146 | +0.178 |
| Landmark Cox | +0.186 (0.006) | +0.239 (0.020) | +0.213 |
| Landmark RSF | +0.103 (0.224) | +0.195 (0.034) | +0.149 |
| Dynamic-DeepHit | C = 0.568 / 0.538 (baseline) | — | — |

**Robustness / stability:**

| Analysis | Result | Reviewer |
|----------|--------|----------|
| Multi-seed 5-fold repeat (seeds 42/1/2) | 0.773 / 0.749 / 0.770 → **0.764 ± 0.013** | R3.1 |
| Hyperparameter sensitivity sweep | C-index range **0.766–0.809**, no training instability | R2.3 |
| Cross-fold calibration (MAE ± SD) | cross-fold SD **0.010–0.024** | R2.3 |
| Schoenfeld PH test (risk score) | global p = **0.52** (t=6), **0.85** (t=12) — no PH violation | R2.4 |
| No-treatment-branch ablation | t=6 0.793→0.777 (ΔC +0.016, p=0.716); t=12 0.819→0.767 (ΔC +0.052, p=0.222) | R1/R2.5 |

All of the above are regenerated end-to-end by [`revision_experiments.ipynb`](revision_experiments.ipynb); see [Reproducing the revision experiments](#reproducing-the-revision-experiments).

## Project Structure

```
mmrf/                            # Python package (import as `mmrf`)
├── __init__.py                  # Package entry point
├── config.py                    # All hyperparameters, paths, sub-configurations (dataclass-based)
├── preprocess.py                # Data preprocessing and feature engineering (carries iss_stage)
├── dataset.py                   # PyTorch datasets, TSLO computation, patient-level sampling
├── model.py                     # All model architectures (Enhanced/Base DynamicSurvivalModel,
│                                #   ImageOnlyStudent, encoders, GatedFusion, Cox/DiscreteHazard heads)
├── train.py                     # Training loop, deploy-aware dropout, curriculum sampling
├── evaluate.py                  # Evaluation metrics (C-index, IPCW AUC, Brier) + bootstrap CI
├── predict.py                   # Inference API (SurvivalPredictor)
├── cv.py                        # 5-fold cross-validation pipeline
├── analysis.py                  # Benchmark (DeepSurv, RSF, ElasticNet, GBSA, MLP), modality ablation,
│                                #   clinical-staging + gene-signature baselines, pathway enrichment
├── explain.py                   # Integrated Gradients, DeepInsight→gene mapping, temporal attribution
├── risk.py                      # Risk stratification (logrank-optimal thresholds, Breslow estimators)
├── utils.py                     # Losses, Breslow/KM estimators, schedulers, IPCW metrics,
│                                #   bootstrap C-index / ΔC significance helpers
├── visualization.py             # Training curves, KM plots, gene importance, benchmark charts
├── main_pipeline.py             # CLI entry point (flags incl. --dynamic_baselines, --ph_test, --compute_ci)
│
├── staging.py            # NEW  ISS / R-ISS / R2-ISS + ISS+LDH clinical-staging predictors
├── baselines_dynamic.py  # NEW  Landmark Cox, Landmark RSF, Dynamic-DeepHit (same at-risk set + metric path)
├── diagnostics.py        # NEW  Schoenfeld residual PH tests + plots per landmark
├── revision_analyses.py  # NEW  Multi-seed repeat, hyperparameter sensitivity sweep, cross-fold calibration
├── signatures.py         # NEW  GEP70 / EMC-92 gene-signature scoring engine
├── signatures/           # NEW  gep70.csv, emc92.csv  (membership TEMPLATES — see note below)
└── scripts/              # NEW  build_cytogenetics.py (GDC MMRF-COMMPASS → cytogenetics.csv for R-ISS)

multi_mm_tutorial.ipynb              # Full pipeline tutorial (train → eval → distill → explain)
revision_experiments.ipynb           # NEW  All revision experiments (A1–A4, A3b/c/d, D1/D2, E, F)
external_validation_gse24080.ipynb   # External validation on GSE24080 (+ bootstrap CI, GEP70/EMC-92 cells)
build_cytogenetics_gdc.ipynb         # NEW  Build cytogenetics.csv from GDC to enable R-ISS / R2-ISS
REVISION_CHANGES.md                  # NEW  Full changelog mapping each reviewer point → code
README.md                            # This file
pyproject.toml                       # Packaging (declares the `mmrf` package)
```

> **Note on gene-signature templates.** `signatures/gep70.csv` and `signatures/emc92.csv` ship as *schema templates*, not full membership lists. The manuscript discusses GEP70/EMC-92 only as a feasibility argument (Supplementary Methods S1.6) and reports no signature scores, so no populated file is required to reproduce any reported number. To actually score these signatures, populate `gene,weight` from the primary sources (GEP70/UAMS-70: Shaughnessy 2007; EMC-92/SKY92: Kuiper 2012); the engine refuses to score a signature with fewer than 10 covered genes.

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
- Because the external cohort lacks longitudinal laboratory and treatment data, only this reduced-input student is externally validated; the full longitudinal multimodal model therefore remains externally unvalidated (stated in the manuscript).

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

The `full` extra installs `torch`, `scikit-survival`, and `lifelines` (needed for the Landmark baselines, IPCW metrics, and Schoenfeld tests). If `scikit-survival`/`lifelines` are absent, the affected analyses degrade gracefully with a message rather than crashing.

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
python -m mmrf.main_pipeline --train      --device cuda   # train (use --force_train to retrain)
python -m mmrf.main_pipeline --evaluate    --device cuda   # eval; add --compute_ci for bootstrap CIs
python -m mmrf.main_pipeline --benchmark   --device cuda   # DeepSurv, RSF, ElasticNet, GBSA, MLP + staging
python -m mmrf.main_pipeline --ablation    --device cuda   # modality ablation (main-text Table 3)
python -m mmrf.main_pipeline --dynamic_baselines --device cuda   # Landmark Cox / RSF / Dynamic-DeepHit
python -m mmrf.main_pipeline --ph_test     --device cuda   # Schoenfeld PH diagnostics
python -m mmrf.main_pipeline --explain     --device cuda --n_explain_samples 200
python -m mmrf.main_pipeline --pathway     --device cuda
python -m mmrf.main_pipeline --distill     --device cuda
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

result = train_dynamic_model(cfg)                                   # train
predictor = SurvivalPredictor.from_checkpoint(cfg, cfg.get_best_model_path())
results = predictor.predict_batch(val_loader)                       # predict
metrics = run_complete_evaluation(cfg, device='cuda')               # evaluate
cv_results = run_cv_pipeline(cfg, device='cuda', n_folds=5)          # cross-validation
```

## Reproducing the revision experiments

Open [`revision_experiments.ipynb`](revision_experiments.ipynb), edit the **Setup** cell (set `PKG_PARENT` to the folder that contains `mmrf/`, plus data paths and device), then run top to bottom. Each cell is cache-aware (re-run reads the cached CSV under `results/revision_cache/`) and writes one CSV per analysis. The Setup cell reproduces the trained-checkpoint config (`IMAGE_ENCODER='lightweight_cnn'`, `FUSION_TYPE='gated'`) — loading the checkpoint under `Config()` defaults raises a state-dict mismatch, so keep those flags.

| Notebook cell | Analysis | Reviewer | Manuscript output |
|---------------|----------|----------|-------------------|
| A1 | Bootstrap 95% CI (internal) | R1.2 / R2.3 | Supp. Table S1–S3 |
| A2 | Dynamic-survival baselines (Landmark Cox / RSF / Dynamic-DeepHit) | R2.1 | §3.5 |
| A3 | Benchmark + clinical staging (ISS) + gene-signature slots | R1.3 / R2.6 | Table 2, Supp. Table S4 |
| A3b | Significance: proposed vs ISS / Landmark (paired bootstrap ΔC + p) | R2.6 | §3.5 |
| A3c | ISS + continuous baseline LDH baseline vs proposed | R2.6 | Supp. Table S7 |
| A3d | Overall / averaged-landmark comparison (mean C-index improvement) | R1.3 / R2.6 | Supp. Table S8 |
| A4 | Schoenfeld PH diagnostics | R2.4 | Supp. Table S12 |
| D1 | Hyperparameter sensitivity sweep | R2.3 | Supp. Table S10 |
| D2 | Cross-fold calibration stability | R2.3 | Supp. Table S11 |
| E | Multi-seed 5-fold repeat | R3.1 | Supp. Table S9 |
| F | No-treatment-branch ablation (retrain without treatment, paired ΔC) | R1 / R2.5 | §3.6 |

Two reported results are produced by the other notebooks rather than the revision notebook: the **modality ablation** (main-text Table 3) comes from `--ablation` / `run_modality_ablation` in the main pipeline, and the **external benchmarks + GEP70/EMC-92 slots** (Supp. Tables S5–S6) come from `external_validation_gse24080.ipynb`. To enable **R-ISS / R2-ISS**, first run `build_cytogenetics_gdc.ipynb` to construct `cytogenetics.csv` from GDC MMRF-COMMPASS and set `cfg.CYTOGENETICS_PATH` / `cfg.LDH_ULN`; ISS and ISS+LDH work directly from the CoMMpass clinical extract without it.

## Data Directory Layout

```
mmrf_data/
├── train/
│   ├── train_images.npy              # DeepInsight gene expression images (N_train, 96, 96, 1)
│   └── train_image_patient_ids.npy
├── val/
│   ├── val_images.npy
│   └── val_image_patient_ids.npy
├── dynamic_18m/                      # Preprocessed landmark data (per time bin)
│   ├── train/
│   │   ├── patient_info.csv          # patient_id, os_days, os_status (+ iss_stage; ldh_baseline if available)
│   │   ├── lab_values.npy            # (N, T, 10) lab measurements
│   │   ├── lab_masks.npy             # (N, T, 10) observation masks
│   │   ├── drug_usage.npy            # (N, T, 3) drug exposure flags
│   │   └── drug_masks.npy            # (N, T, 3) drug observation masks
│   └── val/ ...
├── img_transformer.obj               # pyDeepInsight ImageTransformer (gene→pixel mapping)
└── gene_names.csv                    # Gene name mapping for explainability
```

## Output Directory Layout

```
outputs_dynamic_18m/
├── manifest.json / pipeline_summary.json
├── checkpoints/            best_model.pth, student_model.pth
├── norm/                   normalization_stats.pkl
├── risk/                   breslow_t6.pkl, breslow_t12.pkl, thresholds_*.json
├── results/
│   ├── predictions/ dynamic_eval/ km/ calibration/ ablation/ benchmark/
│   └── revision_cache/     cached CSVs for revision_experiments.ipynb (A1–F)
├── cv/                     per-fold models, metrics, splits
├── training_history/  explain/  benchmark_models/  pathway/
```

## Configuration

Key parameters used in the reported experiments:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SURVIVAL_HEAD_TYPE` | `'cox'` | Cox proportional hazards |
| `PRIMARY_LANDMARKS` | `[6, 12]` | Evaluation landmark time points (months) |
| `MAX_T_MONTHS` | `18` | Maximum prediction horizon |
| `IMAGE_ENCODER` | `'lightweight_cnn'` | 5-block CNN (~1M params) |
| `FUSION_TYPE` | `'gated'` | Missingness-aware gated fusion |
| `MODALITY_DROPOUT_MODE` | `'deploy_aware'` | Joint clinical dropout |
| `DEPLOY_SIMULATE_PROB` | `0.30` | Probability of dropping all clinical inputs |
| `AUX_IMAGE_LOSS_WEIGHT` | `0.15` | Auxiliary image survival head weight |
| `AUX_TABULAR_LOSS_WEIGHT` | `0.10` | Auxiliary tabular survival head weight |
| `BATCH_SIZE` | `48` | Training batch size |
| `GRAD_ACCUM_STEPS` | `4` | Gradient accumulation (effective batch = 192) |
| `LEARNING_RATE` | `1e-4` | Base learning rate (AdamW) |
| `EARLY_STOPPING.PATIENCE` | `80` | EMA-smoothed early stopping patience |
| `CV.N_FOLDS` | `5` | Stratified cross-validation folds |
| `LDH_ULN` | `280.0` | LDH upper limit of normal (staging helper; R-ISS/R2-ISS) |

## External Validation

`external_validation_gse24080.ipynb` validates the distilled student on the independent **GSE24080 (UAMS-565)** cohort (N=507):
- Student receives DeepInsight images reconstructed from GSE24080 expression + 5 summary clinical features (HGB, CREAT, ALB, LDH, B2M).
- Benchmark baselines (DeepSurv, MLP, RSF, GBSA) and GEP70/EMC-92 signature slots are evaluated for comparison, with bootstrap 95% CIs.
- Multi-landmark evaluation shows consistent discrimination across t = 1, 3, 6, 9, 12 months.

## Dependencies

Core: `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`

Optional (full pipeline / revision analyses):
- `lifelines` — Kaplan-Meier, logrank tests, **Schoenfeld PH tests**, **Landmark Cox**
- `scikit-survival` (sksurv) — **Random Survival Forest**, IPCW metrics
- `pyDeepInsight` — gene expression → image transformation and reverse mapping
- `gseapy` — pathway enrichment (ORA against MSigDB)
- `timm` — extended image backbone registry

## Citation

If you use this code, please cite the associated manuscript (Briefings in Bioinformatics, BIB-26-0891).
