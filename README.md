# MM Survival - Multi-Modal Survival Analysis

Multi-modal deep learning for survival prediction using MMRF CoMMpass data.

## Structure

```
pipeline_scripts/
├── config.py            # Configuration (instance-based for proper deepcopy)
├── dataset.py           # Data loading with improved binary label logic
├── model.py             # Multi-modal model (fixed syntax errors)
├── train.py             # Training pipeline
├── evaluate.py          # Evaluation pipeline
├── utils.py             # Loss, metrics, RiskScoreCalculator, ModalityDropout
├── visualization.py     # Plotting
├── ablation.py          # Ablation study
├── benchmark.py         # Traditional baselines
├── explain.py           # Explainability
└── pathway_analysis.py  # Pathway analysis of extracted genes
pipeline_example.ipynb   # Tutorial file
```

## Key Design Decisions

### Time/Event Consistency
- Training Cox loss: `(os_days, os_status)` - both admin-censored
- Evaluation metrics: `(os_days_raw, os_status_raw)` - both raw
- Never mix raw time with censored status

### Risk Score Interpretation
Model outputs raw `cox_hazard`. Risk scores computed via `RiskScoreCalculator`:

```python
# Breslow mode: risk = 1 - S(t*) = P(event by t*)
calculator = RiskScoreCalculator(mode='breslow', eval_time=730)
calculator.fit(train_hazards, train_times, train_events)
risk_scores = calculator.transform(val_hazards)
# risk=0.5 means "50% probability of event by 730 days"

# Median mode: risk = sigmoid(lp - median)
calculator = RiskScoreCalculator(mode='median_centered')
# risk=0.5 means "at median risk of training population"
```


## Usage

```bash
python train.py      # Train model
python evaluate.py   # Evaluate
python ablation.py   # Ablation study
python benchmark.py  # Traditional baselines
python explain.py    # Explainability
```

## Configuration

```python
USE_IMAGE = True
USE_CLINICAL = True
USE_LABS = True

OBS_WINDOW_DAYS = 365      # Input feature window
ADMIN_CENSOR_DAYS = 3650   # Output censoring
BINARY_TIME_HORIZON = 730  # Risk evaluation time
```

## Requirements

```
torch>=1.9.0
numpy, pandas, scikit-learn
lifelines, scikit-survival, pycox
matplotlib, seaborn, tqdm
```
