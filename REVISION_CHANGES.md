# Revision changes

All experiments requested by the three reviewers (round 1), implemented additively
on top of the existing pipeline. Primary execution path is the notebooks below;
every analysis is also importable from `mmrf.*` for use in any notebook.


## What was added (by reviewer point)

| Reviewer point | Change | Where |
|---|---|---|
| R1/R2#1 dynamic baselines | Landmark Cox, Landmark RSF, Dynamic-DeepHit (same at-risk set + metric path) | `baselines_dynamic.py`; `revision_experiments.ipynb` A2 |
| R1/R2#6 ISS / R-ISS / R2-ISS | clinical staging as explicit baseline predictors | `staging.py`, `analysis.py`; A3 |
| R1#3 GEP70 / EMC-92 | gene-expression signature baselines (internal + external) | `signatures.py` (+ `signatures/*.csv`); A3 and external notebook |
| R2#3 / R1#2 uncertainty | bootstrap 95% CI for C-index and IPCW-AUC | `utils.py`, `evaluate.py`; A1 |
| R2#3 sensitivity | hyperparameter sensitivity sweep | `revision_analyses.py`; D1 |
| R2#3 calibration | per-fold calibration MAE, mean ± SD across folds | `revision_analyses.py`; D2 |
| R2#4 PH assumption | Schoenfeld residual tests + plots per landmark | `diagnostics.py`; A4 |
| R3#1 repeated runs | multi-seed CV repeat, run-to-run stability | `revision_analyses.py`; E |
| R2#2, R2#5, R1#4, R3#2 | manuscript-text changes (see response letter) | — |

## New / changed files

New: `staging.py`, `diagnostics.py`, `baselines_dynamic.py`, `signatures.py`,
`signatures/gep70.csv`, `signatures/emc92.csv`, `revision_analyses.py`,
`scripts/build_cytogenetics.py`, `scripts/__init__.py`,
`revision_experiments.ipynb`, `build_cytogenetics_gdc.ipynb`, `REVISION_CHANGES.md`.

Changed: `config.py` (new config flags; path construction de-duplicated into
`_derive_secondary_paths`), `preprocess.py` (carry `iss_stage`), `utils.py`
(bootstrap functions), `evaluate.py` (bootstrap CI revived), `analysis.py`
(staging + signatures in benchmark; `extract_batch_with_ids`), `main_pipeline.py`
(CLI flags `--dynamic_baselines`, `--ph_test`, `--compute_ci`),
`external_validation_gse24080.ipynb` (CI + signatures cells).

## GEP70 / EMC-92 signatures — verification required

`signatures/gep70.csv` and `signatures/emc92.csv` are TEMPLATES. Populate the full
membership/weights from the primary sources before use:
- GEP70 (UAMS-70): Shaughnessy 2007 Blood; Decaux 2008 JCO.
- EMC-92 (SKY92): Kuiper 2012 Leukemia.
Schema: `gene,weight` (+1/-1 for GEP70 up/down; published coefficient for EMC-92).
The engine reports gene coverage and refuses to score a signature with < 10 genes.

## Enabling R-ISS / R2-ISS (cytogenetics from GDC)

ISS works out of the box (read from `diagnoses.iss_stage`). R-ISS / R2-ISS need
high-risk cytogenetics. From https://portal.gdc.cancer.gov/projects/MMRF-COMMPASS:
- Copy Number Variation -> Gene Level Copy Number (open): TP53 -> del(17p),
  CKS1B -> gain(1q).
- Structural Variant -> Structural Rearrangement / Transcript Fusion: t(4;14)
  [FGFR3/NSD2], t(14;16) [MAF]. May be controlled-access; otherwise use expression
  surrogates and label them as such.
Then run `build_cytogenetics_gdc.ipynb` (or `python -m scripts.build_cytogenetics
--gdc-cnv ... [--gdc-sv ...]`), set `cfg.CYTOGENETICS_PATH` and `cfg.LDH_ULN`.
del(17p) is the 17p13 deletion (copy number), NOT a TP53 point mutation — use the
CNV/SV files, not the MAF.


## IMPORTANT: notebook config must match the trained checkpoint

`revision_experiments.ipynb` loads the teacher checkpoint you trained. Its Setup
cell reproduces the training config from `mmrf_tutorial.ipynb` — in particular
`IMAGE_ENCODER='lightweight_cnn'` and `FUSION_TYPE='gated'`. Loading the checkpoint
under `Config()` defaults (ResNet / non-gated fusion) raises a state_dict size
mismatch. If you retrain with different architecture flags, update the Setup cell
to match.
