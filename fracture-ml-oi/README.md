# Fracture Identification in Older Japanese Adults

Analysis and figure-generation code evaluating the incremental discriminative value of health checkup measures, comorbidities, and medications for identifying recorded fractures in older adults in Japan (*N* = 665,904).

> **Data Availability & Privacy Notice:** Individual-level administrative claims and health checkup records from the DeSC database cannot be shared publicly. This repository contains code and documentation only (no raw data, patient identifiers, or local file paths).

## Repository Structure

| File | Description |
| --- | --- |
| `preprocessing.py` | Core Step 0–6 data cleaning, date parsing, latest-value checkup aggregation, and binary coding helpers (full-scale cohort extraction was executed in DuckDB) |
| `labels.py` | Canonical code-to-label dictionary for all 77 predictors and the 8 nested model sets (`Ref`, `A`–`G`) |
| `analysis.py` | Stratified split, `LR` / `RF` / `XGB` estimators, 5-fold CV, paired DeLong tests (`G−E`, `G−D`, `G−F`), sex × age strata, test-set SHAP attribution, and DirectLiNGAM resampling stability |
| `figures.py` | Publication-ready vector figures (`pdf.fonttype = 42`): **Fig. 1** cohort flowchart, **Fig. 2** combined 1×3 ROC curves (**a**) + ΔAUROC forest plot (**b**), and **Fig. 3** SHAP plots (models B, C, G) |
| `run.py` | Command-line entrypoint running the full pipeline (or `--flowchart-only`) |
| `test_analysis.py` | Unit tests requiring no individual-level data |

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m unittest -v

# Generate Fig. 1 flowchart without private data
python run.py --flowchart-only --out results_fig1

# Run full pipeline (in an authorised environment outside the repository)
python run.py --data ../private/input --out ../private/results
```

## Input Format (Private, Not Included)

UTF-8 CSVs with one row per participant keyed by string `kojin_id`:
* `checkups.csv`: `age`, `sex_code` (0 = women, 1 = men), `bmi`, `kitsuen_code`, `inshu_code`, `hokou_sokudo_code`, `suimin_code`, `fracture`
* `diagnoses.csv`: 52 binary comorbidity indicators (`DX` in `labels.py`)
* `medications.csv`: 16 binary ATC classes, `polypharmacy`, and `FRIDs` (`MED` in `labels.py`)
