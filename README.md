# WearRecover

WearRecover predicts the distribution of a participant's weekly mean daily steps and peak 30-min cadence from the
observed part of an incomplete accelerometer week, and calibrates it into the probability that the estimate lies
within a chosen tolerance of the complete-week value. Selecting participants by this calibrated reliability targets
a stated error rate among retained participants; drawing from the calibrated distribution gives
multiple imputations for population estimates.

The code reproduces all analyses of the accompanying article with public data from the US National Health and
Nutrition Examination Survey (NHANES): minute-level step counts for 2011–2014 (PhysioNet) and hip accelerometer
data for 2005–2006 (CDC NCHS). Sources are listed in `metadata/data_sources.tsv`.

## Installation

```bash
conda env create -f environment.yml
conda activate wearrecover
```

A CUDA GPU is recommended for training (about 30 min per model); everything else runs on CPU.

## Running

```bash
bash run_all.sh            # download, build, train, evaluate, figures; skips stages already completed
bash run_all.sh --force    # rerun everything
```

All parameters are in `config/run.yaml`. Stages are in `scripts/stages/` (numbered in run order), shared code in
`scripts/lib/` (the WearRecover model is `scripts/lib/wr_model.py`, calibration and selection
`scripts/lib/conformal.py` and `scripts/lib/evalrel.py`, survey estimation `scripts/lib/survey.py`), and figure
scripts in `scripts/figures/`, which read only the result tables (Figure 1 is rendered from the vector source in
`figures/fig1_source/` with `rsvg-convert`). Each stage writes its tables to `results/<stage>/`
with a record of inputs, outputs and the random seed.

| Stage | Content |
|---|---|
| 00–01 | Download and minute-level arrays of the analysis week |
| 02 | Exclusion by wear-time rules (survey-weighted) |
| 03–04c | Complete-wear reference participants, splits, weights and missingness patterns |
| 05–06 | Error of conventional estimators by missingness structure |
| 07–09b | Training, prediction, calibration and selection; repeated calibration divisions and comparison at equal error |
| 10–11 | National estimates in real data and in the semi-synthetic population |
| 12–13 | Transfer to hip-worn devices (NHANES 2005–2006) |
| 14 | Alternative step and wear definitions |
| 15 | Summary tables |
| 16–17 | Comparison with general-purpose deep imputation models (SAITS, CSDI) |
| 18 | What the reliability score responds to: Tree SHAP, equal-wear comparison, hour occlusion, whom it retains |

## Licence

MIT
