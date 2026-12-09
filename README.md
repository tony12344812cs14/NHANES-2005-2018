# NHANES depression features, 2005–2018

Builds one person-level feature table for predicting depression (PHQ-9 ≥ 10) from seven NHANES
cycles, 2005–06 to 2017–18, with every feature defined the same way in every cycle.

NHANES renames variables, changes answer codes and reorders questions between cycles. Pooled
naively, a model can learn *which survey year* a row came from instead of anything about the
person. This pipeline checks each feature across cycles against the CDC codebooks and the data,
merges what is the same, recodes what changed, and drops what cannot be aligned.

**Output:** 33,498 adults × 317 features, no feature above 20% missing in any cycle.

**Project notes:** [Notion page](https://app.notion.com/p/NHANES-2005-2018-407d07eb533181eeb0c0cb18503ffc18)

## Quick start

Needs Python 3.10–3.13 (check with `python3 --version`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_pipeline.sh          # downloads ~0.6 GB from CDC, then builds everything (~10 min after the download)
```

If your `python3` is older, conda can provide one:
`conda create -n nhanes python=3.12 && conda activate nhanes`, then the last two lines above.

Everything is public: the script downloads the NHANES files from the CDC website, so no data
are stored in this repository. The external-data notebooks (`data_analysis/03`, modeling steps
10–11) also need KNHANES 2014 and 2016, which require a free registration at
https://knhanes.kdca.go.kr: put `hn14_all.sas7bdat` and `hn16_all.sas7bdat` in one folder and set
`KNHANES_DATA` to it. Set `NHANES_DATA` and `NHANES_WORK` to put data and outputs
somewhere other than `./data` and `./outputs`; set `THREADS` to change the CPU threads (default 4).
If the data are already downloaded, `./run_pipeline.sh --skip-download`.

## What you get (`outputs/features/`)

| File | Contents |
|---|---|
| `features_2005_2018.csv.gz` | `SEQN`, `cycle`, survey design and weights (`SDMVPSU`, `SDMVSTRA`, `WTINT2YR`, `WTMEC2YR`), targets `PHQ9` and `depression`, then the 317 features |
| `feature_dictionary.csv` | one row per feature: how it was built, source variables, rule, type, missing rate overall and per cycle |
| `subsample_labs_2005_2018.csv.gz` | labs measured on a random subsample only (fasting glucose, lipids, PFAS, PFOA / PFOS totals); join on `SEQN` |
| `build_report.txt` | per-cycle checks of every converted feature |

**Population:** age ≥ 20, not pregnant, all nine PHQ-9 items answered.

**Encoding** of every feature:

| Value | Meaning |
|---|---|
| the answer, or a logically certain 0 | e.g. a never-smoker smokes 0 cigarettes a day; an unticked checkbox is 0 |
| `-1` | not applicable: the questionnaire does not ask this age or sex (e.g. drug use above 59, reproductive history for men) |
| empty | truly missing: eligible but not answered, refused or don't know (codes taken from the CDC codebooks) |

Tree models can use the table as it is. For linear models, one-hot the categorical features
(`type` in the dictionary) and split numeric features with `-1` into the value and an indicator.

## Pipeline

Every step is a notebook, saved with its tables and figures so it can be read on GitHub without
running anything. `run_pipeline.sh` executes them in order, in place (`jupyter execute --inplace`);
each writes to `outputs/`. To run one by hand, open it and Run All (from the repository root or
its own folder, with the same `NHANES_DATA` / `NHANES_WORK`).

| Step | Does |
|---|---|
| `nhanes/download.py` | downloads the 322 data files and the Multum drug-category file |
| `pipeline/labels.ipynb` | reads every variable label from the file headers |
| `pipeline/step1_nonfeature.ipynb` | drops ids, weights, design variables, lab comment codes, unit duplicates, process variables |
| `pipeline/step2_leakage.ipynb` | drops the PHQ-9 items and concurrent mental-health measures |
| `pipeline/step3_cycle_overlap.ipynb` | which features exist in all seven cycles |
| `pipeline/step4_rename.ipynb` | merges variables that were only renamed (checked against the codebooks) |
| `pipeline/step5_missing.ipynb` | missing rates in the population, per cycle |
| `pipeline/step6_gates.ipynb` | finds the gate question of each skip-pattern follow-up from the data |
| `pipeline/fetch_codebooks.ipynb` | downloads the CDC codebooks and extracts each variable's code table |
| `pipeline/build_features.ipynb` | builds the table: skip patterns, checkboxes, derived and recoded features, diet days, missing threshold. With `NHANES_COHORT=pregnant` it builds the same columns for pregnant women into `features_pregnant/` (for `modeling/step14`), and with `NHANES_COHORT=post2021` for the 2021–2023 cycle into `features_post2021/` (for `modeling/step17`); the main outputs are not touched |

Code used by more than one notebook lives in `nhanes/`:

| Module | Contents |
|---|---|
| `paths.py`, `io.py`, `download.py` | where data and outputs live, reading NHANES files, the download |
| `cohort.py` | the analysis population and cycle names; `population(cycle, pregnant=True)` gives the pregnant women it leaves out |
| `harmonize.py` | items recoded across cycles, prescription counts, PFOA / PFOS totals, lab calibrations |
| `loco.py` | leave-one-cycle-out design matrix, elastic net, XGBoost, CatBoost, tuning, metrics; optional extra training rows from another survey (`extra_train`) |
| `knhanes.py` | KNHANES 2014 / 2016 in the NHANES feature definitions (needs the KNHANES files in `KNHANES_DATA`) |
| `paper1.py`, `vae.py` | the 86 variables of Dang et al. (2024) and the denoising VAE (modeling steps 3–8) |
| `plots.py` | result figures of the modeling notebooks |

## Modeling (`modeling/`)

The main method is the **TabPFN-EN Rank Ensemble**, which averages the within-fold ranks of
TabPFN-3.5 Regressor and Elastic Net. Across seven held-out NHANES cycles
with 317 features, TabPFN-EN reaches mean AUROC **0.87791**, weighted AUROC **0.88172**, and trapezoidal
AUPRC **0.49139**. [Step 31 presents the main results and all TabPFN-EN analyses.](modeling/results/step31_e2_analyses/README.md)

One notebook per step, results and figures saved; the record of every step (in Chinese) is
`modeling/README.md`. Each notebook has `RUN = False` at the top: it then only reads the saved
results in `$NHANES_WORK/modeling/` and draws them. `RUN = True` retrains (hours for most steps;
`QUICK = True` runs one fold to check the setup). Retraining needs more packages than the
pipeline: catboost, torch, `tabm==0.0.3`, `rtdl_num_embeddings==0.0.12`; step 8b needs
`modeling/requirements-foundation.txt`.

`modeling/step0_cycle_check.ipynb` is a check to run before modelling: it measures how well the
features alone can tell the cycles apart, to find differences between cycles that are left.

Steps 9–12 are about external data (KNHANES, Korea; see `docs/external_data.md`): step 9 keeps only
the features KNHANES also has, step 10 trains on NHANES and tests on KNHANES, step 11 adds KNHANES to
the training data, and step 12 calibrates the scores (the models use class weights, so their raw output
is a ranking score, not a probability) and checks the calibration on KNHANES. Steps 10, 11 and 18 need the
KNHANES files (see below); step 12 only reads the saved predictions of steps 9 and 10. Step 13 is a
learning curve on NHANES alone (training on 10–100% of the training people), to see whether more
people of any kind could still raise the LOCO AUROC. Step 18 trains a model on KNHANES alone and adds its
predicted risk for each NHANES person as an extra feature (stacking); like step 11, it does not raise
the NHANES LOCO AUROC.

Step 14 looks at one specific group, pregnant women (left out of the analysis population): the general
model against a model trained on pregnant women only, both leave-one-cycle-out. Step 15 retrains the
pregnant-only model on the top 3–50 features to see whether feature selection closes the gap.
[Step 31 evaluates TabPFN-EN on the same pregnancy cohort.](modeling/results/step31_e2_analyses/README.md#懷孕者次群體分析)

Step 16 repeats step 8 (TabPFN / TabICL, classifier and regressor) on the cohorts and variables of the
other four papers: Chen et al. 2025 (adults living alone), Jin et al. 2025 (serum PFAS), ShangGuan et al.
2026 (physically inactive adults) and, added 11/17, Price et al. 2024 (wearable movement data). `step16_export_bundles.ipynb` writes the bundles with conventional
baselines; `step16_foundation_models.ipynb` runs on a GPU machine from the bundles alone. TabPFN is about 0.01
AUROC above the best conventional baseline in each of them.

Step 17 tests the model on NHANES August 2021 – August 2023, the first cycle after the pandemic pause
(`_L` files, added to `nhanes/download.py`; `NHANES_COHORT=post2021` builds its feature table), with the
208 features that cycle still has.

### Class imbalance across seven NHANES cycles

All settings use the same 317 features and seven leave-one-cycle-out tests. The TabPFN branch uses
the same predictions throughout. The resampling variants use unweighted Elastic Net. The AUROC
intervals use paired PSU bootstrap resampling with Bonferroni correction across the four comparisons.

| Elastic Net setting | AUROC | Weighted AUROC | Trapezoidal AUPRC | ΔAUROC vs. class weighting (95% CI) | ΔAUPRC | AUROC gains |
|---|---:|---:|---:|---:|---:|---:|
| Balanced class weights | 0.877907 | 0.881717 | 0.491386 | — | — | — |
| Unweighted | 0.876504 | 0.880032 | 0.489389 | −0.001403 [−0.002574, −0.000340] | −0.001997 | 0/7 |
| Random undersampling to 25% positive | 0.875218 | 0.878927 | 0.485204 | −0.002689 [−0.004062, −0.001393] | −0.006182 | 0/7 |
| Random oversampling to 25% positive | 0.877931 | 0.881568 | 0.491882 | +0.000023 [−0.000492, +0.000513] | +0.000496 | 5/7 |
| SMOTE to 25% positive | 0.877101 | 0.881044 | 0.491211 | −0.000807 [−0.001676, +0.000050] | −0.000175 | 1/7 |

[Machine-readable summary](modeling/results/step31_e2_analyses/imbalance_summary.csv) · [Paired results by cycle](modeling/results/step31_e2_analyses/imbalance_folds.csv)

## Data analysis (`data_analysis/`)

Descriptive notebooks, saved with their figures so they can be read on GitHub without running
anything. To rerun, set `NHANES_DATA` / `NHANES_WORK` as for the pipeline (03 also needs the KNHANES files, see `nhanes/knhanes.py`), then Run All; tables
and PNGs go to `$NHANES_WORK/data_analysis/`.

| Notebook | Contents |
|---|---|
| `01_cohort_and_class_distribution.ipynb` | cohort selection per cycle from the raw DEMO / DPQ files (checked against the feature table), class balance overall and per cycle |
| `02_feature_eda.ipynb` | feature types, missing and not-applicable rates per cycle, cross-cycle distributions, feature–target rates, correlations |
| `03_knhanes_vs_nhanes.ipynb` | KNHANES 2014 / 2016 (Korea) against NHANES: outcome, distribution of each shared feature, how well the two can be told apart, and whether each feature relates to depression the same way |

## Decisions

Every decision, with the evidence behind it, is in `docs/` (in Chinese):

- `docs/skip_pattern_plan.txt`: skip patterns, gates checked per cycle, encoding, missing threshold,
  diet days, medications.
- `docs/pending_features.txt`: variables renamed between cycles that are not pure renames, and
  how each was recoded or why it was dropped.
- `docs/external_data.md`: external validation, which datasets were considered (KNHANES, NHIS),
  and which features have a counterpart in each.

A few that matter when you use the table:

- **Sleep hours:** from 2015 the question asks about weekdays and the mean is about one hour higher;
  `sleep_hours` is kept as measured and the change is noted in the dictionary.
- **Lab instrument changes:** 2005–06 serum creatinine and the 2017–18 biochemistry panel are put on one
  scale with the CDC calibration equations. Analytes without a CDC equation are left as measured.
- **Medications:** `rx_count` leaves out antidepressants, antipsychotics and anxiolytics / sedatives /
  hypnotics, since they mean the outcome is already being treated.
- **Questions whose threshold changed:** `binge_freq` and `heavy_drinking_ever` use 5+ drinks before
  2011 and 4+ for women from 2011; `military_service` asks about active duty only from 2011.
- **2017–March 2020 (pre-pandemic) files** are downloaded for the cross-cycle comparison but not used
  in the table: they renumber participants and include the 2017–18 sample.

## Data source

National Center for Health Statistics, National Health and Nutrition Examination Survey,
2005–2018, https://wwwn.cdc.gov/nchs/nhanes/. Drug categories: NHANES RXQ_DRUG (Multum Lexicon).
External data: Korea Disease Control and Prevention Agency, Korea National Health and Nutrition
Examination Survey (KNHANES), 2014 and 2016, https://knhanes.kdca.go.kr.
