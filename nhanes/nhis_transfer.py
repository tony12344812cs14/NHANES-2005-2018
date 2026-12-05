"""Test whether an NHIS PHQ-8 score improves NHANES PHQ-9 LOCO (step 24)."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import special
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from nhanes.harmonize import PER_YEAR, to_alq121
from nhanes.knhanes_transfer import FRACTIONS, SOURCE_C, TARGET_CS, fit_centered_logreg
from nhanes.loco import FEAT, NOT_FEATURES, SEED, logreg_matrix, metrics
from nhanes.paths import DATA, RESULTS, THREADS


KEEP_1_2 = {
    "RIAGENDR": "SEX_A",
    "DMDCITZN": "CITZNSTP_A",
    "HUQ071": "HOSPONGT_A",
    "HIQ011": "HICOV_A",
    "MCQ010": "ASEV_A",
    "MCQ160A": "ARTHEV_A",
    "MCQ160C": "CHDEV_A",
    "MCQ160D": "ANGEV_A",
    "MCQ160E": "MIEV_A",
    "MCQ160F": "STREV_A",
    "MCQ220": "CANEV_A",
    "PFQ049": "SOCWRKLIM_A",
    "PFQ054": "EQUIP_A",
}

BINARY = {
    "born_us": "NATUSBORN_A",
    "military_service": "AFVET_A",
    "HIQ031A": "HIKIND01_A",
    "HIQ031B": "HIKIND02_A",
    "HIQ031C": "HIKIND03_A",
    "HIQ031D": "HIKIND04_A",
    "HIQ031F": "HIKIND06_A",
    "HIQ031H": "HIKIND08_A",
    "HIQ031I": "HIKIND09_A",
    "htn_dx": "HYPEV_A",
    "chol_dx": "CHLEV_A",
    "OCD150": "EMPLASTWK_A",
}
MAX_ITER = 3000


def load_adults(archive):
    """Read the eligible CDC 2022 Sample Adult records and PHQ-8 labels."""
    with ZipFile(archive) as zip_file, zip_file.open("adult22.csv") as csv:
        raw = pd.read_csv(csv, low_memory=False)
    items = [f"PHQ8{i}_A" for i in range(1, 9)]
    eligible = (raw.AGEP_A.between(20, 85) & raw.PREGNOW_A.ne(1)
                & raw[items].isin([1, 2, 3, 4]).all(axis=1))
    d = raw.loc[eligible].reset_index(drop=True)
    phq8 = d[items].sub(1).sum(axis=1)
    return d, phq8.ge(10).astype(int)


def source_features(d):
    """Recode the 44 items shared by NHIS and NHANES."""
    out = {name: d[column].where(d[column].isin([1, 2])) for name, column in KEEP_1_2.items()}
    out.update({name: d[column].map({1: 1, 2: 0}) for name, column in BINARY.items()})
    out["RIDAGEYR"] = d.AGEP_A.clip(upper=80)
    out["RIDRETH1"] = d.HISPALLP_A.map({2: 3, 3: 4, 4: 5, 5: 5, 6: 5, 7: 5}).where(
        d.HISPALLP_A.ne(1), d.HISDETP_A.map({1: 1, 2: 2}),
    )
    out["DMDEDUC2"] = d.EDUCP_A.map({0: 1, 1: 1, 2: 1, 3: 3, 4: 3, 5: 4, 6: 4, 7: 4, 8: 5, 9: 5, 10: 5})
    out["DMDMARTL"] = d.MARSTAT_A.map({1: 1, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6})
    out["INDFMPIR"] = d.POVRATTC_A.where(d.POVRATTC_A.between(0, 11)).clip(upper=5)
    out["HSD010"] = d.PHSTAT_A.where(d.PHSTAT_A.between(1, 5))
    out["HUQ030"] = d.USUALPL_A.where(d.USUALPL_A.between(1, 3))
    out["htn_med"] = d.HYPMED_A.map({1: 1, 2: 0}).mask(d.HYPEV_A.eq(2), 0)
    out["chol_med"] = d.CHLMED_A.map({1: 1, 2: 0}).mask(d.CHLEV_A.eq(2), 0)
    out["diabetes_status"] = d.DIBEV_A.map({1: 2, 2: 0}).mask(d.PREDIB_A.eq(1) & d.DIBEV_A.eq(2), 1)
    out["asthma_current"] = d.ASTILL_A.map({1: 1, 2: 0}).mask(d.ASEV_A.eq(2), 0)
    out["PFQ057"] = d.COGMEMDFF_A.map({1: 2, 2: 1, 3: 1, 4: 1})
    out["smoking_status"] = d.SMKCIGST_A.map({1: 2, 2: 2, 3: 1, 4: 0})
    out["sleep_hours"] = d.SLPHOURS_A.where(d.SLPHOURS_A.between(1, 24)).clip(upper=12)
    annual_days = d.DRK12MN_A.where(d.DRK12MN_A.between(0, 365)) * d.DRK12MTP_A.map(PER_YEAR)
    annual_days = annual_days.mask(d.DRK12MN_A.eq(0) | d.DRKLIFE_A.eq(2), 0).clip(upper=365)
    out["alcohol_freq"] = to_alq121(annual_days)
    out["drinks_per_day"] = (
        d.DRKAVG12M_A.where(d.DRKAVG12M_A.between(1, 95)).clip(upper=15).mask(annual_days.eq(0), 0)
    )
    out["HOQ065"] = d.HOUTENURE_A.where(d.HOUTENURE_A.between(1, 3))
    out["WHD010"] = d.HEIGHTTC_A.where(d.HEIGHTTC_A.between(59, 76))
    out["WHD020"] = d.WEIGHTLBTC_A.where(d.WEIGHTLBTC_A.between(100, 299))
    return pd.DataFrame(out)


def load_source(archive):
    d, labels = load_adults(archive)
    return source_features(d), labels


def shared_target(target, names):
    """Recode overlaps for scoring while leaving the full NHANES input intact."""
    aligned = target[names].copy()
    aligned["RIDAGEYR"] = aligned.RIDAGEYR.clip(upper=80)
    aligned["DMDEDUC2"] = aligned.DMDEDUC2.replace({2: 1})
    aligned["OCD150"] = aligned.OCD150.map({1: 1, 2: 0, 3: 0, 4: 0})
    men = target.RIAGENDR.eq(1)
    height_in_range = np.where(men, aligned.WHD010.between(63, 76), aligned.WHD010.between(59, 70))
    weight_in_range = np.where(men, aligned.WHD020.between(126, 299), aligned.WHD020.between(100, 274))
    # NHIS suppresses both measurements if either falls outside its public-use range.
    suppress = (aligned.WHD010.notna() & ~height_in_range) | (aligned.WHD020.notna() & ~weight_in_range)
    aligned.loc[suppress, ["WHD010", "WHD020"]] = np.nan
    return aligned


def source_score(source, labels, aligned, dictionary):
    """Only NHIS learns the survey feature encoding, coefficients, and intercept."""
    a, b = logreg_matrix(source, aligned, dictionary)
    beta, intercept = fit_centered_logreg(a, labels, np.zeros(a.shape[1]), SOURCE_C, max_iter=MAX_ITER)
    return b @ beta + intercept


def designs(train, test, predictors, dictionary):
    """Add exactly one predictor, scaling its logit from the NHANES training fold."""
    x_train, x_test = logreg_matrix(train[predictors], test[predictors], dictionary)
    mean = train.nhis_score.mean()
    scale = train.nhis_score.std(ddof=0) or 1.0
    return {
        "nhanes_only": (x_train, x_test),
        "with_nhis_score": (
            np.column_stack([x_train, (train.nhis_score - mean) / scale]),
            np.column_stack([x_test, (test.nhis_score - mean) / scale]),
        ),
    }


def model_score(x_train, x_test, labels, c):
    coefficients, intercept = fit_centered_logreg(
        x_train, labels, np.zeros(x_train.shape[1]), c, max_iter=MAX_ITER,
    )
    return special.expit(x_test @ coefficients + intercept), coefficients[-1]


def evaluate_cycle(target, predictor_sets, dictionary, cycle, fraction, seed, quick):
    train = target[target.cycle != cycle]
    test = target[target.cycle == cycle]
    if fraction < 1:
        train = train.groupby(["cycle", "depression"], group_keys=False).sample(frac=fraction, random_state=seed)
    validation_cycles = sorted(train.cycle.unique())
    if quick:
        validation_cycles = validation_cycles[:1]

    rows = []
    with threadpool_limits(limits=1):
        for feature_set, predictors in predictor_sets.items():
            # Step 1 selected C=0.01 for every full-data outer fold.
            candidates = (0.01,) if fraction == 1 and feature_set == "full" else TARGET_CS
            aucs = {}
            if len(candidates) > 1:
                for validation_cycle in validation_cycles:
                    tr = train[train.cycle != validation_cycle]
                    va = train[train.cycle == validation_cycle]
                    for model, (a, b) in designs(tr, va, predictors, dictionary).items():
                        for c in candidates:
                            probabilities, _ = model_score(a, b, tr.depression, c)
                            aucs.setdefault((model, c), []).append(roc_auc_score(va.depression, probabilities))

            for model, (a, b) in designs(train, test, predictors, dictionary).items():
                c = max(candidates, key=lambda value: np.mean(aucs[model, value])) if aucs else candidates[0]
                probabilities, last_coef = model_score(a, b, train.depression, c)
                rows.append({
                    "feature_set": feature_set, "fraction": fraction, "test_cycle": cycle, "seed": seed,
                    "model": model, "C": c, "n_train": len(train), "n_train_positive": train.depression.sum(),
                    "inner_auroc": np.mean(aucs.get((model, c), [np.nan])),
                    "nhis_score_coef": last_coef if model == "with_nhis_score" else np.nan,
                    **metrics(test.depression, probabilities, test.WTMEC2YR),
                })
    print(f"{cycle} | {fraction:.0%} labels | seed {seed} complete", flush=True)
    return rows


def run(target, source, labels, dictionary, out, fractions, quick):
    full = [name for name in target if name not in NOT_FEATURES]
    aligned = shared_target(target, source.columns.to_list())
    with threadpool_limits(limits=1):
        target = target.assign(nhis_score=source_score(source, labels, aligned, dictionary))
    # Keep separate columns so full NHANES retains its original feature definitions.
    shared = aligned.add_prefix("shared_")
    dictionary = {**dictionary, **{f"shared_{name}": dictionary[name] for name in aligned}}
    target = target.join(shared)
    predictor_sets = {"full": full, "shared": shared.columns.to_list()}
    cycles = sorted(target.cycle.unique())
    print(f"NHIS 2022: {len(source):,} eligible adults, {labels.sum():,} PHQ-8 positives, "
          f"{source.shape[1]} shared predictors", flush=True)
    print(f"NHANES: {len(target):,} adults, {target.depression.sum():,} PHQ-9 positives, "
          f"{len(full)} full predictors in {len(cycles)} cycles", flush=True)
    jobs = (
        delayed(evaluate_cycle)(target, predictor_sets, dictionary, cycle, fraction, seed, quick)
        for fraction in fractions
        for cycle in (cycles[:1] if quick else cycles)
        for seed in ((SEED,) if quick or fraction == 1.0 else range(SEED, SEED + 3))
    )
    records = Parallel(n_jobs=1 if quick else THREADS)(jobs)
    scores = pd.DataFrame([row for fold in records for row in fold])
    keys = ["feature_set", "fraction", "test_cycle"]
    means = scores.groupby(keys + ["model"])[["auroc", "auroc_weighted", "auprc", "brier"]].mean()
    deltas = means.xs("with_nhis_score", level="model") - means.xs("nhanes_only", level="model")
    summary = means.groupby(level=["feature_set", "fraction", "model"]).mean()
    transfer_only = pd.DataFrame([
        {"test_cycle": cycle, **metrics(test.depression, special.expit(test.nhis_score), test.WTMEC2YR)}
        for cycle, test in target.groupby("cycle")
    ])
    coverage = pd.DataFrame({
        "nhis_missing": source.isna().mean(), "nhanes_missing": aligned.isna().mean(),
    }).rename_axis("feature")

    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "metrics.csv", index=False)
    deltas.to_csv(out / "paired_deltas.csv")
    summary.to_csv(out / "summary.csv")
    coverage.to_csv(out / "feature_coverage.csv")
    transfer_only.to_csv(out / "nhis_only.csv", index=False)
    report = (
        f"NHIS 2022: {len(source):,} adults, {labels.sum():,} PHQ-8 positives, {source.shape[1]} shared predictors\n"
        f"NHANES: {len(target):,} adults, {target.depression.sum():,} PHQ-9 positives, {len(full)} full predictors\n\n"
        f"Means over held-out cycles (averaging repeated training draws within a cycle)\n{summary.round(5)}\n\n"
        f"Mean paired differences (with NHIS score minus baseline)\n"
        f"{deltas.groupby(level=['feature_set', 'fraction']).mean().round(5)}\n\n"
        f"NHIS-only zero-shot mean AUROC {transfer_only.auroc.mean():.5f}; AP {transfer_only.auprc.mean():.5f}\n"
    )
    (out / "report.txt").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "nhis" / "adult22csv.zip")
    parser.add_argument("--fractions", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--quick", action="store_true", help="check one outer and one inner fold")
    args = parser.parse_args()
    target_file = FEAT / "features_2005_2018.csv.gz"
    dictionary_file = FEAT / "feature_dictionary.csv"
    for path in (args.source, target_file, dictionary_file):
        if not path.is_file():
            parser.error(f"Missing input {path}")
    target = pd.read_csv(target_file)
    dictionary = pd.read_csv(dictionary_file).set_index("column").type.to_dict()
    source, labels = load_source(args.source)
    out = RESULTS / "step24_nhis_transfer"
    run(target, source, labels, dictionary, out / "quick" if args.quick else out, args.fractions, args.quick)


if __name__ == "__main__":
    main()
