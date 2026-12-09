"""Evaluate TabPFN-EN on the Step 14 pregnancy cohort under LOCO."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from nhanes.e2_analysis import OUTPUT, baseline_scores, check_tabpfn_baseline, fit_elastic, ranks, tabpfn_prediction
from nhanes.metrics import trapezoidal_auprc
from nhanes.paths import DATA, RESULTS, WORK
from nhanes.tabpfn_loco import CHECKPOINT, IDENTITY, SEED, fingerprint, load_cohort, load_predictions, write_csv


TRAINING_CASES = ("general", "general_plus_pregnant", "pregnant_only")
REFERENCE = "general_on_women_20_44"
REPLICATES = 2000


def ensemble_percentiles(tabpfn, elastic):
    return (ranks(tabpfn) + ranks(elastic)) / (2 * len(tabpfn))


def predict_fold(train, test, features, categorical, dictionary, path, args):
    if not path.is_file():
        print(f"{test.cycle.iloc[0]} {path.parent.name}: fitting on {len(train):,} rows", flush=True)
        tabpfn = tabpfn_prediction(train, test, features, categorical, args.checkpoint, args.device, args.batch_size)
        elastic = fit_elastic(train, test, features, dictionary)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(test[IDENTITY].assign(score=tabpfn, elastic=elastic), path)
    prediction = load_predictions(path, test, float_precision="round_trip")
    if not np.isfinite(prediction.elastic).all():
        raise ValueError(f"Invalid Elastic Net scores in {path}")
    return ensemble_percentiles(prediction.score, prediction.elastic)


def within_cycle_auc(frame, cases):
    """Count within-cycle concordance and bootstrap the same people across models."""
    rng = np.random.default_rng(SEED)
    points = np.zeros(len(cases))
    boot = np.zeros((REPLICATES, len(cases)))
    pairs = 0
    with threadpool_limits(limits=1):
        for _, test in frame.groupby("cycle", sort=True):
            positive = test.loc[test.depression.eq(1), list(cases)].to_numpy()
            negative = test.loc[test.depression.eq(0), list(cases)].to_numpy()
            n_pos, n_neg = len(positive), len(negative)
            if n_pos == 0 or n_neg == 0:
                raise ValueError("Every test cycle needs both outcome classes")
            pairs += n_pos * n_neg
            pos_counts = rng.multinomial(n_pos, np.full(n_pos, 1 / n_pos), size=REPLICATES)
            neg_counts = rng.multinomial(n_neg, np.full(n_neg, 1 / n_neg), size=REPLICATES)
            for i in range(len(cases)):
                diff = positive[:, i, None] - negative[None, :, i]
                wins = (diff > 0) + 0.5 * (diff == 0)
                points[i] += wins.sum()
                boot[:, i] += ((pos_counts @ wins) * neg_counts).sum(axis=1)
    return points / pairs, boot / pairs


def summarize(out, pregnant, reference, folds):
    scores, bootstrap = within_cycle_auc(pregnant, TRAINING_CASES)
    reference_auc, reference_boot = within_cycle_auc(reference, (REFERENCE,))
    rows = []
    for frame, cases, values, draws in (
        (pregnant, TRAINING_CASES, scores, bootstrap),
        (reference, (REFERENCE,), reference_auc, reference_boot),
    ):
        for i, case in enumerate(cases):
            lower, upper = np.quantile(draws[:, i], [0.025, 0.975])
            y = frame.depression
            rows.append({"case": case, "n": len(y), "n_positive": int(y.sum()),
                         "within_cycle_auroc": values[i], "lower_auroc": lower, "upper_auroc": upper,
                         "pooled_auroc": roc_auc_score(y, frame[case]),
                         "pooled_auprc": trapezoidal_auprc(y, frame[case])})
    comparisons = []
    for a, b in ((1, 0), (2, 0)):
        lower, upper = np.quantile(bootstrap[:, a] - bootstrap[:, b], [0.025, 0.975])
        comparisons.append({"case": TRAINING_CASES[a], "reference": TRAINING_CASES[b],
                            "delta_within_cycle_auroc": scores[a] - scores[b], "lower_auroc": lower, "upper_auroc": upper})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(pd.DataFrame(folds), out / "pregnant_folds.csv")
    write_csv(pd.DataFrame(rows), out / "pregnant_summary.csv")
    write_csv(pd.DataFrame(comparisons), out / "pregnant_paired.csv")
    print(pd.DataFrame(rows).round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pregnant-features", type=Path, default=WORK / "features_pregnant")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()

    general, features, categorical, inputs = load_cohort(WORK / "features")
    pregnant, preg_features, preg_cat, preg_inputs = load_cohort(args.pregnant_features)
    check_tabpfn_baseline(args.checkpoint, inputs)
    if sorted(features) != sorted(preg_features) or sorted(categorical) != sorted(preg_cat):
        raise ValueError("The pregnancy cohort must use the same 317 feature definitions")
    if general.SEQN.isin(pregnant.SEQN).any() or set(general.cycle) != set(pregnant.cycle):
        raise ValueError("The two cohorts must be disjoint and cover the same seven cycles")
    dictionary = pd.read_csv(inputs[1]).set_index("column").type.to_dict()
    digest = sha256(":".join(fingerprint(p) for p in preg_inputs).encode()).hexdigest()
    cache = RESULTS / "step31_e2_analyses" / "pregnant_loco" / digest
    pregnant_folds, reference_folds, counts = [], [], []
    for cycle in sorted(general.cycle.unique()):
        normal_train, normal_test = general.loc[general.cycle.ne(cycle)], general.loc[general.cycle.eq(cycle)]
        preg_train, preg_test = pregnant.loc[pregnant.cycle.ne(cycle)], pregnant.loc[pregnant.cycle.eq(cycle)]
        predictions = preg_test[["cycle", "depression"]].copy()
        trains = (normal_train, pd.concat([normal_train, preg_train], ignore_index=True), preg_train)
        for case, train in zip(TRAINING_CASES, trains):
            path = cache / case / f"fold_{cycle}.csv.gz"
            predictions[case] = predict_fold(train, preg_test, features, categorical, dictionary, path, args)
            counts.append({"case": case, "cycle": cycle, "n_train": len(train), "n_train_positive": int(train.depression.sum()),
                           "n_test": len(preg_test), "n_test_positive": int(preg_test.depression.sum()),
                           "auroc": roc_auc_score(preg_test.depression, predictions[case])})
        pregnant_folds.append(predictions)

        tabpfn, elastic, _ = baseline_scores(normal_test, cycle)
        mask = normal_test.RIAGENDR.eq(2) & normal_test.RIDAGEYR.between(20, 44)
        # Use the rank scores of the full general test fold before slicing the subgroup.
        ref = normal_test[["cycle", "depression"]].assign(**{REFERENCE: ensemble_percentiles(tabpfn, elastic)}).loc[mask]
        reference_folds.append(ref)
        counts.append({"case": REFERENCE, "cycle": cycle, "n_train": len(normal_train),
                       "n_train_positive": int(normal_train.depression.sum()), "n_test": len(ref),
                       "n_test_positive": int(ref.depression.sum()), "auroc": roc_auc_score(ref.depression, ref[REFERENCE])})

    summarize(args.out, pd.concat(pregnant_folds), pd.concat(reference_folds), counts)


if __name__ == "__main__":
    main()
