"""Select TabPFN-EN screening thresholds using nested leave-one-cycle-out CV."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from nhanes.e2_analysis import OUTPUT, baseline_scores, check_tabpfn_baseline, fit_elastic, ranks, tabpfn_prediction
from nhanes.paths import DATA, RESULTS, WORK
from nhanes.tabpfn_loco import CHECKPOINT, IDENTITY, check_run_settings, fold_metrics, load_cohort, load_predictions, write_csv


TARGET_SENSITIVITY = 0.80
METRICS = ("sensitivity", "specificity", "ppv", "npv", "f1", "screen_positive_rate")
COUNTS = ("tn", "fp", "fn", "tp")


def cycle_percentiles(frame):
    # Rank the ensemble itself so the cutoff corresponds to a cycle percentile.
    return frame.assign(percentile=frame.groupby("cycle", sort=False)["rank_sum"].transform(
        lambda scores: ranks(scores) / len(scores),
    ))


def rank_scores(predictions):
    scores = predictions.groupby("cycle", sort=False)[["score", "elastic"]].rank(method="average")
    return cycle_percentiles(predictions.assign(rank_sum=scores.score + scores.elastic))


def inner_predictions(data, features, categorical, dictionary, cycles, cache, args):
    # Pair (a, b) serves as validation b when the outer test is a, and vice versa.
    for pair in combinations(cycles, 2):
        excluded = data.cycle.isin(pair)
        train, validation = data.loc[~excluded], data.loc[excluded]
        path = cache / f"fold_{'_'.join(pair)}.csv.gz"
        if not path.is_file():
            print(f"Fitting with {', '.join(pair)} held out: {len(train):,} training rows, "
                  f"{len(validation):,} prediction rows", flush=True)
            tabpfn = tabpfn_prediction(train, validation, features, categorical,
                                       args.checkpoint, args.device, args.batch_size)
            elastic = fit_elastic(train, validation, features, dictionary)
            write_csv(validation[IDENTITY].assign(score=tabpfn, elastic=elastic), path)
            print(f"Saved {path.name}", flush=True)
        predictions = load_predictions(path, validation, float_precision="round_trip")
        if not np.isfinite(predictions.elastic).all():
            raise ValueError(f"Invalid Elastic Net predictions in {path}")
        scored = rank_scores(predictions)
        for outer, inner in (pair, pair[::-1]):
            yield outer, inner, scored.loc[scored.cycle.eq(inner)], sorted(train.cycle.unique()), len(train)


def choose_threshold(validation):
    _, sensitivity, thresholds = roc_curve(validation.depression, validation.percentile,
                                          drop_intermediate=False)
    # Thresholds descend, so the first feasible value minimizes false positives.
    return float(thresholds[np.flatnonzero(sensitivity >= TARGET_SENSITIVITY)[0]])


def screening_metrics(tn, fp, fn, tp):
    return {
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "screen_positive_rate": (tp + fp) / (tn + fp + fn + tp),
    }


def evaluate(frame, threshold):
    predicted = frame.percentile.ge(threshold).astype("int8")
    tn, fp, fn, tp = map(int, confusion_matrix(frame.depression, predicted, labels=[0, 1]).ravel())
    metrics = dict(zip(COUNTS, (tn, fp, fn, tp))) | screening_metrics(tn, fp, fn, tp)
    return metrics, predicted


def summarize(folds):
    counts = folds[list(COUNTS)].sum().to_dict()
    return pd.DataFrame([
        {"aggregation": "cycle_mean", "n_test_cycles": len(folds), **folds[list(METRICS)].mean().to_dict()},
        {"aggregation": "pooled", "n_test_cycles": len(folds), **counts, **screening_metrics(**counts)},
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 0:
        parser.error("Use a nonnegative batch size")

    data, features, categorical, inputs = load_cohort(WORK / "features")
    check_tabpfn_baseline(args.checkpoint, inputs)
    dictionary = pd.read_csv(inputs[1]).set_index("column").type.to_dict()
    cycles = sorted(data.cycle.unique())
    cache = RESULTS / "step31_e2_analyses" / "threshold_loco"
    cache.mkdir(parents=True, exist_ok=True)
    check_run_settings(cache, inputs, args.checkpoint, args.device)
    validations = {cycle: [] for cycle in cycles}
    for outer, inner, predictions, training_cycles, n_train in inner_predictions(
        data, features, categorical, dictionary, cycles, cache, args,
    ):
        validations[outer].append((inner, predictions, training_cycles, n_train))

    main_folds = pd.read_csv(OUTPUT / "main_folds.csv").query("model == 'TabPFN-EN'").set_index("cycle")
    folds, inner_folds, predictions = [], [], []
    for outer, parts in validations.items():
        validation = pd.concat([part[1] for part in parts], ignore_index=True)
        expected = data.loc[data.cycle.ne(outer), "SEQN"]
        np.testing.assert_array_equal(np.sort(validation.SEQN), np.sort(expected))
        threshold = choose_threshold(validation)
        val_metrics, _ = evaluate(validation, threshold)
        for inner, part, training_cycles, n_train in parts:
            if set(training_cycles) != set(cycles).difference((outer, inner)):
                raise ValueError(f"Unexpected training cycles for {outer} outer, {inner} inner")
            metrics, _ = evaluate(part, threshold)
            inner_folds.append({"test_cycle": outer, "validation_cycle": inner,
                                "training_cycles": " ".join(training_cycles), "n_train": n_train,
                                "n_validation": len(part), "threshold_percentile": threshold, **metrics})

        test = data.loc[data.cycle.eq(outer)]
        tabpfn, elastic, source = baseline_scores(test, outer)
        scored = rank_scores(test[IDENTITY].assign(score=tabpfn, elastic=elastic))
        discrimination = fold_metrics(scored.assign(score=scored.percentile), include_regression=False)
        metric_names = ["auroc", "auroc_weighted", "auprc"]
        np.testing.assert_allclose([discrimination[key] for key in metric_names],
                                   main_folds.loc[outer, metric_names].astype(float), atol=1e-5, rtol=0)
        metrics, predicted = evaluate(scored, threshold)
        folds.append({"cycle": outer, "n_validation": len(validation), "target_sensitivity": TARGET_SENSITIVITY,
                      "threshold_percentile": threshold,
                      **{f"validation_{name}": val_metrics[name] for name in (*COUNTS, *METRICS)},
                      "n_test": len(scored), "elastic_net_source": source, **metrics})
        predictions.append(scored[["SEQN", "cycle", "depression", "percentile"]].assign(
            threshold_percentile=threshold, predicted_positive=predicted,
        ))

    args.out.mkdir(parents=True, exist_ok=True)
    folds = pd.DataFrame(folds)
    summary = summarize(folds)
    write_csv(folds, args.out / "threshold_loco_folds.csv")
    write_csv(pd.DataFrame(inner_folds), args.out / "threshold_loco_inner_folds.csv")
    write_csv(summary, args.out / "threshold_loco_summary.csv")
    oof_predictions = pd.concat(predictions, ignore_index=True)
    write_csv(oof_predictions, cache / "predictions.csv.gz")

    # Fit a single cutoff for future cycles after the nested evaluation is complete.
    final_cutoff = choose_threshold(oof_predictions)
    calibration, _ = evaluate(oof_predictions, final_cutoff)
    cutoff_table = pd.DataFrame([{
        "selection_data": "pooled_seven_cycle_oof", "n_cycles": len(cycles),
        "n": len(oof_predictions), "n_positive": int(oof_predictions.depression.sum()),
        "target_sensitivity": TARGET_SENSITIVITY, "threshold_percentile": final_cutoff,
        "selection_sensitivity": calibration["sensitivity"],
        "selection_specificity": calibration["specificity"],
        "selection_screen_positive_rate": calibration["screen_positive_rate"],
    }])
    write_csv(cutoff_table, args.out / "threshold_loco_final_cutoff.csv")
    print(summary.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
