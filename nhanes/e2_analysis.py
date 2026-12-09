"""Paired analyses of the TabPFN-EN Rank Ensemble."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from nhanes.paths import DATA, REPORTS, RESULTS, WORK
from nhanes.tabpfn_loco import (
    CHECKPOINT, IDENTITY, SEED, TABPFN_VERSION, fingerprint, fold_metrics, load_cohort, load_predictions,
    make_regressor, predict_context, tabpfn_frame, write_csv,
)
from nhanes.tabpfn_nhis import PILOT_CYCLES, PROXY
from nhanes.tabpfn_nhis_proxies import EXTRA_PROXIES


OUTPUT = REPORTS / "step31_e2_analyses"
MODEL_NAME = "TabPFN-EN"
LOGISTIC_NAME = "Logistic Regression"
METRICS = ("auroc", "auroc_weighted", "auprc")
KNHANES_PROXIES = (
    "kr_eq_mobility", "kr_eq_selfcare", "kr_eq_activity", "kr_eq_pain", "kr_bedridden", "kr_bed_days",
    "kr_chewing", "kr_breakfast_skip", "kr_eat_out", "kr_aerobic", "kr_strength_days", "kr_sitting_hours",
    "kr_shift_work", "kr_urine_sodium",
)


def check_tabpfn_baseline(checkpoint, inputs):
    baseline = json.loads((RESULTS / "step24_tabpfn_317/settings.json").read_text())
    if version("tabpfn") != TABPFN_VERSION or baseline["version"] != TABPFN_VERSION:
        raise ValueError(f"Use tabpfn=={TABPFN_VERSION} for the Step 24 comparison")
    if baseline["checkpoint_sha256"] != fingerprint(checkpoint):
        raise ValueError("The checkpoint must match Step 24")
    if baseline["inputs"] != {file.name: fingerprint(file) for file in inputs}:
        raise ValueError("The NHANES inputs must match Step 24")


def ranks(scores):
    """Use the Step 30 average rank for ties within the same test cycle."""
    return pd.Series(scores).rank(method="average").to_numpy()


def elastic_baseline(test, cycle):
    step28 = RESULTS / "step28_brfss_proxies/predictions" / f"elastic_net_{cycle}.csv.gz"
    step27 = RESULTS / "step27_aerobic_models/elastic_net" / f"fold_{cycle}.csv.gz"
    path = step28 if step28.is_file() else step27
    saved = pd.read_csv(path).set_index("SEQN", verify_integrity=True).loc[test.SEQN]
    for column in ("cycle", "depression"):
        np.testing.assert_array_equal(saved[column], test[column])
    return saved.baseline.to_numpy(), "Step 28" if path == step28 else "Step 27"


def baseline_scores(test, cycle):
    path = RESULTS / "step24_tabpfn_317" / f"fold_{cycle}.csv.gz"
    tabpfn = load_predictions(path, test).score.to_numpy()
    elastic, source = elastic_baseline(test, cycle)
    return tabpfn, elastic, source


def fit_elastic(train, test, features, dictionary, *, extra=(), sample=None, smote_seed=None, class_weight="balanced"):
    from nhanes.loco import logreg_matrix
    from nhanes.nhis_transfer import elastic_net_coefficients

    with threadpool_limits(limits=1):
        a, b = logreg_matrix(train[features], test[features], dictionary)
        for column in extra:
            average, scale = train[column].mean(), train[column].std(ddof=0)
            if scale <= 0:
                raise ValueError(f"Zero variance in training feature {column}")
            a = np.column_stack([a, (train[column] - average) / scale])
            b = np.column_stack([b, (test[column] - average) / scale])
        y = train.depression.to_numpy()
        if sample is not None:
            a, y = a[sample], y[sample]
        if smote_seed is not None:
            a, y = smote(a, y, smote_seed)
        beta, intercept = elastic_net_coefficients(a, y, 0.01, class_weight=class_weight)
        return expit(b @ beta + intercept)


def add_comparison(records, test, case, tabpfn, elastic, baseline, source):
    score = (ranks(tabpfn) + ranks(elastic)) / 2
    reference = (ranks(baseline[0]) + ranks(baseline[1])) / 2
    for key, scores in (("baseline", reference), ("candidate", score)):
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {key} predictions")
    records.append((case, test, score, reference, source))


def save_comparisons(records, out, name):
    from nhanes.nhis_ablation import replicate_auroc, replicate_factors

    rows, replicates, design = [], {}, {}
    cases = set(record[0] for record in records)
    for case, test, score, reference, source in records:
        cycle = test.cycle.iloc[0]
        a = fold_metrics(test.assign(score=score), include_regression=False)
        b = fold_metrics(test.assign(score=reference), include_regression=False)
        row = {"case": case, "cycle": cycle, "n": len(test), "elastic_reference": source}
        for key in METRICS:
            row.update({f"baseline_{key}": b[key], key: a[key], f"delta_{key}": a[key] - b[key]})
        rows.append(row)
        if cycle not in design:
            seed = SEED + int(cycle[:4])
            factors = replicate_factors(test, seed)
            design[cycle] = (factors, replicate_auroc(test.depression, reference, *factors))
        factors, ref_reps = design[cycle]
        replicates.setdefault(case, []).append(replicate_auroc(test.depression, score, *factors) - ref_reps)
    folds = pd.DataFrame(rows)
    grouped = folds.groupby("case")
    numeric = [name for name in folds if name not in ("case", "cycle", "n", "elastic_reference")]
    summary = grouped[numeric].mean()
    summary.insert(0, "test_cycles", grouped.size())
    summary["auroc_wins"] = grouped.delta_auroc.apply(lambda values: values.gt(0).sum())
    alpha = 0.05 / (2 * len(cases))
    for case, values in replicates.items():
        low, high = np.quantile(np.mean(values, axis=0), [alpha, 1 - alpha])
        summary.loc[case, ["adjusted_lower_auroc", "adjusted_upper_auroc"]] = [low, high]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(folds, out / f"{name}_folds.csv")
    write_csv(summary.reset_index(), out / f"{name}_summary.csv")
    print(summary.round(5).to_string(), flush=True)


def main_results(out):
    """Publish the Protocol B results and the Protocol A literature comparison."""
    baselines = pd.read_csv(REPORTS / "step24_tabpfn_317/models_317_summary.csv")
    protocol = REPORTS / "step30_tabpfn_ensemble"
    summary = pd.read_csv(protocol / "protocol_b_summary.csv").set_index("model")
    folds = pd.read_csv(protocol / "protocol_b_cycles.csv")
    folds = folds.loc[folds.model.isin([MODEL_NAME, "tabpfn"])].copy()
    ensemble = summary.loc[[MODEL_NAME], list(METRICS)].reset_index()
    ensemble["n_test_cycles"] = folds.loc[folds.model.eq(MODEL_NAME), "cycle"].nunique()
    ensemble["source_step"] = 30
    folds["model"] = folds.model.replace({"tabpfn": "TabPFN-3.5 Regressor"})
    logistic_path = out / "logistic_folds.csv"
    logistic = pd.read_csv(logistic_path if logistic_path.is_file() else OUTPUT / logistic_path.name)
    reference = folds.loc[folds.model.eq(MODEL_NAME), ["cycle", "n"]]
    pd.testing.assert_frame_equal(logistic[["cycle", "n"]].reset_index(drop=True), reference.reset_index(drop=True))
    logistic_summary = logistic.groupby("model", as_index=False).agg(
        n_test_cycles=("cycle", "nunique"), **{name: (name, "mean") for name in METRICS},
    ).assign(source_step=31)
    combined = pd.concat([ensemble, baselines, logistic_summary], ignore_index=True)[baselines.columns]
    combined = combined.sort_values("auroc", ascending=False, kind="stable")
    folds = pd.concat([folds, logistic], ignore_index=True).sort_values("cycle", kind="stable")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(combined, out / "main_summary.csv")
    write_csv(folds, out / "main_folds.csv")

    replication = pd.read_csv(protocol / "protocol_a_summary.csv").set_index("model")
    comparison = replication.loc[[MODEL_NAME], ["auroc", "auprc"]].copy()
    comparison["evaluation"] = "Protocol A, 86 features, stratified 10-fold"
    # Dang et al. (2024), Supplementary Table 9, unmitigated logistic regression.
    comparison.loc["Dang et al. (2024) Logistic Regression", ["auroc", "evaluation"]] = [
        0.793, "Published NHANES 10-fold, Supplementary Table 9",
    ]
    comparison["delta_auroc_vs_dang"] = comparison.auroc - 0.793
    write_csv(comparison.reset_index(), out / "sota_comparison.csv")


def logistic_loco(data, features, dictionary, cycles, out):
    from sklearn.linear_model import LogisticRegression

    from nhanes.loco import logreg_matrix

    rows = []
    cache = RESULTS / "step31_e2_analyses" / "logistic_loco"
    cache.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for cycle in sorted(cycles):
            train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
            a, b = logreg_matrix(train[features], test[features], dictionary)
            model = LogisticRegression(penalty="l2", C=1.0, solver="newton-cholesky", class_weight="balanced",
                                       max_iter=100, tol=1e-6).fit(a, train.depression)
            if model.n_iter_.max() >= model.max_iter:
                raise RuntimeError(f"Logistic Regression did not converge in {cycle}")
            prediction = test[IDENTITY].assign(score=model.predict_proba(b)[:, 1])
            write_csv(prediction, cache / f"fold_{cycle}.csv.gz")
            scores = fold_metrics(prediction, include_regression=False)
            rows.append({"cycle": cycle, "model": LOGISTIC_NAME, "n": scores["n"],
                         **{key: scores[key] for key in METRICS}})
            print(f"{cycle} Logistic Regression: AUROC {scores['auroc']:.5f}, AUPRC {scores['auprc']:.5f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(pd.DataFrame(rows), out / "logistic_folds.csv")
    main_results(out)


def external(data, features, dictionary, cycles, out):
    inputs = RESULTS / "step26_tabpfn_nhis_proxies/inputs/target_proxies.csv"
    proxy_scores = pd.read_csv(inputs)
    pd.testing.assert_frame_equal(proxy_scores[["SEQN", "cycle"]], data[["SEQN", "cycle"]])
    data = data.assign(**proxy_scores[[PROXY, *EXTRA_PROXIES]])
    records, vs_aerobic = [], []
    for cycle in cycles:
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        tabpfn, elastic, source = baseline_scores(test, cycle)
        predictions = {}
        for case in (PROXY, *EXTRA_PROXIES):
            step = "step25_tabpfn_nhis" if case == PROXY else "step26_tabpfn_nhis_proxies"
            path = RESULTS / step / case / f"fold_{cycle}.csv.gz"
            scores = load_predictions(path, test).score.to_numpy()
            columns = (PROXY,) if case == PROXY else (PROXY, case)
            adjusted = fit_elastic(train, test, features, dictionary, extra=columns)
            predictions[case] = (scores, adjusted)
            add_comparison(records, test, case, scores, adjusted, (tabpfn, elastic), source)
        for case in EXTRA_PROXIES:
            add_comparison(vs_aerobic, test, case, *predictions[case], predictions[PROXY], "Step 31 single aerobic proxy")
        print(f"{cycle} external predictions paired", flush=True)
    save_comparisons(records, out, "external")
    save_comparisons(vs_aerobic, out, "external_vs_aerobic")


def resample(labels, method, seed, ratio=0.25):
    """Return training row positions while preserving the original PHQ-9 values."""
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if method == "under25":
        n = round(len(positive) * (1 - ratio) / ratio)
        return np.sort(np.r_[positive, rng.choice(negative, n, replace=False)])
    if method == "over25":
        n = round(len(negative) * ratio / (1 - ratio)) - len(positive)
        return np.r_[np.arange(len(y)), rng.choice(positive, n, replace=True)]
    raise ValueError(f"Unknown resampling method: {method}")


def smote(matrix, labels, seed, ratio=0.25):
    """Interpolate positive rows in the Elastic Net design matrix only."""
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    minority = matrix[labels == 1]
    n = round(np.count_nonzero(labels == 0) * ratio / (1 - ratio)) - len(minority)
    neighbors = NearestNeighbors(n_neighbors=5).fit(minority).kneighbors(return_distance=False)
    starts = rng.integers(len(minority), size=n)
    ends = neighbors[starts, rng.integers(neighbors.shape[1], size=n)]
    generated = minority[starts] + rng.random((n, 1)) * (minority[ends] - minority[starts])
    return np.vstack([matrix, generated]), np.r_[labels, np.ones(n, dtype=labels.dtype)]


def imbalance(data, features, dictionary, cycles, out):
    records = []
    for cycle in cycles:
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        tabpfn, elastic, source = baseline_scores(test, cycle)
        for method in ("unweighted", "under25", "over25"):
            sample = None if method == "unweighted" else resample(train.depression, method, SEED + int(cycle[:4]))
            adjusted = fit_elastic(train, test, features, dictionary, sample=sample, class_weight=None)
            add_comparison(records, test, f"elastic_{method}", tabpfn, adjusted, (tabpfn, elastic), source)
        adjusted = fit_elastic(train, test, features, dictionary, smote_seed=SEED + int(cycle[:4]), class_weight=None)
        add_comparison(records, test, "elastic_smote25", tabpfn, adjusted, (tabpfn, elastic), source)
        print(f"{cycle} imbalance predictions paired", flush=True)
    save_comparisons(records, out, "imbalance")


def tabpfn_prediction(train, test, features, categorical, checkpoint, device, batch_size):
    return predict_context(
        tabpfn_frame(train, features, categorical), train.PHQ9,
        tabpfn_frame(test, features, categorical), lambda: make_regressor(device, checkpoint), batch_size,
    )[0]


def load_knhanes_proxies(data, path):
    """Align the original Step 19 proxy estimates by respondent and cycle."""
    keys = ["SEQN", "cycle"]
    scores = pd.read_csv(path, usecols=[*keys, "depression", *KNHANES_PROXIES])
    if len(scores) != len(data):
        raise ValueError("Step 19 proxies must cover the same NHANES cohort as Step 24")
    scores = data[keys].merge(scores, on=keys, how="left", validate="one_to_one")
    scores.index = data.index
    if not scores.depression.eq(data.depression).all() or not np.isfinite(scores[list(KNHANES_PROXIES)]).all().all():
        raise ValueError("Step 19 proxies are incomplete or their NHANES labels do not match")
    return data.assign(**scores[list(KNHANES_PROXIES)])


def external_loco(data, features, categorical, dictionary, cycles, out, args):
    """Compare the fixed external proxies individually and together under LOCO."""
    nhis = RESULTS / "step25_tabpfn_nhis"
    nhis_path = nhis / "inputs/target.csv"
    nhis_scores = pd.read_csv(nhis_path)
    pd.testing.assert_frame_equal(nhis_scores[["SEQN", "cycle"]], data[["SEQN", "cycle"]])
    if not np.isfinite(nhis_scores[PROXY]).all():
        raise ValueError("The NHIS proxy must be complete")
    nhis_digest = fingerprint(nhis_path)
    if json.loads((nhis / "settings.json").read_text())["inputs"].get(nhis_path.name) != nhis_digest:
        raise ValueError("The NHIS proxy has changed since Step 25")
    data = load_knhanes_proxies(data.assign(**{PROXY: nhis_scores[PROXY]}), args.knhanes_proxies)
    knhanes_digest = fingerprint(args.knhanes_proxies)
    output = RESULTS / "step31_e2_analyses"
    breakfast = "kr_breakfast_skip"
    joint_digest = sha256(f"{nhis_digest}:{knhanes_digest}".encode()).hexdigest()
    cases = (
        ((PROXY,), nhis_digest, "external_single_loco"),
        ((breakfast,), knhanes_digest, "external_single_loco"),
        ((PROXY, breakfast), joint_digest, "external_joint_loco"),
    )
    # In the latest cycle, forward validation and LOCO have identical training rows.
    confirmation = output / "knhanes_screen_forward" / knhanes_digest / breakfast
    records = []
    for cycle in cycles:
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        tabpfn, elastic, source = baseline_scores(test, cycle)
        filename = f"fold_{cycle}.csv.gz"
        for columns, digest, cache in cases:
            name = "+".join(columns)
            path = output / cache / name / digest / filename
            if not path.is_file():
                saved = {PROXY: nhis / PROXY / filename}
                if cycle == data.cycle.max():
                    saved[breakfast] = confirmation / filename
                if name in saved and saved[name].is_file():
                    score = load_predictions(saved[name], test).score.to_numpy()
                else:
                    print(f"{cycle} {name}: fitting TabPFN on {len(train):,} observations", flush=True)
                    score = tabpfn_prediction(train, test, features + list(columns), categorical,
                                              args.checkpoint, args.device, args.batch_size)
                adjusted = fit_elastic(train, test, features, dictionary, extra=columns)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_csv(test[IDENTITY].assign(score=score, elastic=adjusted), path)
            # Preserve ranking ties when reading the serialized branch predictions.
            prediction = load_predictions(path, test, float_precision="round_trip")
            add_comparison(records, test, name, prediction.score, prediction.elastic, (tabpfn, elastic), source)
            _, _, score, reference, _ = records[-1]
            before = fold_metrics(test.assign(score=reference), include_regression=False)
            after = fold_metrics(test.assign(score=score), include_regression=False)
            print(f"{cycle} {name}: ΔAUROC {after['auroc'] - before['auroc']:+.5f}, "
                  f"ΔAUPRC {after['auprc'] - before['auprc']:+.5f}", flush=True)
    save_comparisons(records, out, "external_loco")


def knhanes(data, features, categorical, dictionary, cycles, out, args):
    data = load_knhanes_proxies(data, args.knhanes_proxies)
    digest = fingerprint(args.knhanes_proxies)
    cache = RESULTS / "step31_e2_analyses" / "knhanes" / digest
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for cycle in cycles:
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        tabpfn, elastic, source = baseline_scores(test, cycle)
        path = cache / f"fold_{cycle}.csv.gz"
        if path.is_file():
            scores = load_predictions(path, test).score.to_numpy()
        else:
            print(f"{cycle}: TabPFN with {len(features) + len(KNHANES_PROXIES)} features", flush=True)
            scores = tabpfn_prediction(train, test, features + list(KNHANES_PROXIES), categorical,
                                       args.checkpoint, args.device, args.batch_size)
            write_csv(test[IDENTITY].assign(score=scores), path)
        adjusted = fit_elastic(train, test, features, dictionary, extra=KNHANES_PROXIES)
        add_comparison(records, test, "knhanes_step19_14_proxies", scores, adjusted, (tabpfn, elastic), source)
    save_comparisons(records, out, "knhanes")


def imbalance_both(data, features, categorical, dictionary, cycles, out, args):
    records = []
    for cycle in cycles:
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        tabpfn, elastic, source = baseline_scores(test, cycle)
        for method in args.resampling:
            sample = resample(train.depression, method, SEED + int(cycle[:4]))
            destination = RESULTS / "step31_e2_analyses" / method
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / f"fold_{cycle}.csv.gz"
            if not path.exists():
                print(f"{cycle} {method}: {len(sample):,} training rows", flush=True)
                scores = tabpfn_prediction(train.iloc[sample], test, features, categorical,
                                           args.checkpoint, args.device, args.batch_size)
                write_csv(test[IDENTITY].assign(score=scores), path)
            else:
                scores = load_predictions(path, test).score.to_numpy()
            adjusted = fit_elastic(train, test, features, dictionary, sample=sample, class_weight=None)
            add_comparison(records, test, f"both_{method}", scores, adjusted, (tabpfn, elastic), source)
    save_comparisons(records, out, "imbalance_both")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("main-results", "logistic-loco", "external", "external-loco", "knhanes", "imbalance", "imbalance-both"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--cycles", nargs="+")
    parser.add_argument("--resampling", nargs="+", choices=("under25", "over25"), default=("under25", "over25"))
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--knhanes-proxies", type=Path, default=REPORTS / "step19_knhanes_proxy/proxies.csv.gz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()
    if args.analysis == "main-results":
        main_results(args.out)
        return
    data, features, categorical, inputs = load_cohort(WORK / "features")
    dictionary = pd.read_csv(inputs[1]).set_index("column").type.to_dict()
    all_cycles = sorted(data.cycle.unique())
    cycles = args.cycles or (all_cycles if args.analysis in ("logistic-loco", "imbalance", "knhanes", "external-loco") else PILOT_CYCLES)
    if set(cycles) - set(all_cycles) or len(cycles) != len(set(cycles)):
        parser.error("Use distinct NHANES cycles")
    if args.analysis == "logistic-loco":
        if sorted(cycles) != all_cycles:
            parser.error("The main results require all seven Logistic Regression test cycles")
        logistic_loco(data, features, dictionary, cycles, args.out)
    elif args.analysis == "external":
        external(data, features, dictionary, cycles, args.out)
    elif args.analysis == "imbalance":
        imbalance(data, features, dictionary, cycles, args.out)
    else:
        if args.analysis in ("knhanes", "external-loco") and not args.knhanes_proxies.is_file():
            parser.error(f"Step 19 KNHANES proxy input is missing: {args.knhanes_proxies}")
        check_tabpfn_baseline(args.checkpoint, inputs)
        if args.analysis == "knhanes":
            knhanes(data, features, categorical, dictionary, cycles, args.out, args)
        elif args.analysis == "external-loco":
            external_loco(data, features, categorical, dictionary, cycles, args.out, args)
        else:
            imbalance_both(data, features, categorical, dictionary, cycles, args.out, args)


if __name__ == "__main__":
    main()
