"""Screen one or two NHIS-derived features on forward NHANES splits (step 23)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from nhanes.loco import CAT_FIXED, FEAT, NOT_FEATURES, SEED, cat_frame, fit_xgb, logreg_matrix, metrics
from nhanes.metrics import trapezoidal_auprc
from nhanes.nhis_transfer import load_adults, model_score, shared_target, source_features, source_score
from nhanes.paths import DATA, RESULTS, THREADS


VALIDATION = ("2013-14", "2015-16")
FINAL_TEST = "2017-18"
ALPHA = 0.05
MIN_GAIN = 0.002
REPLICATES = 3000
MODELS = ("elastic_net", "xgboost", "catboost")
PROXIES = {
    "food_insecurity": ("FDSCAT4_A", (1, 2), (3, 4)),
    "medical_bills": ("PAYBLL12M_A", (2,), (1,)),
    "delay_care_cost": ("MEDDL12M_A", (2,), (1,)),
    "delay_care_transport": ("TRANSPOR_A", (2,), (1,)),
    "insufficient_aerobic_activity": ("PA18_02R_A", (3,), (1, 2)),
    "vision_difficulty": ("VISIONDF_A", (1,), (2, 3, 4)),
    "hearing_difficulty": ("HEARINGDF_A", (1,), (2, 3, 4)),
}
CANDIDATES = (
    ("nhis_phq8",), *((name,) for name in PROXIES),
    ("food_insecurity", "medical_bills"), ("delay_care_cost", "delay_care_transport"),
)


def fit_proxy_scores(raw, shared, aligned, proxies):
    """Learn proxy probabilities from NHIS answers, then score NHANES covariates."""
    predictions, diagnostics = {}, []
    for feature, (column, negative, positive) in proxies.items():
        known = raw[column].isin(negative + positive)
        x = shared.loc[known]
        y = raw.loc[known, column].isin(positive).astype(int)
        x_train, x_val, y_train, y_val = train_test_split(
            x, y, stratify=y, test_size=0.20, random_state=SEED,
        )
        model = XGBClassifier(
            max_depth=3, min_child_weight=10, n_estimators=200, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            random_state=SEED, n_jobs=THREADS,
        )
        model.fit(x_train, y_train)
        source_auc = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        model.fit(x, y)
        predictions[feature] = model.predict_proba(aligned)[:, 1]
        diagnostics.append({"feature": feature, "source_label": column, "n_source": len(y),
                            "n_positive": int(y.sum()), "nhis_validation_auroc": source_auc})
    return predictions, diagnostics


def train_proxies(raw, phq8, target, dictionary, proxies=PROXIES):
    shared = source_features(raw)
    aligned = shared_target(target, shared.columns.to_list())
    with threadpool_limits(limits=1):
        risk = source_score(shared, phq8, aligned, dictionary)
    predictions, diagnostics = fit_proxy_scores(raw, shared, aligned, proxies)
    diagnostics.insert(0, {"feature": "nhis_phq8", "source_label": "PHQ-8 >= 10",
                           "n_source": len(shared), "n_positive": int(phq8.sum())})
    return pd.DataFrame({"nhis_phq8": risk, **predictions}, index=target.index), pd.DataFrame(diagnostics)


def predict_period(data, features, dictionary, model, cycle):
    """Fit only on complete target cycles earlier than the validation/test cycle."""
    train = data.loc[data.cycle < cycle]
    test = data.loc[data.cycle == cycle]
    if model == "elastic_net":
        with threadpool_limits(limits=1):
            a, b = logreg_matrix(train[features], test[features], dictionary)
            probabilities, _ = model_score(a, b, train.depression, 0.01)
        return probabilities
    if model == "xgboost":
        fitted = fit_xgb(
            train[features], train.depression, None, None,
            {"max_depth": 3, "min_child_weight": 10}, n_estimators=250,
        )
        return fitted.predict_proba(test[features])[:, 1]

    categorical = [name for name in features if dictionary.get(name) == "categorical"]
    settings = {k: v for k, v in CAT_FIXED.items() if k not in ("iterations", "od_type", "od_wait")}
    fitted = CatBoostClassifier(depth=4, iterations=260, cat_features=categorical, **settings)
    fitted.fit(cat_frame(train[features], categorical), train.depression)
    return fitted.predict_proba(cat_frame(test[features], categorical))[:, 1]


def row_metrics(test, scores):
    return metrics(test.depression, scores, test.WTMEC2YR, precision_recall_metric=trapezoidal_auprc)


def replicate_factors(test, seed):
    """Resample n_h - 1 masked PSUs per stratum for a paired Rao-Wu bootstrap."""
    units = pd.MultiIndex.from_frame(test[["SDMVSTRA", "SDMVPSU"]])
    inverse, unique = pd.factorize(units)
    strata = unique.get_level_values(0)
    rng = np.random.default_rng(seed)
    factors = np.empty((REPLICATES, len(unique)))
    for stratum in strata.unique():
        indexes = np.flatnonzero(strata == stratum)
        n = len(indexes)
        if n < 2:
            raise ValueError(f"Stratum {stratum} needs at least two PSUs")
        multiplicities = rng.multinomial(n - 1, np.full(n, 1 / n), size=REPLICATES)
        factors[:, indexes] = multiplicities * (n / (n - 1))
    return factors, inverse


def replicate_auroc(labels, probabilities, factors, inverse):
    """Compute the paired-bootstrap AUROCs using one sort and tie grouping."""
    order = np.argsort(probabilities, kind="stable")
    labels = np.asarray(labels)[order]
    starts = np.r_[0, np.flatnonzero(np.diff(probabilities[order])) + 1]
    ordered_units = inverse[order]
    values = []
    for offset in range(0, len(factors), 128):
        weight = factors[offset:offset + 128, ordered_units]
        positive = np.add.reduceat(weight * labels, starts, axis=1)
        negative = np.add.reduceat(weight * (1 - labels), starts, axis=1)
        concordant = (positive * (negative.cumsum(axis=1) - 0.5 * negative)).sum(axis=1)
        values.extend(concordant / (positive.sum(axis=1) * negative.sum(axis=1)))
    return np.asarray(values)


def eligible(auc_deltas, auprc_delta, lower):
    return min(auc_deltas) > 0 and np.mean(auc_deltas) >= MIN_GAIN and auprc_delta >= 0 and lower > 0


def run(target, raw, phq8, dictionary, out):
    features = [name for name in target if name not in NOT_FEATURES]
    tests = {cycle: target.loc[target.cycle == cycle] for cycle in VALIDATION}
    jobs = [(cycle, model) for cycle in VALIDATION for model in MODELS]
    predictions = Parallel(n_jobs=min(THREADS, len(jobs)))(
        delayed(predict_period)(target, features, dictionary, model, cycle) for cycle, model in jobs
    )
    baseline = dict(zip(jobs, predictions))
    baseline_report = pd.DataFrame([
        {"cycle": cycle, "model": model, **row_metrics(tests[cycle], baseline[cycle, model])}
        for cycle, model in jobs
    ])
    mean_auc = baseline_report.groupby("model").auroc.mean()
    model = mean_auc.idxmax()
    print(f"Internal validation AUROC\n{mean_auc.to_string()}\nSelected {model}", flush=True)

    external, source_report = train_proxies(raw, phq8, target, dictionary)
    data = target.join(external)
    source_report.to_csv(out / "nhis_proxy_validation.csv", index=False)
    baseline_report.to_csv(out / "baseline_validation.csv", index=False)
    print(f"Testing {len(CANDIDATES)} single features or pairs with {model}", flush=True)
    jobs = [(cycle, names) for cycle in VALIDATION for names in CANDIDATES]
    predictions = Parallel(n_jobs=THREADS)(
        delayed(predict_period)(data, features + list(names), dictionary, model, cycle) for cycle, names in jobs
    )
    estimates = dict(zip(jobs, predictions))
    boot = {cycle: replicate_factors(tests[cycle], SEED + i) for i, cycle in enumerate(VALIDATION)}
    ref_aucs = {
        cycle: replicate_auroc(tests[cycle].depression, baseline[cycle, model], *boot[cycle])
        for cycle in VALIDATION
    }
    refs = {cycle: row_metrics(tests[cycle], baseline[cycle, model]) for cycle in VALIDATION}
    screen, details = [], []
    for names in CANDIDATES:
        auc_deltas, auprc_deltas, weighted_deltas, rep_deltas = [], [], [], []
        candidate = "+".join(names)
        for cycle in VALIDATION:
            scores = estimates[cycle, names]
            result = row_metrics(tests[cycle], scores)
            auc_deltas.append(result["auroc"] - refs[cycle]["auroc"])
            auprc_deltas.append(result["auprc"] - refs[cycle]["auprc"])
            weighted_deltas.append(result["auroc_weighted"] - refs[cycle]["auroc_weighted"])
            rep_deltas.append(replicate_auroc(tests[cycle].depression, scores, *boot[cycle]) - ref_aucs[cycle])
            details.append({"candidate": candidate, "cycle": cycle, **result,
                            "delta_auroc": auc_deltas[-1], "delta_auprc": auprc_deltas[-1]})
        lower = np.quantile(np.mean(rep_deltas, axis=0), ALPHA / len(CANDIDATES))
        screen.append({
            "candidate": candidate, "delta_auroc": np.mean(auc_deltas), "delta_auprc": np.mean(auprc_deltas),
            "delta_auroc_weighted": np.mean(weighted_deltas), "min_cycle_delta_auroc": min(auc_deltas),
            "adjusted_auroc_lower": lower, "eligible": eligible(auc_deltas, np.mean(auprc_deltas), lower),
        })
    ranking = pd.DataFrame(screen).sort_values("delta_auroc", ascending=False, ignore_index=True)
    ranking.to_csv(out / "screen.csv", index=False)
    pd.DataFrame(details).to_csv(out / "validation_folds.csv", index=False)

    # Perform final-period evaluation only after a selection is fixed.
    passed = ranking.loc[ranking.eligible, "candidate"]
    chosen = passed.iloc[0] if not passed.empty else None
    print(f"Locked selection for {FINAL_TEST}: {chosen or 'baseline'}", flush=True)
    test = target.loc[target.cycle == FINAL_TEST]
    reference = predict_period(target, features, dictionary, model, FINAL_TEST)
    ref = row_metrics(test, reference)
    final = [{"model": model, "candidate": "baseline", **ref}]
    retained = None
    if chosen:
        scores = predict_period(data, features + chosen.split("+"), dictionary, model, FINAL_TEST)
        result = row_metrics(test, scores)
        factors = replicate_factors(test, SEED + len(VALIDATION))
        delta = replicate_auroc(test.depression, scores, *factors) - replicate_auroc(
            test.depression, reference, *factors,
        )
        lower, upper = np.quantile(delta, [ALPHA / 2, 1 - ALPHA / 2])
        auc_delta = result["auroc"] - ref["auroc"]
        auprc_delta = result["auprc"] - ref["auprc"]
        keep = eligible([auc_delta], auprc_delta, lower)
        retained = chosen if keep else None
        final.append({"model": model, "candidate": chosen, **result, "delta_auroc": auc_delta,
                      "delta_auprc": auprc_delta, "auroc_lower": lower, "auroc_upper": upper, "retain": keep})
    final = pd.DataFrame(final)
    final.to_csv(out / "final_test.csv", index=False)
    report = (
        f"NHANES forward temporal validation {', '.join(VALIDATION)}; final {FINAL_TEST}\n"
        f"Baseline selection (mean AUROC):\n{mean_auc.round(5).to_string()}\n\n"
        f"Paired feature screen:\n{ranking.round(5).to_string(index=False)}\n\n"
        f"Final evaluation:\n{final.round(5).to_string(index=False)}\n\n"
        f"Retained features: {retained or 'none'}\n"
    )
    (out / "report.txt").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "nhis" / "adult22csv.zip")
    args = parser.parse_args()
    target = pd.read_csv(FEAT / "features_2005_2018.csv.gz")
    dictionary = pd.read_csv(FEAT / "feature_dictionary.csv").set_index("column").type.to_dict()
    raw, phq8 = load_adults(args.source)
    out = RESULTS / "step23_nhis_ablation"
    out.mkdir(parents=True, exist_ok=True)
    run(target, raw, phq8, dictionary, out)


if __name__ == "__main__":
    main()
