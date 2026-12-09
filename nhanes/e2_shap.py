"""Explain the ensemble rank score by permuting groups of NHANES features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from nhanes.e2_analysis import MODEL_NAME, OUTPUT, baseline_scores, check_tabpfn_baseline, fit_elastic, ranks, tabpfn_prediction
from nhanes.paths import DATA, WORK
from nhanes.tabpfn_loco import CHECKPOINT, SEED, load_cohort, write_csv


MODULE_GROUPS = {
    "demographics_resources": ("DEMO", "HIQ", "HOQ", "OCQ"),
    "diet": ("DR1TOT", "DBQ"),
    "body_measures_pressure": ("WHQ", "BMX", "BPX"),
    "laboratory": ("ALB_CR", "BIOPRO", "CBC", "COT", "GHB", "GLU", "HDL", "PFAS", "TCHOL", "TRIGLY"),
    "conditions_and_history": ("CDQ", "DIQ", "KIQ_U", "MCQ", "RHQ"),
    "health_function_sleep": ("HSQ", "HUQ", "PFQ", "SLQ"),
    "substance_use_medication": ("DUQ", "RXQ_RX"),
}
DERIVED_GROUPS = {
    "demographics_resources": (
        "hours_worked", "not_working_reason", "born_us", "years_in_us", "insurance_type", "fam_income_cat",
        "hh_income_cat", "hh_ref_age_cat", "hh_ref_edu3", "hh_spouse_edu3", "hh_ref_marital3",
        "acasi_english", "military_service",
    ),
    "diet": ("shellfish_times", "fish_times", "tap_water_source", "DBQ223U"),
    "conditions_and_history": (
        "htn_dx", "htn_med", "chol_checked", "chol_dx", "chol_med", "chol_last_checked", "diabetes_status",
        "insulin", "diabetes_pills", "asthma_current", "thyroid_current", "bronchitis_current", "liver_current",
        "urine_leak_amount", "arthritis_type", "irregular_period_reason",
    ),
    "health_function_sleep": (
        "pf_difficulty_count", "pf_severe_count", "pf_notdo_count", "sleep_hours", "usual_care_place",
        "healthcare_visits",
    ),
    "substance_use_medication": (
        "smoking_status", "cigs_per_day", "alcohol_freq", "drinks_per_day", "binge_freq", "heavy_drinking_ever",
        "nicotine_5d", "home_smoke_inside", "time_to_first_cig",
    ),
}


def group_indices(dictionary, features):
    module_to_group = {module: i for i, modules in enumerate(MODULE_GROUPS.values()) for module in modules}
    groups = dictionary.loc[features, "module"].map(module_to_group)
    indices = {key: i for i, key in enumerate(MODULE_GROUPS)}
    for group, derived in DERIVED_GROUPS.items():
        groups.loc[groups.index.intersection(derived)] = indices[group]
    if groups.isna().any() or groups.nunique() != len(MODULE_GROUPS):
        raise ValueError(f"Incomplete feature grouping: {groups.index[groups.isna()].tolist()}")
    return groups.to_numpy(dtype=int)


def reference_ranks(scores, reference):
    """Fractional midpoint ranks over a fixed, label-free reference cohort."""
    anchor = np.sort(reference)
    left = np.searchsorted(anchor, scores, side="left")
    right = np.searchsorted(anchor, scores, side="right")
    return np.clip((left + right + 1) / (2 * len(anchor)), 0, 1)


def path_probes(samples, backgrounds, groups, rng):
    patches, paths = [], []
    for background in backgrounds:
        order = rng.permutation(groups.max() + 1)
        for path in (order, order[::-1]):
            mask = np.argsort(path)[groups] < np.arange(1, len(path))[:, None]
            mixed = np.where(mask[None, :, :], samples[:, None, :], background)
            patches.append(mixed.reshape(-1, samples.shape[1]))
            paths.append(path)
    return np.vstack([samples, backgrounds, *patches]), paths


def path_contributions(scores, paths, n, k):
    predicted = scores[:n]
    baselines = scores[n:n + k]
    d = len(paths[0])
    middle = scores[n + k:].reshape(len(paths), n, d - 1)
    effects = np.zeros((len(paths), n, d))
    for i, path in enumerate(paths):
        full = np.column_stack([np.full(n, baselines[i // 2]), middle[i], predicted])
        effects[i][:, path] = np.diff(full, axis=1)
    return effects, predicted, baselines.mean()


def explain(data, features, categorical, dictionary, cycle, args):
    rng = np.random.default_rng(SEED + int(cycle[:4]))
    train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
    held_out = rng.choice(len(test), args.samples, replace=False)
    background_rows = rng.choice(len(train), args.backgrounds, replace=False)
    samples = test.iloc[held_out][features].to_numpy(dtype=float)
    backgrounds = train.iloc[background_rows][features].to_numpy(dtype=float)
    groups = group_indices(dictionary, features)
    probes, paths = path_probes(samples, backgrounds, groups, rng)
    probes = pd.DataFrame(probes, columns=features)
    fixed_tabpfn, fixed_elastic, source = baseline_scores(test, cycle)
    print(f"{cycle}: scoring {len(probes):,} feature-group permutations", flush=True)
    tabpfn = tabpfn_prediction(train, probes, features, categorical, args.checkpoint, args.device, args.batch_size)
    elastic = fit_elastic(train, probes, features, dictionary.type.to_dict())
    if not (np.isfinite(tabpfn).all() and np.isfinite(elastic).all()):
        raise ValueError("Expected finite predictions for every feature permutation")
    combined = (reference_ranks(tabpfn, fixed_tabpfn) + reference_ranks(elastic, fixed_elastic)) / 2
    saved = ((ranks(fixed_tabpfn) + ranks(fixed_elastic)) / (2 * len(test)))[held_out]
    effects, prediction, base = path_contributions(combined, paths, len(samples), len(backgrounds))
    contribution = effects.mean(axis=0)
    np.testing.assert_allclose(base + contribution.sum(axis=1), prediction, atol=1e-12, rtol=0)
    # Refit/checkpoint and dtype differences may shift a held-out rank slightly.
    drift = float(np.max(np.abs(prediction - saved)))
    if drift > 0.01:
        raise ValueError(f"{MODEL_NAME} explanation fails held-out score check in {cycle} (max percentile error {drift:.4g})")
    block_ranks = [np.abs(part.mean(axis=0)).mean(axis=0) for part in np.array_split(effects, 2, axis=0)]
    consistency = float(spearmanr(*block_ranks).statistic)
    checks = {"cycle": cycle, "n_explained": len(samples), "n_backgrounds": len(backgrounds),
              "elastic_reference": source, "max_rank_percentile_difference": drift,
              "max_additivity_error": float(np.max(np.abs(base + contribution.sum(axis=1) - prediction))),
              "rank_agreement_between_background_blocks": consistency}
    importance = pd.DataFrame({"cycle": cycle, "group": list(MODULE_GROUPS),
                               "n_features": np.bincount(groups), "mean_abs_shap": np.abs(contribution).mean(axis=0)})
    return importance, checks


def group_summary(folds):
    return (
        folds.groupby(["group", "n_features"], as_index=False)
        .agg(mean_abs_shap=("mean_abs_shap", "mean"), cycles=("cycle", "nunique"))
        .sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    )


def plot_importance(folds, report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    order = report.group.tolist()
    labels = {
        "demographics_resources": "Demographics and resources",
        "diet": "Diet",
        "body_measures_pressure": "Body measurements and blood pressure",
        "laboratory": "Laboratory tests",
        "conditions_and_history": "Medical conditions and history",
        "health_function_sleep": "Health, functioning and sleep",
        "substance_use_medication": "Substance use and medication",
    }
    positions = np.arange(len(order))
    ax.barh(positions, report.mean_abs_shap, color="#7eb9af", height=0.55, label="Mean over cycles")
    ax.scatter(folds.mean_abs_shap, folds.group.map(dict(zip(order, positions))),
               color="#193548", alpha=0.65, s=20, label="Held-out cycle", zorder=3)
    ax.set_yticks(positions, [labels[name] for name in order])
    ax.invert_yaxis()
    ax.set(title=f"{MODEL_NAME} feature group importance", xlabel=f"Mean absolute SHAP contribution to {MODEL_NAME} rank (0–1)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "shap_group_importance.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", nargs="+")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--backgrounds", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.samples < 1 or args.backgrounds < 2 or args.backgrounds % 2:
        parser.error("Use a positive sample count and an even number of at least two backgrounds")
    data, features, categorical, inputs = load_cohort(WORK / "features")
    check_tabpfn_baseline(args.checkpoint, inputs)
    cycles = args.cycles or sorted(data.cycle.unique())
    if set(cycles) - set(data.cycle.unique()) or len(set(cycles)) != len(cycles):
        parser.error("Use distinct NHANES cycles")
    dictionary = pd.read_csv(inputs[1]).set_index("column")
    args.out.mkdir(parents=True, exist_ok=True)
    folds, checks = [], []
    for cycle in cycles:
        importance, audit = explain(data, features, categorical, dictionary, cycle, args)
        folds.append(importance)
        checks.append(audit)
        table = pd.concat(folds, ignore_index=True)
        report = group_summary(table)
        write_csv(table, args.out / "shap_group_folds.csv")
        write_csv(report, args.out / "shap_group_summary.csv")
        write_csv(pd.DataFrame(checks), args.out / "shap_fold_checks.csv")
        print(report.round(5).to_string(index=False), flush=True)
    plot_importance(table, report, args.out)


if __name__ == "__main__":
    main()
