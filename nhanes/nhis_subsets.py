"""Compare PHQ-8 scores learned from subsets of NHIS 2022 (step 26)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from nhanes.loco import FEAT, NOT_FEATURES, SEED, logreg_matrix, metrics
from nhanes.nhis_ablation import ALPHA, FINAL_TEST, VALIDATION, replicate_auroc, replicate_factors
from nhanes.nhis_transfer import TARGET_CS, load_source, model_score, shared_target, source_score
from nhanes.paths import DATA, RESULTS, THREADS


DRAW_SEEDS = tuple(range(SEED, SEED + 3))
NHANES_FRACTIONS = (0.1, 1.0)
RANDOM_FRACTIONS = {"random_10": 0.1, "random_25": 0.25, "random_50": 0.5}
DOMAIN_COLUMNS = [
    "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "DMDMARTL", "INDFMPIR",
    "HSD010", "HUQ071", "htn_dx", "MCQ010", "smoking_status", "HOQ065",
]
BASELINE = "nhanes_only"
FULL_SOURCE = "nhis_all"
SIMILAR_SOURCE = "similar_50"
POLICIES = (BASELINE, FULL_SOURCE, *RANDOM_FRACTIONS, SIMILAR_SOURCE)
MEASURES = ["auroc", "auprc", "auroc_weighted", "brier"]


def sample_target(train, fraction, seed):
    if fraction == 1:
        return train
    return train.groupby(["cycle", "depression"], group_keys=False).sample(frac=fraction, random_state=seed)


def choose_small_c(target, features, dictionary):
    """Tune one baseline setting on a period earlier than any subset comparison."""
    earlier = target[target.cycle < "2011-12"]
    validation = target[target.cycle == "2011-12"]
    aucs = {c: [] for c in TARGET_CS}
    with threadpool_limits(limits=1):
        for seed in DRAW_SEEDS:
            train = sample_target(earlier, 0.1, seed)
            a, b = logreg_matrix(train[features], validation[features], dictionary)
            for c in TARGET_CS:
                score, _ = model_score(a, b, train.depression, c)
                aucs[c].append(roc_auc_score(validation.depression, score))
    return max(TARGET_CS, key=lambda c: np.mean(aucs[c]))


def random_indices(source, labels, seed):
    """Nested sample sizes within PHQ-8, age and sex strata."""
    strata = pd.DataFrame({
        "age": pd.cut(source.RIDAGEYR, [19, 39, 59, 80]),
        "sex": source.RIAGENDR.fillna(0), "label": labels,
    })
    rng = np.random.default_rng(seed)
    groups = [
        rng.permutation(group.index.to_numpy())
        for _, group in strata.groupby(["label", "age", "sex"], observed=True)
    ]
    return {
        name: np.sort(np.concatenate([group[:round(fraction * len(group))] for group in groups]))
        for name, fraction in RANDOM_FRACTIONS.items()
    }


def similarity_indices(source, labels, earlier, dictionary):
    """Rank NHIS rows by resemblance to earlier NHANES covariates."""
    domain = pd.concat([source[DOMAIN_COLUMNS], earlier[DOMAIN_COLUMNS]], ignore_index=True)
    is_nhanes = np.arange(len(domain)) >= len(source)
    design, source_design = logreg_matrix(domain, source[DOMAIN_COLUMNS], dictionary)
    classifier = LogisticRegression(class_weight="balanced", max_iter=400, random_state=SEED)
    classifier.fit(design, is_nhanes)
    similarity = classifier.predict_proba(source_design)[:, 1]
    groups = pd.DataFrame({"similarity": similarity, "label": labels}).sort_values(
        "similarity", ascending=False, kind="stable",
    ).groupby("label")
    selected = np.sort(np.concatenate([group.index[:round(len(group) * 0.5)] for _, group in groups]))
    return selected, float(similarity[selected].mean()), float(similarity.mean())


def source_predictions(target, source, labels, dictionary):
    """Train the full and random NHIS scores once, independent of NHANES labels."""
    aligned = shared_target(target, source.columns.to_list())
    scores, audit = {}, []
    selections = {(FULL_SOURCE, SEED): source.index}
    for seed in DRAW_SEEDS:
        selections.update({(name, seed): indexes for name, indexes in random_indices(source, labels, seed).items()})
    with threadpool_limits(limits=1):
        for (name, seed), indexes in selections.items():
            scores[name, seed] = source_score(source.loc[indexes], labels.loc[indexes], aligned, dictionary)
            audit.append({"policy": name, "seed": seed, "n_nhis": len(indexes),
                          "n_nhis_positive": int(labels.loc[indexes].sum())})
    return aligned, scores, audit


def evaluate(target, scores, features, dictionary, cycle, fraction, c, policies):
    """Compare the same earlier NHANES training sample and test participants."""
    earlier = target[target.cycle < cycle]
    test = target[target.cycle == cycle]
    rows, predictions = [], {}
    for seed in DRAW_SEEDS if fraction < 1 else (SEED,):
        train = sample_target(earlier, fraction, seed)
        with threadpool_limits(limits=1):
            a, b = logreg_matrix(train[features], test[features], dictionary)
            reference, _ = model_score(a, b, train.depression, c)
            batch = [(BASELINE, seed, reference)]
            for policy in policies:
                if policy == BASELINE:
                    continue
                source_seeds = DRAW_SEEDS if fraction == 1 and policy in RANDOM_FRACTIONS else (seed,)
                for draw in source_seeds:
                    source_seed = draw if policy in RANDOM_FRACTIONS else SEED
                    external = scores[policy, source_seed]
                    train_score = external[train.index]
                    mean = train_score.mean()
                    scale = train_score.std() or 1.0
                    test_score = (external[test.index] - mean) / scale
                    score, _ = model_score(
                        np.column_stack([a, (train_score - mean) / scale]),
                        np.column_stack([b, test_score]), train.depression, c,
                    )
                    batch.append((policy, draw, score))
        for policy, draw, score in batch:
            predictions[policy, draw] = score
            rows.append({"cycle": cycle, "nhanes_fraction": fraction, "policy": policy, "seed": draw,
                         "n_nhanes": len(train), "C": c, **metrics(test.depression, score, test.WTMEC2YR)})
    print(f"{cycle} | NHANES {fraction:.0%} | {len(rows)} fits complete", flush=True)
    return rows, predictions


def final_intervals(test, results, chosen):
    """Paired masked-PSU bootstrap across the fixed final comparisons."""
    factors = replicate_factors(test, SEED + len(VALIDATION))
    comparisons = [(FULL_SOURCE, BASELINE), ("selected", BASELINE), ("selected", FULL_SOURCE)]
    tail = ALPHA / (2 * len(NHANES_FRACTIONS) * len(comparisons))
    rows = []
    for fraction, (metrics_rows, predictions) in zip(NHANES_FRACTIONS, results):
        points = pd.DataFrame(metrics_rows).groupby("policy")[MEASURES].mean()
        names = [BASELINE, FULL_SOURCE, chosen[fraction]]
        boot = {
            policy: np.mean([
                replicate_auroc(test.depression, score, *factors)
                for (name, _), score in predictions.items() if name == policy
            ], axis=0)
            for policy in names
        }
        for policy, reference in comparisons:
            policy = chosen[fraction] if policy == "selected" else policy
            lower, upper = np.quantile(boot[policy] - boot[reference], [tail, 1 - tail])
            change = points.loc[policy] - points.loc[reference]
            rows.append({"nhanes_fraction": fraction, "policy": policy, "reference": reference,
                         "delta_auroc": change.auroc, "delta_ap": change.auprc,
                         "delta_weighted_auroc": change.auroc_weighted,
                         "adjusted_lower": lower, "adjusted_upper": upper})
    return pd.DataFrame(rows)


def run(target, source, labels, dictionary, out):
    features = [name for name in target if name not in NOT_FEATURES]
    regularization = {0.1: choose_small_c(target, features, dictionary), 1.0: 0.01}
    aligned, source_scores, audit = source_predictions(target, source, labels, dictionary)
    print(f"Fixed NHANES regularization {regularization}. Trained {len(source_scores)} NHIS scores.", flush=True)

    by_cycle = {}
    with threadpool_limits(limits=1):
        for cycle in (*VALIDATION, FINAL_TEST):
            indexes, selected, overall = similarity_indices(source, labels, aligned[target.cycle < cycle], dictionary)
            similar = source_score(source.loc[indexes], labels.loc[indexes], aligned, dictionary)
            by_cycle[cycle] = {**source_scores, (SIMILAR_SOURCE, SEED): similar}
            audit.append({"cycle": cycle, "policy": SIMILAR_SOURCE, "seed": SEED, "n_nhis": len(indexes),
                          "n_nhis_positive": int(labels.loc[indexes].sum()),
                          "mean_domain_score_selected": selected, "mean_domain_score_full": overall})

    validation = Parallel(n_jobs=THREADS)(
        delayed(evaluate)(target, by_cycle[cycle], features, dictionary, cycle, fraction,
                          regularization[fraction], POLICIES)
        for cycle in VALIDATION for fraction in NHANES_FRACTIONS
    )
    validation_folds = pd.DataFrame([row for rows, _ in validation for row in rows])
    means = (validation_folds.groupby(["nhanes_fraction", "policy", "cycle"])[MEASURES].mean()
             .groupby(level=["nhanes_fraction", "policy"]).mean())
    partial = means[means.index.get_level_values("policy").isin((*RANDOM_FRACTIONS, SIMILAR_SOURCE))]
    chosen = {fraction: partial.loc[fraction].auroc.idxmax() for fraction in NHANES_FRACTIONS}
    print(f"Locked partial policies before {FINAL_TEST}: {chosen}", flush=True)

    final = Parallel(n_jobs=min(THREADS, len(NHANES_FRACTIONS)))(
        delayed(evaluate)(target, by_cycle[FINAL_TEST], features, dictionary, FINAL_TEST, fraction,
                          regularization[fraction], (BASELINE, FULL_SOURCE, chosen[fraction]))
        for fraction in NHANES_FRACTIONS
    )
    final_folds = pd.DataFrame([row for rows, _ in final for row in rows])
    final_means = final_folds.groupby(["nhanes_fraction", "policy"])[MEASURES].mean()
    test = target[target.cycle == FINAL_TEST]
    intervals = final_intervals(test, final, chosen)
    pd.DataFrame(audit).to_csv(out / "nhis_selection.csv", index=False)
    validation_folds.to_csv(out / "validation_folds.csv", index=False)
    means.to_csv(out / "validation_summary.csv")
    final_folds.to_csv(out / "final_test_draws.csv", index=False)
    final_means.to_csv(out / "final_test.csv")
    intervals.to_csv(out / "paired_final_differences.csv", index=False)
    report = (
        f"Earlier NHANES training; validation periods {', '.join(VALIDATION)}; final {FINAL_TEST}\n"
        f"Validation averages:\n{means.round(5).to_string()}\n\n"
        f"Selected partial NHIS policies: {chosen}\n"
        f"Final test ({len(test):,} adults):\n{final_means.round(5).to_string()}\n\n"
        f"Paired AUROC and AP differences:\n{intervals.round(5).to_string(index=False)}\n"
    )
    (out / "report.txt").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "nhis" / "adult22csv.zip")
    args = parser.parse_args()
    target = pd.read_csv(FEAT / "features_2005_2018.csv.gz")
    dictionary = pd.read_csv(FEAT / "feature_dictionary.csv").set_index("column").type.to_dict()
    source, labels = load_source(args.source)
    out = RESULTS / "step26_nhis_subsets"
    out.mkdir(parents=True, exist_ok=True)
    run(target, source, labels, dictionary, out)


if __name__ == "__main__":
    main()
