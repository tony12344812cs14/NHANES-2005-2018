"""Test whether borrowing KNHANES coefficients improves NHANES LOCO (step 21)."""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from nhanes import knhanes
from nhanes.loco import FEAT, NOT_FEATURES, SEED, logreg_matrix, metrics
from nhanes.paths import RESULTS, ROOT, THREADS

FRACTIONS = (0.10, 0.25, 1.0)
STRENGTHS = (0.0, 0.25, 0.5, 1.0)
TARGET_CS = (0.01, 0.1)
SOURCE_C = 0.01
L1_RATIO = 0.5


def fit_centered_logreg(X, y, center, c, *, max_iter=800):
    """Fit class-balanced logistic regression, penalizing departures from center.

    beta = center + positive - negative, with both parts constrained nonnegative.
    The intercept is free. With a zero center this is the usual elastic net.
    """
    n, d = X.shape
    y = np.asarray(y, dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Each training sample must contain both PHQ-9 classes")
    weight = compute_sample_weight("balanced", y) / n
    offset = X @ center
    l1 = L1_RATIO / (c * n)
    l2 = (1 - L1_RATIO) / (c * n)

    def loss_and_gradient(parts):
        deviation = parts[:d] - parts[d:2 * d]
        z = X @ deviation + offset + parts[-1]
        # For binary y, this is the stable logistic loss for either class.
        loss = weight @ np.logaddexp(0, (1 - 2 * y) * z)
        loss += l1 * parts[:-1].sum() + 0.5 * l2 * (deviation @ deviation)
        error = weight * (expit(z) - y)
        gradient = X.T @ error + l2 * deviation
        return loss, np.r_[gradient + l1, -gradient + l1, error.sum()]

    result = minimize(loss_and_gradient, np.zeros(2 * d + 1), jac=True,
                      method="L-BFGS-B", bounds=[(0, None)] * (2 * d) + [(None, None)],
                      options={"maxiter": max_iter, "ftol": 1e-11, "gtol": 1e-6})
    if not result.success:
        raise RuntimeError(f"Elastic net did not converge: {result.message}")
    beta = center + result.x[:d] - result.x[d:2 * d]
    return beta, result.x[-1]


def design(train, test, source, transferable, other, dictionary):
    """Encode all rows in NHANES training units and fit the Korean prior."""
    common_tr, common_eval = logreg_matrix(
        train[transferable],
        pd.concat([test[transferable], source[transferable]], ignore_index=True), dictionary,
    )
    common_te, common_kr = np.split(common_eval, [len(test)])
    korean_beta, _ = fit_centered_logreg(common_kr, source.depression, np.zeros(common_kr.shape[1]), SOURCE_C)
    extra_tr, extra_te = logreg_matrix(train[other], test[other], dictionary)
    prior = np.r_[korean_beta, np.zeros(extra_tr.shape[1])]
    return np.column_stack([common_tr, extra_tr]), np.column_stack([common_te, extra_te]), prior


def predict(Xtr, ytr, Xte, prior, c, strength):
    beta, intercept = fit_centered_logreg(Xtr, ytr, strength * prior, c)
    return expit(Xte @ beta + intercept)


def evaluate_cycle(target, source, cycle, fraction, seed, transferable, other, dictionary, quick):
    train = target[target.cycle != cycle]
    test = target[target.cycle == cycle]
    if fraction < 1:
        train = train.groupby(["cycle", "depression"], group_keys=False).sample(
            frac=fraction, random_state=seed,
        )

    # Only the available target training sample participates in inner selection.
    validation_cycles = sorted(train.cycle.unique())
    if quick:
        validation_cycles = validation_cycles[:1]
    # Put the zero-strength candidates first so ties favor NHANES alone.
    inner_scores = {(c, strength): [] for strength in STRENGTHS for c in TARGET_CS}
    with threadpool_limits(limits=1):
        for val_cycle in validation_cycles:
            tr = train[train.cycle != val_cycle]
            va = train[train.cycle == val_cycle]
            Xtr, Xva, prior = design(tr, va, source, transferable, other, dictionary)
            for params, scores in inner_scores.items():
                score = predict(Xtr, tr.depression, Xva, prior, *params)
                scores.append(roc_auc_score(va.depression, score))

        mean_auc = {params: np.mean(scores) for params, scores in inner_scores.items()}
        baseline_params = max(((c, 0.0) for c in TARGET_CS), key=mean_auc.__getitem__)
        transfer_params = max(mean_auc, key=mean_auc.__getitem__)
        Xtr, Xte, prior = design(train, test, source, transferable, other, dictionary)
        baseline = predict(Xtr, train.depression, Xte, prior, *baseline_params)
        transfer = baseline if transfer_params == baseline_params else predict(
            Xtr, train.depression, Xte, prior, *transfer_params,
        )

    records = []
    for model, params, score in [("nhanes", baseline_params, baseline), ("knhanes_transfer", transfer_params, transfer)]:
        records.append({"model": model, "test_cycle": cycle, "fraction": fraction, "seed": seed,
                        "n_train": len(train), "C": params[0], "strength": params[1],
                        "inner_auroc": mean_auc[params],
                        **metrics(test.depression, score, test.WTMEC2YR)})
    strength = transfer_params[1]
    predictions = test[["SEQN", "cycle", "depression", "WTMEC2YR"]].assign(
        fraction=fraction, seed=seed, transfer_strength=strength,
        nhanes_score=baseline, transfer_score=transfer,
    )
    print(f"{cycle} | {fraction:.0%} | seed {seed} | strength {strength:g} | "
          f"AUROC {records[0]['auroc']:.4f} -> {records[1]['auroc']:.4f}", flush=True)
    return records, predictions


def run(target, source, dictionary, selected, transferable, out, quick=False, fractions=FRACTIONS):
    other = [name for name in selected if name not in transferable]
    cycles = sorted(target.cycle.unique())
    if len(cycles) < 3:
        raise ValueError("At least three NHANES cycles are needed for nested LOCO")
    if quick:
        cycles = cycles[:1]
    tasks = [(cycle, fraction, seed) for cycle in cycles for fraction in fractions
             for seed in ((SEED,) if quick or fraction == 1 else range(SEED, SEED + 3))]
    results = Parallel(n_jobs=1 if quick else THREADS)(
        delayed(evaluate_cycle)(target, source, cycle, fraction, seed, transferable, other, dictionary, quick)
        for cycle, fraction, seed in tasks
    )
    scores = pd.DataFrame([record for records, _ in results for record in records])
    preds = pd.concat([p for _, p in results], ignore_index=True)
    paired = scores.pivot(index=["fraction", "test_cycle", "seed"], columns="model",
                          values=["auroc", "auroc_weighted", "auprc", "brier"])
    deltas = paired.xs("knhanes_transfer", axis=1, level="model") - paired.xs("nhanes", axis=1, level="model")
    # Average the repeated training draws within each test cycle first.
    per_cycle = deltas.groupby(level=["fraction", "test_cycle"]).mean()
    model_means = (scores.groupby(["fraction", "model", "test_cycle"])[["auroc", "auroc_weighted", "auprc"]]
                   .mean().groupby(level=["fraction", "model"]).mean())

    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "metrics.csv", index=False)
    preds.to_csv(out / "predictions.csv.gz", index=False)
    per_cycle.to_csv(out / "paired_deltas.csv")
    report = ("Mean over held-out NHANES cycles (each draw averaged within cycle)\n"
              f"{model_means.to_string(float_format='%.4f')}\n\n"
              "Mean paired difference (KNHANES transfer minus NHANES only)\n"
              f"{per_cycle.groupby(level='fraction').mean().to_string(float_format='%.4f')}\n")
    (out / "report.txt").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", choices=["k114", "full"], default="k114")
    parser.add_argument("--fractions", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--quick", action="store_true", help="check one outer and one inner fold")
    args = parser.parse_args()

    required = [FEAT / "features_2005_2018.csv.gz", FEAT / "feature_dictionary.csv",
                *(knhanes.KDATA / f"hn{year % 100:02d}_all.sas7bdat" for year in knhanes.YEARS)]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.exit(2, "Missing inputs (set NHANES_WORK and KNHANES_DATA):\n" + "\n".join(missing) + "\n")

    target = pd.read_csv(required[0])
    dictionary = pd.read_csv(required[1]).set_index("column").type.to_dict()
    source = knhanes.load()
    mapping = pd.read_csv(ROOT / "docs" / "knhanes_mapping.csv")
    shared = mapping.loc[mapping.years == "both"]
    selected = shared.feature.tolist() if args.features == "k114" else [c for c in target if c not in NOT_FEATURES]
    transferable = shared.loc[shared.match == "exact", "feature"].tolist()
    print(f"NHANES {len(target):,} rows, KNHANES {len(source):,} rows; "
          f"{len(selected)} NHANES features, {len(transferable)} with transferable coefficients", flush=True)
    out = RESULTS / "step21_knhanes_transfer" / args.features
    if args.quick:
        out /= "quick"
    run(target, source, dictionary, selected, transferable, out, args.quick, args.fractions)


if __name__ == "__main__":
    main()
