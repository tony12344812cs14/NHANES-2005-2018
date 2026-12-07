"""Explain the original Step 8 PHQ-9 regressor by permutation SHAP on held-out rows."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes.paths import REPORTS, RESULTS


SEED = 42
MODEL_VERSION = "9.2.0"


def load_bundle(bundle):
    data = pd.read_csv(bundle / "data.csv.gz")
    groups = json.loads((bundle / "columns.json").read_text())
    categorical = groups["categorical"]
    features = categorical + groups["continuous"]
    if len(data) != 36_259 or len(features) != 86 or len(set(features)) != 86:
        raise ValueError("Expected the original Step 8 bundle with 36,259 people and 86 unique features")
    if (set(data.fold.unique()) != set(range(10)) or not data.SEQN.is_unique or data.SEQN.hasnans
            or not data.phq9.isin(range(28)).all() or not data.depression.eq(data.phq9.ge(10)).all()):
        raise ValueError("Step 8 participant IDs, ten fold IDs, or PHQ-9 labels failed validation")
    if set(features) & {"SEQN", "fold", "depression", "phq9"}:
        raise ValueError("Step 8 identifiers, folds, and outcomes cannot be model inputs")
    X = data[features].astype(float)
    for name in categorical:
        X[name] = X[name].astype("Int64").astype("category")
    return data, X, categorical


def permutation_shap(predict, X, background, rng):
    """Sample complete feature paths and their reversals from training reference rows.

    The paired paths estimate interventional Shapley values. All features participate, including
    categorical inputs. `predict` is a callable returning one PHQ-9 estimate per row.
    """
    n, d = X.shape
    predicted = predict(X)
    base_scores = predict(background)
    contributions = np.zeros((n, d))
    for reference, start in zip(background, base_scores):
        order = rng.permutation(d)
        for path in (order, order[::-1]):
            mask = np.argsort(path)[None, :] < np.arange(1, d)[:, None]
            mixed = np.where(mask[None, :, :], X[:, None, :], reference)
            middle = predict(mixed.reshape(-1, d)).reshape(n, d - 1) if d > 1 else np.empty((n, 0))
            steps = np.column_stack([np.full(n, start), middle, predicted])
            contributions[:, path] += np.diff(steps, axis=1)
    base = float(base_scores.mean())
    return contributions / (2 * len(background)), predicted, base


def prediction_function(model, X, categorical, batch_size):
    """Restore the Step 8 pandas feature types and retry prediction in smaller batches on OOM."""
    import torch

    category_types = {name: X[name].dtype for name in categorical}

    def predict(rows):
        nonlocal batch_size
        parts = []
        offset = 0
        while offset < len(rows):
            batch = pd.DataFrame(rows[offset:offset + batch_size], columns=X.columns)
            for name, dtype in category_types.items():
                batch[name] = batch[name].astype(dtype)
            try:
                parts.append(np.asarray(model.predict(batch), dtype=float))
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                print(f"Retrying TabPFN predict with batch size {batch_size}", flush=True)
            else:
                offset += len(batch)
        return np.concatenate(parts)

    return predict


def explain_fold(data, X, categorical, fold, args, model_class):
    from scipy.stats import spearmanr

    train = data.fold != fold
    test_idx = np.flatnonzero(~train)
    rng = np.random.default_rng(SEED + fold)
    sample = rng.choice(test_idx, min(len(test_idx), args.samples), replace=False)
    reference = rng.choice(np.flatnonzero(train), args.pairs, replace=False)
    kwargs = {"model_path": args.model_path} if args.model_path else {}
    model = model_class(device=args.device, random_state=SEED, **kwargs).fit(X.loc[train], data.loc[train, "phq9"].astype(float))
    predict = prediction_function(model, X, categorical, args.batch_size)
    values = X.iloc[sample].to_numpy(dtype=float, na_value=np.nan)
    background = X.iloc[reference].to_numpy(dtype=float, na_value=np.nan)
    # Check the refitted model against the Step 8 predictions before the slow SHAP computation.
    # 0.005 PHQ-9 points allows GPU floating-point differences between runs.
    original = args.reference / f"fold{fold}.csv"
    max_reference_difference = None
    if original.is_file():
        original_score = pd.read_csv(original).set_index("SEQN").score
        expected = data.SEQN.iloc[sample].map(original_score).to_numpy()
        refitted = predict(values)
        np.testing.assert_allclose(refitted, expected, atol=5e-3, rtol=1e-5)
        max_reference_difference = float(np.abs(refitted - expected).max())
    # Independent background blocks give a descriptive check on Monte Carlo rank stability.
    estimates = [permutation_shap(predict, values, part, rng) for part in np.array_split(background, 2) if len(part)]
    weights = [len(part) for part in np.array_split(background, 2) if len(part)]
    shap = np.average([phi for phi, _, _ in estimates], axis=0, weights=weights)
    base = float(np.average([base for _, _, base in estimates], weights=weights))
    predicted = estimates[0][1]
    np.testing.assert_allclose(base + shap.sum(axis=1), predicted, atol=1e-6, rtol=0)

    stability = None
    if len(estimates) == 2:
        a, b = [np.mean(np.abs(phi), axis=0) for phi, _, _ in estimates]
        stability = float(spearmanr(a, b).statistic)
    report = {"fold": fold, "n_train": int(train.sum()), "n_explained": len(sample),
              "background_mean_prediction": base, "rank_agreement_between_permutation_blocks": stability,
              "step8_predictions_checked": original.is_file(), "max_step8_difference_phq9": max_reference_difference,
              "max_additivity_error_phq9": float(np.abs(base + shap.sum(axis=1) - predicted).max())}
    importance = pd.DataFrame({"feature": X.columns, "mean_abs_shap_phq9": np.abs(shap).mean(axis=0), "fold": fold})
    importance["rank"] = importance.mean_abs_shap_phq9.rank(ascending=False, method="min").astype(int)
    print(f"Fold {fold}: {len(sample)} held-out rows, Step 8 reference checked: {original.is_file()}", flush=True)
    return importance, report


def write_results(out, folds, checks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fold_table = pd.concat(folds, ignore_index=True)
    summary = fold_table.groupby("feature").agg(
        mean_abs_shap_phq9=("mean_abs_shap_phq9", "mean"),
        sd_across_folds=("mean_abs_shap_phq9", "std"),
        top10_folds=("rank", lambda rank: rank.le(10).sum()),
    ).sort_values("mean_abs_shap_phq9", ascending=False)
    summary["rank"] = np.arange(1, len(summary) + 1)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "feature_importance.csv")
    fold_table.to_csv(out / "importance_by_fold.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "fold_checks.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    top = summary.head(12).iloc[::-1]
    ax.barh(top.index, top.mean_abs_shap_phq9, color="#2e6c70", xerr=top.sd_across_folds.fillna(0), capsize=2)
    ax.set(title="TabPFN-3.5 Regressor", xlabel="Mean absolute permutation SHAP (PHQ-9 points)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe5eb")
    fig.supxlabel(f"{len(folds)} held-out Step 8 fold(s). Error bars show SD across folds.", fontsize=9)
    fig.savefig(out / "shap_importance.png", dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(os.environ.get("STEP8_BUNDLE", RESULTS / "step8_bundle")))
    original_out = Path(os.environ.get("STEP8_OUT", RESULTS / "step8_out"))
    parser.add_argument("--reference", type=Path, default=original_out / "tabpfn_reg")
    parser.add_argument("--out", type=Path, default=REPORTS / "step22_tabpfn_shap")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(10), default=list(range(10)))
    parser.add_argument("--samples", type=int, default=16, help="held-out rows sampled per fold")
    parser.add_argument("--pairs", type=int, default=8, help="background rows, each with a path and its reversal")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if min(args.samples, args.pairs, args.batch_size) < 1:
        parser.error("--samples, --pairs, and --batch-size must be positive")
    for name in ("data.csv.gz", "columns.json"):
        if not (args.bundle / name).is_file():
            parser.error(f"Missing original Step 8 bundle file {args.bundle / name}")

    import torch
    from tabpfn import TabPFNRegressor

    if version("tabpfn") != MODEL_VERSION:
        parser.error(f"Step 8 ran with tabpfn=={MODEL_VERSION}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use the GPU execution environment or explicitly set --device cpu")
    data, X, categorical = load_bundle(args.bundle)
    tables, checks = [], []
    for fold in sorted(set(args.folds)):
        table, check = explain_fold(data, X, categorical, fold, args, TabPFNRegressor)
        tables.append(table)
        checks.append(check)
    write_results(args.out, tables, checks)
    print(f"TabPFN SHAP saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
