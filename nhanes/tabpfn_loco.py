"""Evaluate TabPFN-3.5 Regressor on the 317-feature NHANES LOCO cohort."""

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, roc_auc_score

from nhanes.metrics import trapezoidal_auprc
from nhanes.paths import DATA, RESULTS, WORK


TABPFN_VERSION = "9.2.0"
CHECKPOINT = "tabpfn-v3.5-20260909.safetensors"
SEED = 42
IDENTITY = ["SEQN", "cycle", "PHQ9", "depression", "WTMEC2YR"]
METRICS = ["auroc", "auroc_weighted", "auprc", "phq9_mae", "phq9_rmse"]


def load_cohort(feature_dir):
    file = feature_dir / "features_2005_2018.csv.gz"
    dictionary_file = feature_dir / "feature_dictionary.csv"
    data = pd.read_csv(file)
    dictionary = pd.read_csv(dictionary_file).set_index("column").type
    features = [name for name in data if name in dictionary.index]
    if len(features) != 317 or set(features).intersection(IDENTITY):
        raise ValueError("Expected 317 predictors from the original feature dictionary")
    if not data.SEQN.is_unique or data[IDENTITY].isna().any().any():
        raise ValueError("The cohort must have one complete set of identifiers and outcomes per participant")
    if not data.PHQ9.between(0, 27).all() or not data.depression.eq(data.PHQ9.ge(10)).all():
        raise ValueError("The PHQ-9 total and PHQ-9 >= 10 label disagree")
    if data.cycle.nunique() != 7 or not data.groupby("cycle").depression.nunique().eq(2).all():
        raise ValueError("Expected seven NHANES cycles containing both classes")
    categorical = [name for name in features if dictionary[name] == "categorical"]
    return data, features, categorical, (file, dictionary_file)


def tabpfn_frame(data, features, categorical):
    """Preserve missing values and the pipeline's -1 category for inapplicable answers."""
    frame = data[features].astype(float)
    for name in categorical:
        frame[name] = frame[name].astype("Int64").astype("category")
    return frame


def predict_context(x_train, y_train, x_test, factory, batch_size):
    import torch

    model = factory()
    model.fit(x_train, y_train.astype(float))
    chunk = min(batch_size or len(x_test), len(x_test))
    while True:
        try:
            score = np.concatenate([
                np.asarray(model.predict(x_test.iloc[start:start + chunk], output_type="mean"))
                for start in range(0, len(x_test), chunk)
            ])
            break
        except torch.cuda.OutOfMemoryError:
            if chunk <= 64:
                raise
        # Clear the failed prediction's allocations after leaving its exception scope.
        chunk = max(64, chunk // 2)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Retrying prediction with {chunk} test rows per batch", flush=True)
    if score.shape != (len(x_test),) or not np.isfinite(score).all():
        raise ValueError("Invalid TabPFN predictions")
    return score, chunk


def predict_cycle(data, features, categorical, cycle, factory, batch_size):
    is_test = data.cycle.eq(cycle)
    train, test = data.loc[~is_test], data.loc[is_test]
    x_train = tabpfn_frame(train, features, categorical)
    x_test = tabpfn_frame(test, features, categorical)
    score, chunk = predict_context(x_train, train.PHQ9, x_test, factory, batch_size)
    return test[IDENTITY].assign(score=score), chunk


def fold_metrics(predictions, *, include_regression=True):
    y = predictions.depression
    score = predictions.score
    result = {
        "auroc": roc_auc_score(y, score),
        "auroc_weighted": roc_auc_score(y, score, sample_weight=predictions.WTMEC2YR),
        "auprc": trapezoidal_auprc(y, score),
        "n": len(predictions), "n_positive": int(y.sum()),
    }
    if include_regression:
        result["phq9_mae"] = mean_absolute_error(predictions.PHQ9, score)
        result["phq9_rmse"] = root_mean_squared_error(predictions.PHQ9, score)
    return result


def write_csv(table, path):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        table.to_csv(temporary, index=False, compression="gzip" if path.suffix == ".gz" else None)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_run_settings(out, inputs, checkpoint, device):
    settings = {
        "version": TABPFN_VERSION, "torch": version("torch"), "model": "TabPFN-3.5 Regressor",
        "seed": SEED, "device": device,
        "inputs": {file.name: fingerprint(file) for file in inputs},
        "checkpoint": checkpoint.name if checkpoint else CHECKPOINT,
        "checkpoint_sha256": fingerprint(checkpoint) if checkpoint else None,
    }
    manifest = out / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings and any(out.rglob("fold_*.csv.gz")):
        raise ValueError(f"{out} was created with different settings. Use another --out directory")
    manifest.write_text(json.dumps(settings, indent=2) + "\n")


def load_predictions(path, test, *, float_precision=None):
    predictions = pd.read_csv(path, float_precision=float_precision)
    if list(predictions.SEQN) != list(test.SEQN) or not np.isfinite(predictions.score).all():
        raise ValueError(f"Saved predictions do not match the held-out participants in {path}")
    for column in ("cycle", "PHQ9", "depression"):
        if not np.array_equal(predictions[column], test[column]):
            raise ValueError(f"Saved {column} values do not match the cohort in {path}")
    return predictions


def run(data, features, categorical, cycles, out, factory, batch_size):
    for cycle in cycles:
        path = out / f"fold_{cycle}.csv.gz"
        if path.exists():
            predictions = load_predictions(path, data.loc[data.cycle.eq(cycle)])
        else:
            print(f"{cycle} training on {int(data.cycle.ne(cycle).sum()):,} participants", flush=True)
            predictions, chunk = predict_cycle(data, features, categorical, cycle, factory, batch_size)
            write_csv(predictions, path)
            print(f"{cycle} scored {len(predictions):,} participants in batches of {chunk}", flush=True)
        result = fold_metrics(predictions)
        print(f"{cycle} AUROC {result['auroc']:.5f} | AUPRC {result['auprc']:.5f}", flush=True)

    fold_data = []
    for cycle in sorted(data.cycle.unique()):
        path = out / f"fold_{cycle}.csv.gz"
        if path.exists():
            fold_data.append((cycle, load_predictions(path, data.loc[data.cycle.eq(cycle)])))
    folds = pd.DataFrame([{"test_cycle": cycle, **fold_metrics(pred)} for cycle, pred in fold_data])
    write_csv(folds, out / "metrics.csv")
    if len(folds) == data.cycle.nunique():
        predictions = pd.concat([pred for _, pred in fold_data], ignore_index=True)
        write_csv(predictions, out / "predictions.csv.gz")
        summary = folds[METRICS].agg(["mean", "std"])
        summary_csv = summary.rename_axis("statistic").reset_index()
        write_csv(summary_csv, out / "summary.csv")
        print(f"Average and standard deviation over seven cycles\n{summary.round(5).to_string()}", flush=True)


def make_regressor(device, checkpoint):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    overrides = {"model_path": checkpoint} if checkpoint else {}
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5, device=device, random_state=SEED, show_progress_bar=True, **overrides,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=WORK / "features")
    parser.add_argument("--out", type=Path, default=RESULTS / "step24_tabpfn_317")
    parser.add_argument("--checkpoint", type=Path, help="Path of the authorized TabPFN-3.5 checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cycles", nargs="+", help="Evaluate a subset of outer cycles")
    parser.add_argument("--batch-size", type=int, default=0, help="Test batch size, 0 means all")
    parser.add_argument("--check-data", action="store_true", help="Validate the cohort without loading weights")
    args = parser.parse_args()
    data, features, categorical, inputs = load_cohort(args.feature_dir)
    print(f"NHANES {len(data):,} adults, {len(features)} predictors ({len(categorical)} categorical), "
          f"{int(data.depression.sum()):,} PHQ-9 positives", flush=True)
    if args.check_data:
        tabpfn_frame(data, features, categorical)
        print(data.groupby("cycle").depression.agg(n="size", positive="sum").to_string())
        return

    cycles = sorted(data.cycle.unique()) if args.cycles is None else list(dict.fromkeys(args.cycles))
    if set(cycles) - set(data.cycle.unique()) or args.batch_size < 0:
        parser.error("Use known NHANES cycles and a nonnegative batch size")
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"This experiment uses tabpfn=={TABPFN_VERSION}")
    standard_checkpoint = DATA / "tabpfn" / CHECKPOINT
    checkpoint = args.checkpoint or (standard_checkpoint if standard_checkpoint.is_file() else None)
    if checkpoint and not checkpoint.is_file():
        parser.error(f"Checkpoint is not a file: {checkpoint}")

    from tabpfn.errors import TabPFNLicenseError

    args.out.mkdir(parents=True, exist_ok=True)
    check_run_settings(args.out, inputs, checkpoint, args.device)
    try:
        run(data, features, categorical, cycles, args.out, lambda: make_regressor(args.device, checkpoint),
            args.batch_size)
    except TabPFNLicenseError as exc:
        parser.exit(2, f"TabPFN-3.5 checkpoint authorization required.\n{exc}\n")


if __name__ == "__main__":
    main()
