"""Compare feature and training-row uses of NHIS on matched TabPFN periods."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes.paths import DATA, RESULTS, WORK
from nhanes.tabpfn_loco import (
    CHECKPOINT, IDENTITY, TABPFN_VERSION, check_run_settings, fold_metrics, load_cohort, load_predictions,
    make_regressor, predict_context, tabpfn_frame, write_csv,
)


PILOT_CYCLES = ("2005-06", "2011-12", "2017-18")
PROXY = "insufficient_aerobic_activity"
SCORE = "nhis_phq8"
BASE44 = "nhanes_44"
POOLED = "pooled_44"
MODES = (SCORE, PROXY, BASE44, POOLED)
MEASURES = ("auroc", "auprc", "auroc_weighted")


def prepare(data, dictionary_file, archive, destination):
    """Build the shared feature and source-score inputs without the GPU environment."""
    from nhanes import io as nio
    from nhanes.nhis_ablation import PROXIES, train_proxies
    from nhanes.nhis_transfer import load_adults, shared_target, source_features

    raw, phq8_positive = load_adults(archive)
    source = source_features(raw)
    aligned = shared_target(data, source.columns.to_list())
    dictionary = pd.read_csv(dictionary_file).set_index("column").type.to_dict()
    scores, audit = train_proxies(raw, phq8_positive, data, dictionary, proxies={PROXY: PROXIES[PROXY]})
    source["phq8"] = raw[[f"PHQ8{i}_A" for i in range(1, 9)]].sub(1).sum(axis=1)

    dpq = nio.load("DPQ", nio.CYCLES_2005_2018, ["DPQ090"])
    dpq["cycle"] = dpq.cycle.str.slice(0, 5) + dpq.cycle.str.slice(-2)
    linked = data[["SEQN", "cycle", "PHQ9"]].merge(dpq, on=["SEQN", "cycle"], how="left", validate="one_to_one")
    ninth_item = nio.clean_codes(linked.DPQ090, missing=(7, 9))
    if not ninth_item.isin([0, 1, 2, 3]).all():
        raise ValueError("Every NHANES participant must have a valid ninth PHQ item")
    phq8 = linked.PHQ9 - ninth_item
    if not source.phq8.between(0, 24).all() or not phq8.between(0, 24).all():
        raise ValueError("PHQ-8 totals must be between 0 and 24")
    target = pd.concat([data[["SEQN", "cycle"]], aligned, scores], axis=1).assign(phq8=phq8)

    destination.mkdir(parents=True, exist_ok=True)
    write_csv(target, destination / "target.csv")
    write_csv(source, destination / "source.csv")
    write_csv(audit, destination / "source_audit.csv")
    print(f"Prepared {len(target):,} NHANES and {len(source):,} NHIS adults with {aligned.shape[1]} shared features",
          flush=True)
    print(audit.to_string(index=False), flush=True)


def fit_arm(mode, cycle, data, aligned, source, full, common, categorical, factory):
    test_mask = data.cycle.eq(cycle)
    if mode in (SCORE, PROXY):
        covariates = data
        features = full + [mode]
        labels = data.loc[~test_mask, "PHQ9"]
    else:
        covariates = aligned
        features = common
        labels = aligned.loc[~test_mask, "phq8"]
    train = covariates.loc[~test_mask, features]
    if mode == POOLED:
        train = pd.concat([train, source[features]], ignore_index=True)
        labels = pd.concat([labels, source.phq8], ignore_index=True)
    cats = [name for name in features if name in categorical]
    x_train = tabpfn_frame(train, features, cats)
    x_test = tabpfn_frame(covariates.loc[test_mask], features, cats)
    print(f"{cycle} {mode} using {len(train):,} training rows and {len(features)} predictors", flush=True)
    scores, _ = predict_context(x_train, labels, x_test, factory, batch_size=0)
    return data.loc[test_mask, IDENTITY].assign(score=scores)


def comparisons(data, out, baseline):
    rows = []
    refs = {SCORE: "step27_317", PROXY: "step27_317", POOLED: BASE44}
    for cycle in sorted(data.cycle.unique()):
        test = data.loc[data.cycle.eq(cycle)]
        for mode, reference in refs.items():
            filename = f"fold_{cycle}.csv.gz"
            candidate_file = out / mode / filename
            reference_file = (baseline if reference == "step27_317" else out / reference) / filename
            if not candidate_file.exists() or not reference_file.exists():
                continue
            candidate = load_predictions(candidate_file, test)
            control = load_predictions(reference_file, test)
            a = fold_metrics(candidate, include_regression=False)
            b = fold_metrics(control, include_regression=False)
            row = {"test_cycle": cycle, "mode": mode, "reference": reference, "n": len(test)}
            for key in MEASURES:
                row[key] = a[key]
                row[f"reference_{key}"] = b[key]
                row[f"delta_{key}"] = a[key] - b[key]
            rows.append(row)
    if not rows:
        return
    contrasts = pd.DataFrame(rows)
    numeric = [name for name in contrasts if name not in ("test_cycle", "mode", "reference", "n")]
    summary = contrasts.groupby(["mode", "reference"])[numeric].mean()
    summary.insert(0, "n_test_cycles", contrasts.groupby(["mode", "reference"]).size())
    write_csv(contrasts, out / "paired_folds.csv")
    write_csv(summary.reset_index(), out / "summary.csv")
    return summary


def run(data, full, categorical, inputs, out, baseline, cycles, modes, device, checkpoint):
    target_path = out / "inputs" / "target.csv"
    source_path = out / "inputs" / "source.csv"
    source = pd.read_csv(source_path)
    aligned = pd.read_csv(target_path)
    if not aligned[["SEQN", "cycle"]].equals(data[["SEQN", "cycle"]]):
        raise ValueError("The prepared NHIS scores must match the complete NHANES cohort in order")
    common = [name for name in source if name != "phq8"]
    data = data.assign(**aligned[[SCORE, PROXY]])
    if len(common) != 44 or not set(common) <= set(full):
        raise ValueError("Expected the 44 verified shared features")
    if not np.isfinite(data[[SCORE, PROXY]]).all().all():
        raise ValueError("The external model scores must be complete")

    check_run_settings(out, (*inputs, target_path, source_path), checkpoint, device)
    current = json.loads((out / "settings.json").read_text())
    original = json.loads((baseline / "settings.json").read_text())
    config = ["version", "torch", "device", "model", "seed", "checkpoint_sha256"]
    if any(current[name] != original[name] for name in config):
        raise ValueError("Use the same TabPFN version, checkpoint and settings as Step 27")
    if any(current["inputs"].get(path) != digest for path, digest in original["inputs"].items()):
        raise ValueError("The NHANES feature inputs differ from Step 27")

    factory = lambda: make_regressor(device, checkpoint)
    for cycle in cycles:
        for mode in modes:
            directory = out / mode
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"fold_{cycle}.csv.gz"
            if not path.exists():
                result = fit_arm(mode, cycle, data, aligned, source, full, common, categorical, factory)
                write_csv(result, path)
            else:
                result = load_predictions(path, data.loc[data.cycle.eq(cycle)])
            metrics = fold_metrics(result, include_regression=False)
            print(f"{cycle} {mode} AUROC {metrics['auroc']:.5f} | AP {metrics['auprc']:.5f}", flush=True)
            comparisons(data, out, baseline)
    summary = comparisons(data, out, baseline)
    if summary is not None:
        print(summary.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=WORK / "features")
    parser.add_argument("--nhis", type=Path, default=DATA / "nhis" / "adult22csv.zip")
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--baseline", type=Path, default=RESULTS / "step27_tabpfn_317")
    parser.add_argument("--out", type=Path, default=RESULTS / "step28_tabpfn_nhis")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cycles", nargs="+", default=PILOT_CYCLES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    data, full, categorical, inputs = load_cohort(args.feature_dir)
    if args.prepare:
        prepare(data, inputs[1], args.nhis, args.out / "inputs")
        return
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"This experiment uses tabpfn=={TABPFN_VERSION}")
    if set(args.cycles) - set(data.cycle.unique()):
        parser.error("Use known NHANES cycles")
    run(data, full, categorical, inputs, args.out, args.baseline,
        args.cycles, args.modes, args.device, args.checkpoint)


if __name__ == "__main__":
    main()
