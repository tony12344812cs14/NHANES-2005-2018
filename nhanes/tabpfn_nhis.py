"""Evaluate the NHIS aerobic activity proxy with TabPFN-3.5 Regressor."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes.paths import DATA, RESULTS, WORK
from nhanes.tabpfn_loco import (
    CHECKPOINT, TABPFN_VERSION, check_run_settings, fold_metrics, load_cohort, load_predictions,
    make_regressor, predict_cycle, write_csv,
)


PILOT_CYCLES = ("2005-06", "2011-12", "2017-18")
PROXY = "insufficient_aerobic_activity"
MEASURES = ("auroc", "auprc", "auroc_weighted")


def prepare(data, archive, destination):
    from nhanes.nhis_ablation import PROXIES, fit_proxy_scores
    from nhanes.nhis_transfer import load_adults, shared_target, source_features

    raw, _ = load_adults(archive)
    shared = source_features(raw)
    aligned = shared_target(data, shared.columns.to_list())
    scores, audit = fit_proxy_scores(raw, shared, aligned, {PROXY: PROXIES[PROXY]})
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(data[["SEQN", "cycle"]].assign(**scores), destination / "target.csv")
    diagnostics = pd.DataFrame(audit)
    write_csv(diagnostics, destination / "source_audit.csv")
    print(diagnostics.to_string(index=False), flush=True)


def comparisons(data, out, baseline):
    rows = []
    for cycle in sorted(data.cycle.unique()):
        filename = f"fold_{cycle}.csv.gz"
        candidate = out / PROXY / filename
        reference = baseline / filename
        if not candidate.is_file() or not reference.is_file():
            continue
        test = data.loc[data.cycle.eq(cycle)]
        a = fold_metrics(load_predictions(candidate, test), include_regression=False)
        b = fold_metrics(load_predictions(reference, test), include_regression=False)
        row = {"test_cycle": cycle, "mode": PROXY, "reference": "step24_317", "n": len(test)}
        for key in MEASURES:
            row[key] = a[key]
            row[f"reference_{key}"] = b[key]
            row[f"delta_{key}"] = a[key] - b[key]
        rows.append(row)
    if not rows:
        return None
    paired = pd.DataFrame(rows)
    numeric = [name for name in paired if name not in ("test_cycle", "mode", "reference", "n")]
    groups = paired.groupby(["mode", "reference"])
    summary = groups[numeric].mean()
    summary.insert(0, "n_test_cycles", groups.size())
    write_csv(paired, out / "paired_folds.csv")
    write_csv(summary.reset_index(), out / "summary.csv")
    return summary


def run(data, full, categorical, inputs, args):
    score_path = args.out / "inputs" / "target.csv"
    scores = pd.read_csv(score_path)
    if not scores[["SEQN", "cycle"]].equals(data[["SEQN", "cycle"]]):
        raise ValueError("The proxy scores must match the NHANES participants in order")
    if not np.isfinite(scores[PROXY]).all():
        raise ValueError("The proxy scores must be complete")
    data = data.assign(**{PROXY: scores[PROXY]})

    check_run_settings(args.out, (*inputs, score_path), args.checkpoint, args.device)
    current = json.loads((args.out / "settings.json").read_text())
    original = json.loads((args.baseline / "settings.json").read_text())
    config = ["version", "torch", "device", "model", "seed", "checkpoint_sha256"]
    if any(current[name] != original[name] for name in config):
        raise ValueError("Use the same TabPFN configuration as the 317-column baseline")
    if any(current["inputs"].get(path) != digest for path, digest in original["inputs"].items()):
        raise ValueError("The NHANES feature inputs differ from the 317-column baseline")

    directory = args.out / PROXY
    directory.mkdir(parents=True, exist_ok=True)
    factory = lambda: make_regressor(args.device, args.checkpoint)
    for cycle in args.cycles:
        path = directory / f"fold_{cycle}.csv.gz"
        if path.exists():
            predictions = load_predictions(path, data.loc[data.cycle.eq(cycle)])
        else:
            predictions, _ = predict_cycle(data, full + [PROXY], categorical, cycle, factory, batch_size=0)
            write_csv(predictions, path)
        metrics = fold_metrics(predictions, include_regression=False)
        print(f"{cycle} AUROC {metrics['auroc']:.5f} | AUPRC {metrics['auprc']:.5f}", flush=True)
    summary = comparisons(data, args.out, args.baseline)
    if summary is not None:
        print(summary.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=WORK / "features")
    parser.add_argument("--nhis", type=Path, default=DATA / "nhis" / "adult22csv.zip")
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--baseline", type=Path, default=RESULTS / "step24_tabpfn_317")
    parser.add_argument("--out", type=Path, default=RESULTS / "step25_tabpfn_nhis")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cycles", nargs="+", default=PILOT_CYCLES)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    data, full, categorical, inputs = load_cohort(args.feature_dir)
    if args.prepare:
        prepare(data, args.nhis, args.out / "inputs")
        return
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"This experiment uses tabpfn=={TABPFN_VERSION}")
    if set(args.cycles) - set(data.cycle.unique()):
        parser.error("Use known NHANES cycles")
    run(data, full, categorical, inputs, args)


if __name__ == "__main__":
    main()
