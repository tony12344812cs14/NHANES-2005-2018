"""Test additional NHIS proxy scores alongside the aerobic activity score."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes.paths import DATA, RESULTS, WORK
from nhanes.tabpfn_loco import (
    CHECKPOINT, TABPFN_VERSION, check_run_settings, fold_metrics, load_cohort,
    load_predictions, make_regressor, predict_cycle, write_csv,
)
from nhanes.tabpfn_nhis import MEASURES, PILOT_CYCLES, PROXY


EXTRA_PROXIES = {
    "social_participation_difficulty": ("SOCSCLPAR_A", (1,), (2, 3, 4)),
    "delay_care_cost": ("MEDDL12M_A", (2,), (1,)),
}


def prepare(data, dictionary_file, archive, aerobic_file, destination):
    from nhanes.nhis_ablation import train_proxies
    from nhanes.nhis_transfer import load_adults

    raw, labels = load_adults(archive)
    dictionary = pd.read_csv(dictionary_file).set_index("column").type.to_dict()
    scores, audit = train_proxies(raw, labels, data, dictionary, proxies=EXTRA_PROXIES)
    aerobic = pd.read_csv(aerobic_file, usecols=["SEQN", "cycle", PROXY])
    if not aerobic[["SEQN", "cycle"]].equals(data[["SEQN", "cycle"]]):
        raise ValueError("Step 28 aerobic scores must match this NHANES cohort")
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(aerobic.join(scores[list(EXTRA_PROXIES)]), destination / "target_proxies.csv")
    audit = audit[audit.feature.isin(EXTRA_PROXIES)]
    write_csv(audit, destination / "source_audit.csv")
    print(audit.to_string(index=False), flush=True)


def record_comparisons(data, out, baseline, aerobic_baseline):
    rows = []
    for cycle in sorted(data.cycle.unique()):
        test = data[data.cycle.eq(cycle)]
        filename = f"fold_{cycle}.csv.gz"
        original_path = baseline / filename
        aerobic_path = aerobic_baseline / filename
        if not aerobic_path.exists():
            aerobic_path = out / PROXY / filename
        if not original_path.exists() or not aerobic_path.exists():
            continue
        controls = {
            "original": fold_metrics(load_predictions(original_path, test), include_regression=False),
            "aerobic": fold_metrics(load_predictions(aerobic_path, test), include_regression=False),
        }
        for candidate in EXTRA_PROXIES:
            current = out / candidate / filename
            if not current.exists():
                continue
            metrics = fold_metrics(load_predictions(current, test), include_regression=False)
            row = {"candidate": candidate, "test_cycle": cycle, "n": len(test),
                   "phase": "pilot" if cycle in PILOT_CYCLES else "confirmation"}
            for key in MEASURES:
                row[key] = metrics[key]
                for control, estimates in controls.items():
                    row[f"{control}_{key}"] = estimates[key]
                    row[f"delta_{control}_{key}"] = metrics[key] - estimates[key]
            rows.append(row)
    if not rows:
        return None
    folds = pd.DataFrame(rows)
    groups = folds.groupby(["phase", "candidate"])
    summary = groups[[name for name in folds if name not in ("phase", "candidate", "test_cycle", "n")]].mean()
    summary.insert(0, "n_test_cycles", groups.size())
    write_csv(folds, out / "paired_folds.csv")
    write_csv(summary.reset_index(), out / "summary.csv")
    return summary


def run(data, full, categorical, inputs, args):
    score_path = args.out / "inputs" / "target_proxies.csv"
    scores = pd.read_csv(score_path)
    if not scores[["SEQN", "cycle"]].equals(data[["SEQN", "cycle"]]):
        raise ValueError("The proxy scores must match the target participants in order")
    added = [PROXY, *EXTRA_PROXIES]
    if not np.isfinite(scores[added]).all().all():
        raise ValueError("Expected a finite value for every proxy score")
    data = data.assign(**scores[added])

    check_run_settings(args.out, (*inputs, score_path), args.checkpoint, args.device)
    current = json.loads((args.out / "settings.json").read_text())
    baseline = json.loads((args.baseline / "settings.json").read_text())
    config = ["version", "torch", "device", "model", "seed", "checkpoint_sha256"]
    if any(current[name] != baseline[name] for name in config):
        raise ValueError("Use the same settings as the original full-feature TabPFN run")
    if any(current["inputs"].get(path) != digest for path, digest in baseline["inputs"].items()):
        raise ValueError("The 317 NHANES input data differ from Step 27")

    factory = lambda: make_regressor(args.device, args.checkpoint)
    for cycle in args.cycles:
        filename = f"fold_{cycle}.csv.gz"
        test = data[data.cycle.eq(cycle)]
        for candidate in args.candidates:
            out_file = args.out / candidate / filename
            prior_aerobic = args.aerobic / PROXY / filename
            if candidate == PROXY and prior_aerobic.exists():
                pred = load_predictions(prior_aerobic, test)
            elif out_file.exists():
                pred = load_predictions(out_file, test)
            else:
                columns = full + ([PROXY] if candidate == PROXY else [PROXY, candidate])
                print(f"{cycle} {candidate} using {len(columns)} predictors", flush=True)
                pred, _ = predict_cycle(data, columns, categorical, cycle, factory, batch_size=0)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                write_csv(pred, out_file)
            result = fold_metrics(pred, include_regression=False)
            print(f"{cycle} {candidate} AUROC {result['auroc']:.5f} | AP {result['auprc']:.5f}", flush=True)
            record_comparisons(data, args.out, args.baseline, args.aerobic / PROXY)
    summary = record_comparisons(data, args.out, args.baseline, args.aerobic / PROXY)
    if summary is not None:
        print(summary.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=WORK / "features")
    parser.add_argument("--nhis", type=Path, default=DATA / "nhis" / "adult22csv.zip")
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--baseline", type=Path, default=RESULTS / "step27_tabpfn_317")
    parser.add_argument("--aerobic", type=Path, default=RESULTS / "step28_tabpfn_nhis")
    parser.add_argument("--out", type=Path, default=RESULTS / "step29_tabpfn_nhis_proxies")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cycles", nargs="+", default=PILOT_CYCLES)
    parser.add_argument("--candidates", nargs="+", choices=[PROXY, *EXTRA_PROXIES], default=tuple(EXTRA_PROXIES))
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    data, full, categorical, inputs = load_cohort(args.feature_dir)
    if args.prepare:
        prepare(data, inputs[1], args.nhis, args.aerobic / "inputs" / "target.csv", args.out / "inputs")
        return
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"This experiment uses tabpfn=={TABPFN_VERSION}")
    if set(args.cycles) - set(data.cycle.unique()):
        parser.error("Use known NHANES cycles")
    run(data, full, categorical, inputs, args)


if __name__ == "__main__":
    main()
