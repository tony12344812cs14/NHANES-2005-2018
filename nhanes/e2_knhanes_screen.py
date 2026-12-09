"""Forward screening and confirmation of KNHANES features for TabPFN-EN."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes.e2_analysis import (
    KNHANES_PROXIES, METRICS, OUTPUT, add_comparison, baseline_scores, check_tabpfn_baseline, fit_elastic,
    load_knhanes_proxies, ranks, save_comparisons, tabpfn_prediction,
)
from nhanes.paths import DATA, REPORTS, RESULTS, WORK
from nhanes.tabpfn_loco import CHECKPOINT, IDENTITY, fingerprint, fold_metrics, load_cohort, load_predictions, write_csv


SCREEN_CYCLE = "2011-12"
VALIDATION_CYCLE = "2015-16"
CONFIRMATION_CYCLE = "2017-18"
SHORTLIST_SIZE = 4


def candidate_scores(train, test, features, categorical, dictionary, extra, cache, args):
    case = "+".join(extra) or "baseline"
    cycle = test.cycle.iloc[0]
    destination = cache / case / f"fold_{cycle}.csv.gz"
    if not destination.is_file():
        print(f"{cycle} {case}: fitting on {len(train):,} earlier observations", flush=True)
        tabpfn = tabpfn_prediction(train, test, features + list(extra), categorical,
                                   args.checkpoint, args.device, args.batch_size)
        elastic = fit_elastic(train, test, features, dictionary, extra=extra)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_csv(test[IDENTITY].assign(score=tabpfn, elastic=elastic), destination)
    prediction = load_predictions(destination, test)
    if not np.isfinite(prediction.elastic).all():
        raise ValueError(f"Nonfinite Elastic Net predictions in {destination}")
    return prediction.score.to_numpy(), prediction.elastic.to_numpy()


def score_metrics(test, predictions):
    score = (ranks(predictions[0]) + ranks(predictions[1])) / 2
    return fold_metrics(test.assign(score=score), include_regression=False)


def evaluate(train, test, features, categorical, dictionary, extra, cache, baseline, args):
    candidate = candidate_scores(train, test, features, categorical, dictionary, extra, cache, args)
    before, after = score_metrics(test, baseline), score_metrics(test, candidate)
    row = {"case": "+".join(extra), "cycle": test.cycle.iloc[0], "n_train": len(train), "n_test": len(test)}
    for name in METRICS:
        row.update({f"baseline_{name}": before[name], name: after[name], f"delta_{name}": after[name] - before[name]})
    print(f"{row['cycle']} {row['case']}: ΔAUROC {row['delta_auroc']:+.5f}, ΔAUPRC {row['delta_auprc']:+.5f}", flush=True)
    return row


def rank_candidates(rows):
    ranked = rows.groupby("case", as_index=False).agg(
        mean_delta_auroc=("delta_auroc", "mean"), min_delta_auroc=("delta_auroc", "min"),
        mean_delta_auprc=("delta_auprc", "mean"), development_cycles=("cycle", "nunique"),
    )
    ranked["eligible"] = ranked.min_delta_auroc.gt(0) & ranked.mean_delta_auprc.ge(0)
    return ranked.sort_values(["mean_delta_auroc", "mean_delta_auprc", "case"],
                              ascending=[False, False, True], ignore_index=True)


def select(data, features, categorical, dictionary, cache, args):
    split = {cycle: (data.loc[data.cycle.lt(cycle)], data.loc[data.cycle.eq(cycle)])
             for cycle in (SCREEN_CYCLE, VALIDATION_CYCLE)}
    controls = {}

    def scores(cycle, extra):
        train, test = split[cycle]
        if cycle not in controls:
            controls[cycle] = candidate_scores(train, test, features, categorical, dictionary, (), cache, args)
        return evaluate(train, test, features, categorical, dictionary, extra, cache, controls[cycle], args)

    screen = []
    for name in KNHANES_PROXIES:
        screen.append(scores(SCREEN_CYCLE, (name,)))
        write_csv(pd.DataFrame(screen).sort_values("delta_auroc", ascending=False), args.out / "screen.csv")
    shortlist = rank_candidates(pd.DataFrame(screen)).head(SHORTLIST_SIZE).case.tolist()
    print(f"Advancing to {VALIDATION_CYCLE}: {', '.join(shortlist)}", flush=True)
    development = [row for row in screen if row["case"] in shortlist]
    for name in shortlist:
        development.append(scores(VALIDATION_CYCLE, (name,)))
    singles = rank_candidates(pd.DataFrame(development))
    qualified = singles.loc[singles.eligible, "case"].tolist()
    if len(qualified) >= 2:
        pair = tuple(qualified[:2])
        development.extend(scores(cycle, pair) for cycle in (SCREEN_CYCLE, VALIDATION_CYCLE))
    development = pd.DataFrame(development)
    ranked = rank_candidates(development)
    qualified = ranked.loc[ranked.eligible, "case"]
    choice = qualified.iloc[0] if not qualified.empty else ranked.case.iloc[0]
    ranked["selected"] = ranked.case.eq(choice)
    write_csv(development, args.out / "development_folds.csv")
    write_csv(ranked, args.out / "development_summary.csv")
    print(f"Locked before {CONFIRMATION_CYCLE}: {choice} (eligible: {not qualified.empty})", flush=True)
    return tuple(choice.split("+"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxies", type=Path, default=REPORTS / "step19_knhanes_proxy/proxies.csv.gz")
    parser.add_argument("--out", type=Path, default=OUTPUT / "knhanes_screen")
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()
    data, features, categorical, inputs = load_cohort(WORK / "features")
    check_tabpfn_baseline(args.checkpoint, inputs)
    dictionary = pd.read_csv(inputs[1]).set_index("column").type.to_dict()
    data = load_knhanes_proxies(data, args.proxies)
    cache = RESULTS / "step31_e2_analyses/knhanes_screen_forward" / fingerprint(args.proxies)
    args.out.mkdir(parents=True, exist_ok=True)
    selected = select(data, features, categorical, dictionary, cache, args)
    train = data.loc[data.cycle.lt(CONFIRMATION_CYCLE)]
    test = data.loc[data.cycle.eq(CONFIRMATION_CYCLE)]
    tabpfn, elastic, source = baseline_scores(test, CONFIRMATION_CYCLE)
    candidate = candidate_scores(train, test, features, categorical, dictionary, selected, cache, args)
    records = []
    add_comparison(records, test, "+".join(selected), *candidate, (tabpfn, elastic), source)
    save_comparisons(records, args.out, "confirmation")


if __name__ == "__main__":
    main()
