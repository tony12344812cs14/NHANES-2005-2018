"""Reproduce the Step 32 presentation Q&A experiments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes.e2_analysis import (
    OUTPUT as STEP31, add_comparison, baseline_scores, check_tabpfn_baseline, fit_elastic, ranks,
    save_comparisons, tabpfn_prediction,
)
from nhanes.e2_shap import MODULE_GROUPS, group_indices
from nhanes.e2_threshold_loco import evaluate, summarize as summarize_screening
from nhanes.paths import DATA, REPORTS, RESULTS, WORK
from nhanes.tabpfn_loco import CHECKPOINT, IDENTITY, check_run_settings, load_cohort, load_predictions, write_csv


OUTPUT = REPORTS / "step32_qa_followup"
CACHE = RESULTS / "step32_qa_followup"
WITHOUT_GROUP = "without_health_function_sleep"
EXAM_GROUPS = "body_measures_pressure_and_laboratory"
MEASURED_ONLY = "measured_exam_and_laboratory_only"
FULL = "full_317"


def feature_sets(features, metadata, include_exam_groups):
    group_names = np.asarray(list(MODULE_GROUPS))[group_indices(metadata, features)]
    is_group_one = group_names == "health_function_sleep"
    if is_group_one.sum() != 22:
        raise ValueError("R5's health, function and sleep group must contain 22 features")
    cases = {WITHOUT_GROUP: [name for name, removed in zip(features, is_group_one) if not removed]}
    if include_exam_groups:
        is_exam = np.isin(group_names, ["body_measures_pressure", "laboratory"])
        if is_exam.sum() != 90:
            raise ValueError("R5's body measurements and laboratory groups must contain 90 features")
        cases[EXAM_GROUPS] = [name for name, kept in zip(features, is_exam) if kept]
        # WHQ belongs to the SHAP body-measures group but is a weight-history questionnaire.
        cases[MEASURED_ONLY] = [name for name in cases[EXAM_GROUPS] if metadata.at[name, "module"] != "WHQ"]
        if len(cases[MEASURED_ONLY]) != 65:
            raise ValueError("Expected 65 measured exam and lab fields after excluding WHQ")
    return cases


def ablation(data, features, categorical, metadata, inputs, args):
    check_tabpfn_baseline(args.checkpoint, inputs)
    cases = feature_sets(features, metadata, args.objective_only)
    dictionary = metadata.type.to_dict()
    threshold = float(pd.read_csv(STEP31 / "threshold_loco_final_cutoff.csv").threshold_percentile.iloc[0])
    screening, records = [], []
    cycles = sorted(data.cycle.unique())
    for case, columns in cases.items():
        cache = CACHE / case
        cache.mkdir(parents=True, exist_ok=True)
        check_run_settings(cache, inputs, args.checkpoint, args.device)
        kept_categorical = [name for name in categorical if name in columns]
        for cycle in cycles:
            train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
            path = cache / f"fold_{cycle}.csv.gz"
            if not path.is_file():
                print(f"{case} {cycle}: fitting both branches on {len(columns)} features", flush=True)
                regressor = tabpfn_prediction(train, test, columns, kept_categorical,
                                              args.checkpoint, args.device, args.batch_size)
                linear = fit_elastic(train, test, columns, dictionary)
                write_csv(test[IDENTITY].assign(score=regressor, elastic=linear), path)
            candidate = load_predictions(path, test, float_precision="round_trip")
            tabpfn, elastic, source = baseline_scores(test, cycle)
            add_comparison(records, test, case, candidate.score, candidate.elastic, (tabpfn, elastic), source)
            _, _, score, reference, _ = records[-1]
            reference_and_candidate = [(case, score)]
            if case == WITHOUT_GROUP:
                reference_and_candidate.insert(0, (FULL, reference))
            for name, values in reference_and_candidate:
                percentile = ranks(values) / len(test)
                metrics, _ = evaluate(test.assign(percentile=percentile), threshold)
                screening.append({"case": name, "cycle": cycle, "threshold_percentile": threshold, **metrics})
            print(f"{case} {cycle}: predictions paired", flush=True)

    save_comparisons(records, args.out, "ablation")
    screen_folds = pd.DataFrame(screening)
    screen_summary = pd.concat([summarize_screening(folds).assign(case=case, threshold_percentile=threshold)
                                for case, folds in screen_folds.groupby("case")], ignore_index=True)
    write_csv(screen_folds, args.out / "ablation_screen_folds.csv")
    write_csv(screen_summary, args.out / "ablation_screen_summary.csv")

    r2 = pd.read_csv(STEP31 / "feature_set_loco.csv").set_index("cycle")
    reduced = pd.read_csv(args.out / "ablation_folds.csv").query("case == @WITHOUT_GROUP").set_index("cycle")
    pd.testing.assert_series_equal(reduced.n, r2.loc[reduced.index, "n"])
    np.testing.assert_allclose(reduced.baseline_auroc, r2.loc[reduced.index, "auroc_317"], atol=1e-5, rtol=0)
    full, dang = r2[["auroc_317", "auroc_paper1_86"]].mean()
    without = reduced.auroc.mean()
    decomposition = pd.DataFrame([{
        "auroc_317": full, "auroc_295": without, "auroc_dang_86": dang, "total_gain": full - dang,
        "from_group_1": full - without, "from_other_new_features": without - dang,
        "group_1_share": (full - without) / (full - dang),
    }])
    write_csv(decomposition, args.out / "ablation_decomposition.csv")
    print(decomposition.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="experiment", required=True)
    ablation_parser = commands.add_parser("ablation", help="Refit both branches on reduced feature sets")
    ablation_parser.add_argument("--objective-only", action="store_true",
                                 help="Also run the exam/lab groups and the measured-only subset")
    ablation_parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    ablation_parser.add_argument("--device", default="cuda:0")
    ablation_parser.add_argument("--batch-size", type=int, default=0)
    smotenc_parser = commands.add_parser("smotenc", help="Compare category-aware and original SMOTE")
    for command in (ablation_parser, smotenc_parser):
        command.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    data, features, categorical, inputs = load_cohort(WORK / "features")
    metadata = pd.read_csv(inputs[1]).set_index("column", verify_integrity=True)
    if args.experiment == "ablation":
        ablation(data, features, categorical, metadata, inputs, args)
    else:
        from nhanes.qa_smotenc import run_smotenc

        run_smotenc(data, features, categorical, metadata.type.to_dict(), args.out)


if __name__ == "__main__":
    main()
