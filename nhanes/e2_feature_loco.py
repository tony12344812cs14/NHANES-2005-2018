"""Compare TabPFN-EN on the Step 3 paper1 features and the 317-feature main result."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from nhanes.e2_analysis import MODEL_NAME, OUTPUT, check_tabpfn_baseline, fit_elastic, ranks, tabpfn_prediction
from nhanes.paths import DATA, RESULTS, WORK
from nhanes.tabpfn_loco import CHECKPOINT, IDENTITY, fingerprint, load_cohort, load_predictions, write_csv


def load_paper1(data, path):
    from nhanes.paper1 import paper1_table

    predictors, dictionary = paper1_table(path)
    if len(dictionary) != 86 or set(dictionary).intersection(IDENTITY):
        raise ValueError("Expected the 86 paper1 predictors in the original Step 3 table")
    labels = pd.read_csv(path, usecols=["SEQN", "depression"]).set_index("SEQN", verify_integrity=True)
    aligned_labels = labels.depression.reindex(data.SEQN)
    if aligned_labels.isna().any() or not np.array_equal(aligned_labels.eq("Depressed"), data.depression):
        raise ValueError("The paper1 table must cover all main-cohort participants with the same depression outcome")
    paper = data[IDENTITY].merge(predictors, on="SEQN", how="left", validate="one_to_one")
    if not paper[list(dictionary)].notna().any(axis=1).all():
        raise ValueError("Expected paper1 features for every main-cohort participant")
    return paper, dictionary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper1-csv", type=Path, default=os.environ.get("PAPER1_CSV"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DATA / "tabpfn" / CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()
    if args.paper1_csv is None or not args.paper1_csv.is_file():
        parser.error("Provide Step 3's FullData_rm_dl_bt.csv via --paper1-csv or PAPER1_CSV")

    cohort, _, _, inputs = load_cohort(WORK / "features")
    check_tabpfn_baseline(args.checkpoint, inputs)
    data, dictionary = load_paper1(cohort, args.paper1_csv)
    features = list(dictionary)
    categorical = [column for column in features if dictionary[column] == "categorical"]
    full = pd.read_csv(OUTPUT / "main_folds.csv").query("model == @MODEL_NAME").set_index("cycle", verify_integrity=True)
    cache = RESULTS / "step31_e2_analyses" / "feature_set_loco" / fingerprint(args.paper1_csv)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for cycle in sorted(data.cycle.unique()):
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        baseline = full.loc[cycle]
        if len(test) != baseline.n:
            raise ValueError(f"The {cycle} test cohort differs from the main result")
        path = cache / f"fold_{cycle}.csv.gz"
        if not path.is_file():
            print(f"{cycle}: fitting TabPFN-EN on 86 paper1 features", flush=True)
            tabpfn = tabpfn_prediction(train, test, features, categorical, args.checkpoint, args.device, args.batch_size)
            elastic = fit_elastic(train, test, features, dictionary)
            write_csv(test[IDENTITY].assign(score=tabpfn, elastic=elastic), path)
        prediction = load_predictions(path, test, float_precision="round_trip")
        if not np.isfinite(prediction.elastic).all():
            raise ValueError(f"Invalid Elastic Net predictions in {path}")
        score = (ranks(prediction.score) + ranks(prediction.elastic)) / 2
        paper1_auroc = roc_auc_score(test.depression, score)
        rows.append({"cycle": cycle, "n": len(test), "auroc_317": baseline.auroc, "auroc_paper1_86": paper1_auroc,
                     "delta_auroc": baseline.auroc - paper1_auroc})
        print(f"{cycle}: 317 features {baseline.auroc:.5f}, paper1 features {paper1_auroc:.5f}", flush=True)

    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(table, args.out / "feature_set_loco.csv")
    print(table[["auroc_317", "auroc_paper1_86", "delta_auroc"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    main()
