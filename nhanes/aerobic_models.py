"""Compare the NHIS aerobic-activity score across the Step 1 and Step 2 models."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from nhanes.metrics import trapezoidal_auprc
from nhanes.paths import RESULTS, ROOT, WORK
from nhanes.tabpfn_loco import IDENTITY, SEED, load_cohort, write_csv
from nhanes.tabpfn_nhis import MEASURES, PROXY


CPU_MODELS = ("elastic_net", "catboost", "xgboost", "knn")
MODELS = (*CPU_MODELS, "tabm")


def load_inputs(feature_dir, score_path):
    data, features, _, (_, dictionary_file) = load_cohort(feature_dir)
    dictionary = pd.read_csv(dictionary_file).set_index("column").type.to_dict()
    scores = pd.read_csv(score_path, usecols=["SEQN", "cycle", PROXY])
    if not data[["SEQN", "cycle"]].equals(scores[["SEQN", "cycle"]]):
        raise ValueError("The proxy scores must align with the complete NHANES cohort")
    if not scores[PROXY].between(0, 1).all():
        raise ValueError("The aerobic proxy scores must be finite probabilities")
    return data.assign(**{PROXY: scores[PROXY]}), features, dictionary


def linear_or_knn(model, train, test, features, dictionary):
    from sklearn.neighbors import KNeighborsClassifier

    from nhanes.loco import logreg_matrix
    from nhanes.nhis_transfer import model_score

    with threadpool_limits(limits=1):
        a, b = logreg_matrix(train[features], test[features], dictionary)
        mean, scale = train[PROXY].mean(), train[PROXY].std(ddof=0)
        if scale <= 0:
            raise ValueError("The training proxy must have nonzero variance")
        da = np.column_stack([a, (train[PROXY] - mean) / scale])
        db = np.column_stack([b, (test[PROXY] - mean) / scale])
        if model == "elastic_net":
            return tuple(model_score(x, y, train.depression, 0.01)[0] for x, y in ((a, b), (da, db)))
        return tuple(
            KNeighborsClassifier(n_neighbors=400).fit(x, train.depression).predict_proba(y)[:, 1]
            for x, y in ((a, b), (da, db))
        )


def tree_pair(model, train, test, features, dictionary, parameters):
    from catboost import CatBoostClassifier

    from nhanes.loco import CAT_FIXED, cat_frame, fit_xgb

    probabilities = []
    for columns in (features, features + [PROXY]):
        if model == "xgboost":
            settings = {name: parameters[name] for name in ("max_depth", "min_child_weight")}
            fitted = fit_xgb(train[columns], train.depression, None, None, settings,
                             n_estimators=parameters["n_estimators"])
            scores = fitted.predict_proba(test[columns])[:, 1]
        else:
            categorical = [name for name in columns if dictionary.get(name) == "categorical"]
            settings = {name: value for name, value in CAT_FIXED.items()
                        if name not in ("iterations", "od_type", "od_wait")}
            fitted = CatBoostClassifier(depth=4, iterations=260, cat_features=categorical, **settings)
            fitted.fit(cat_frame(train[columns], categorical), train.depression)
            scores = fitted.predict_proba(cat_frame(test[columns], categorical))[:, 1]
        probabilities.append(scores)
    return probabilities


def tabm_fit_function():
    """Reuse the TabM definitions from the team's Step 2 notebook."""
    import torch
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import QuantileTransformer

    notebook = ROOT / "modeling" / "step2_more_models.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    source = next("".join(cell["source"]) for cell in cells if "def run_tabm(" in "".join(cell["source"]))
    tree = ast.parse(source)
    names = {"tabm_arrays", "tabm_predict", "run_tabm"}
    statements = []
    for branch in tree.body:
        if isinstance(branch, ast.If):
            statements.extend(node for node in branch.body if (
                isinstance(node, ast.FunctionDef) and node.name in names
            ) or (
                isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "TABM" for target in node.targets
                )
            ))
    namespace = {
        "np": np, "pd": pd, "torch": torch, "SEED": SEED, "NOT_FEATURES": IDENTITY + ["SDMVSTRA", "SDMVPSU", "WTINT2YR"],
        "roc_auc_score": roc_auc_score, "train_test_split": train_test_split, "QuantileTransformer": QuantileTransformer,
    }
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(notebook), "exec"), namespace)
    return namespace["run_tabm"]


def fold(data, features, dictionary, model, cycle, xgb_settings, out, device):
    path = out / model / f"fold_{cycle}.csv.gz"
    if path.exists():
        return
    is_test = data.cycle.eq(cycle)
    train, test = data.loc[~is_test], data.loc[is_test]
    if model in ("elastic_net", "knn"):
        baseline, added = linear_or_knn(model, train, test, features, dictionary)
    elif model == "tabm":
        fit = tabm_fit_function()
        keys = ["cycle", "depression"]
        cycles = sorted(train.cycle.unique())
        baseline, _ = fit(data[keys + features], cycles, cycle, dictionary, device)
        added, _ = fit(data[keys + features + [PROXY]], cycles, cycle, dictionary, device)
    else:
        baseline, added = tree_pair(model, train, test, features, dictionary, xgb_settings.get(cycle))
    if not all(scores.shape == (len(test),) and np.isfinite(scores).all() for scores in (baseline, added)):
        raise ValueError(f"Invalid predictions for {model} {cycle}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(test[IDENTITY].assign(baseline=baseline, with_aerobic=added), path)
    delta = roc_auc_score(test.depression, added) - roc_auc_score(test.depression, baseline)
    print(f"{model} {cycle} | AUROC change {delta:+.5f}", flush=True)


def summaries(data, out):
    rows = []
    for model in MODELS:
        for cycle in sorted(data.cycle.unique()):
            path = out / model / f"fold_{cycle}.csv.gz"
            if not path.exists():
                continue
            test = data.loc[data.cycle.eq(cycle), IDENTITY]
            pred = pd.read_csv(path)
            if not pred[["SEQN", "cycle", "depression"]].equals(test[["SEQN", "cycle", "depression"]].reset_index(drop=True)):
                raise ValueError(f"Predictions do not match the held-out participants in {path}")
            row = {"model": model, "test_cycle": cycle, "n": len(pred)}
            for case in ("baseline", "with_aerobic"):
                score = pred[case]
                row[f"{case}_auroc"] = roc_auc_score(pred.depression, score)
                row[f"{case}_auprc"] = trapezoidal_auprc(pred.depression, score)
                row[f"{case}_auroc_weighted"] = roc_auc_score(pred.depression, score, sample_weight=pred.WTMEC2YR)
            for metric in ("auroc", "auprc", "auroc_weighted"):
                row[f"delta_{metric}"] = row[f"with_aerobic_{metric}"] - row[f"baseline_{metric}"]
            rows.append(row)
    if rows:
        folds = pd.DataFrame(rows)
        grouped = folds.groupby("model")
        summary = grouped[[c for c in folds if c not in ("model", "test_cycle", "n")]].mean()
        summary.insert(0, "test_cycles", grouped.size())
        wins = folds.assign(auroc_wins=folds.delta_auroc.gt(0), auprc_wins=folds.delta_auprc.gt(0))
        summary = summary.join(wins.groupby("model")[["auroc_wins", "auprc_wins"]].sum())
        write_csv(folds, out / "paired_folds.csv")
        write_csv(summary.reset_index(), out / "summary.csv")
        print(summary.round(5).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=CPU_MODELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--feature-dir", type=Path, default=WORK / "features")
    parser.add_argument("--scores", type=Path, default=RESULTS / "step25_tabpfn_nhis/inputs/target.csv")
    parser.add_argument("--xgb-settings", type=Path,
                        default=RESULTS / "step1_reproduction/xgboost/chosen_params.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "step27_aerobic_models")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    data, features, dictionary = load_inputs(args.feature_dir, args.scores)
    if args.summarize:
        summaries(data, args.out)
        return
    settings = json.loads(args.xgb_settings.read_text()) if "xgboost" in args.models else {}
    cycles = sorted(data.cycle.unique())
    Parallel(n_jobs=args.jobs)(
        delayed(fold)(data, features, dictionary, model, cycle, settings, args.out, args.device)
        for model in args.models if model != "tabm" for cycle in cycles
    )
    if "tabm" in args.models:
        for cycle in cycles:
            fold(data, features, dictionary, "tabm", cycle, settings, args.out, args.device)


if __name__ == "__main__":
    main()
