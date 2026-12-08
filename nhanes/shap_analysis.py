"""Explain the verified Step 1 NHANES models on their held-out survey cycles."""

import json
from textwrap import shorten

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy import special
from threadpoolctl import threadpool_limits

from nhanes.loco import FEAT, NOT_FEATURES, fit_logreg, fit_xgb, logreg_matrix, metrics
from nhanes.metrics import trapezoidal_auprc
from nhanes.paths import REPORTS, RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


MODELS = {"logreg": "Elastic Net", "xgboost": "XGBoost"}
LABELS = {
    "HSQ470": "Physically unhealthy days",
    "HSD010": "Self-rated general health (HSQ)", "HUQ010": "Self-rated general health (HUQ)",
    "SLQ050": "Told a doctor about trouble sleeping", "sleep_hours": "Sleep hours",
    "PFQ049": "Health limits ability to work", "PFQ051": "Health limits amount of work",
    "PFQ057": "Confusion or memory problems", "pf_difficulty_count": "Number of activities with difficulty",
    "INDFMPIR": "Family income-to-poverty ratio", "RIDAGEYR": "Age", "RIAGENDR": "Sex",
    "DBQ700": "Self-rated diet quality", "healthcare_visits": "Health care visits",
    "smoking_status": "Smoking status", "rx_count": "Prescription count",
    "CDQ001": "Ever had chest pain or discomfort (ages 40–80)",
    "urine_leak_amount": "Amount of urine leakage", "hours_worked": "Hours worked last week",
    "DR_300": "Previous day's food amount versus usual",
    "KIQ044": "Urine leakage before reaching the toilet", "KIQ480": "Nighttime urination frequency",
}
HEALTH = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
YES_NO = {1: "Yes", 2: "No"}
DIRECTION_GROUPS = {
    "HSD010": HEALTH, "HUQ010": HEALTH, "SLQ050": YES_NO,
    "PFQ049": YES_NO, "PFQ051": YES_NO, "PFQ057": YES_NO,
    "DBQ700": HEALTH, "smoking_status": {0: "Never", 1: "Former", 2: "Current"},
}
BINNED = {
    "pf_difficulty_count": ((-0.5, 0.5, 1.5, 4.5, np.inf), ("0", "1", "2–4", "5+")),
    "INDFMPIR": ((0, 1, 2, 3, 4, np.inf), ("<1", "1–<2", "2–<3", "3–<4", "4+")),
    "sleep_hours": ((0, 6, 7, 8, 9, np.inf), ("≤5", "6", "7", "8", "9+")),
    "RIDAGEYR": ((20, 35, 50, 65, np.inf), ("20–34", "35–49", "50–64", "65+")),
}


def load_reference(model):
    reproduced = RESULTS / "step1_reproduction" / model
    if (reproduced / "chosen_params.json").is_file():
        params = json.loads((reproduced / "chosen_params.json").read_text())
        pred = pd.read_csv(reproduced / "predictions.csv.gz")
    else:
        step1 = RESULTS / "step1"
        raw = json.loads((step1 / "chosen_params.json").read_text())
        params = {key.split("|")[1]: value for key, value in raw.items() if key.startswith(f"{model}|")}
        pred = pd.read_csv(step1 / "predictions.csv.gz").query("model == @model")
    return params, pred.set_index("SEQN")["prob"]


def explain_fold(frame, dictionary, cycle, name, params, reference):
    train, test = frame[frame.cycle != cycle], frame[frame.cycle == cycle]
    Xtr, Xte = train.drop(columns=NOT_FEATURES), test.drop(columns=NOT_FEATURES)
    fit_params = {key: value for key, value in params.items() if key not in ("inner_auroc", "n_estimators")}
    with threadpool_limits(limits=1, user_api="blas"):
        if name == "logreg":
            A, B, groups = logreg_matrix(Xtr, Xte, dictionary, return_groups=True)
            model = fit_logreg(A, train.depression, fit_params)
            coef = model.coef_.ravel()
            background = A.mean(axis=0)
            encoded = (B - background) * coef
            base = float(model.intercept_[0] + background @ coef)
            grouped = np.zeros(Xte.shape, dtype=float)
            indices = {feature: i for i, feature in enumerate(Xte.columns)}
            for i, feature in enumerate(groups):
                grouped[:, indices[feature]] += encoded[:, i]
            margin = model.decision_function(B)
        else:
            model = fit_xgb(Xtr, train.depression, None, None, fit_params, n_estimators=params["n_estimators"])
            dtest = xgb.DMatrix(Xte, nthread=2)
            booster = model.get_booster()
            contributions = booster.predict(dtest, pred_contribs=True)
            grouped, base = contributions[:, :-1], contributions[:, -1]
            margin = booster.predict(dtest, output_margin=True)

    probability = special.expit(margin)
    expected = test.SEQN.map(reference).to_numpy()
    np.testing.assert_allclose(probability, expected, atol=2e-6, rtol=1e-6)
    residual = np.max(np.abs(grouped.sum(axis=1, dtype=np.float64) + base - margin))
    if residual > 3e-5:
        raise RuntimeError(f"SHAP additivity failed for {name} {cycle}: {residual:.3g}")
    check = {"model": MODELS[name], "cycle": cycle,
             "max_probability_difference": float(np.max(np.abs(probability - expected))),
             "max_additivity_error_log_odds": float(residual),
             **metrics(test.depression, expected, test.WTMEC2YR, precision_recall_metric=trapezoidal_auprc)}
    print(f"{MODELS[name]} {cycle}: {len(test):,} explained; AUROC {check['auroc']:.4f}; "
          f"max additivity error {residual:.2g}", flush=True)
    return check, pd.DataFrame(grouped, index=test.index, columns=Xte.columns, dtype=np.float32)


def fold_importance(values, cycles, name):
    mean_by_cycle = values.abs().groupby(cycles).mean().T
    rank = mean_by_cycle.rank(method="min", ascending=False)
    summary = pd.DataFrame({"mean_abs_shap": mean_by_cycle.mean(axis=1),
                            "sd_across_cycles": mean_by_cycle.std(axis=1),
                            "top10_cycles": rank.le(10).sum(axis=1)})
    summary = summary.sort_values("mean_abs_shap", ascending=False)
    summary["rank"] = np.arange(1, len(summary) + 1)
    table = mean_by_cycle.rename_axis(index="feature", columns="cycle").stack().rename("mean_abs_shap").reset_index()
    table["rank"] = rank.rename_axis(index="feature", columns="cycle").stack().to_numpy(dtype=int)
    return (summary.rename_axis("feature").reset_index().assign(model=name), table.assign(model=name))


def direction_tables(frame, values, name):
    tables = []
    for feature in (*DIRECTION_GROUPS, *BINNED):
        raw = frame[feature]
        if feature in DIRECTION_GROUPS:
            labels = DIRECTION_GROUPS[feature]
            levels = list(labels.values())
            groups = raw.map(labels)
        else:
            edges, levels = BINNED[feature]
            groups = pd.cut(raw, edges, right=False, labels=levels).astype(object)
        groups = groups.where(raw.ne(-1), "Not applicable").fillna("Missing or other")
        counts = values[feature].groupby(groups).agg(n="size", mean_shap="mean")
        ordered = [level for level in (*levels, "Not applicable", "Missing or other") if level in counts.index]
        tables.append(counts.loc[ordered].rename_axis("value_group").reset_index().assign(feature=feature, model=name))
    return pd.concat(tables, ignore_index=True)


def feature_label(code, dictionary):
    rule = LABELS.get(code) or str(dictionary.loc[code, "rule"]).split(";", 1)[0].rstrip(" .?")
    return f"{shorten(rule, width=51, placeholder='…')} ({code})"


def plot_importance(summary, dictionary, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharex=True, layout="constrained")
    for ax, name, color in zip(axes, MODELS.values(), ["#325E8B", "#36786B"]):
        top = summary[summary.model == name].head(12).iloc[::-1]
        labels = [feature_label(code, dictionary) for code in top.feature]
        ax.barh(labels, top.mean_abs_shap, color=color, height=0.65, xerr=top.sd_across_cycles,
                error_kw={"ecolor": "#455163", "capsize": 2, "elinewidth": 1})
        ax.set_title(name, loc="left", weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE5EC", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    fig.suptitle("Feature contributions across held-out NHANES cycles", weight="bold", fontsize=15)
    fig.supxlabel("Mean absolute SHAP (log-odds)\nSeven cycles weighted equally. Error bars show SD across cycles.",
                  fontsize=10)
    fig.savefig(out / "shap_importance.png", dpi=185, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_directions(direction, out):
    features = ["HSD010", "SLQ050", "pf_difficulty_count", "PFQ057"]
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.5), sharey=True, layout="constrained")
    for ax, feature in zip(axes.flat, features):
        current = direction[(direction.feature == feature) & ~direction.value_group.isin(["Not applicable", "Missing or other"])]
        for name, color, marker in zip(MODELS.values(), ["#325E8B", "#36786B"], ["o", "s"]):
            series = current[current.model == name]
            linestyle = "none" if feature in ("SLQ050", "PFQ057") else "-"
            ax.plot(series.value_group, series.mean_shap, marker=marker, color=color, label=name,
                    linewidth=1.6, linestyle=linestyle)
        ax.set_title(LABELS[feature], loc="left", fontsize=10, weight="bold")
        ax.axhline(0, color="#8A96A5", linestyle="--", linewidth=0.8)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean SHAP (log-odds)")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Direction of SHAP contributions by observed feature value", weight="bold", fontsize=14)
    fig.savefig(out / "shap_direction.png", dpi=185, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    frame = pd.read_csv(FEAT / "features_2005_2018.csv.gz")
    dictionary = pd.read_csv(FEAT / "feature_dictionary.csv").set_index("column")
    cycles = sorted(frame.cycle.unique())
    importance, by_cycle, directions, checks = [], [], [], []
    for key, name in MODELS.items():
        params, reference = load_reference(key)
        results = Parallel(n_jobs=7)(delayed(explain_fold)(frame, dictionary.type.to_dict(), cycle, key, params[cycle], reference)
                                     for cycle in cycles)
        values = pd.concat([result[1] for result in results]).reindex(frame.index)
        assert values.notna().all().all() and len(values) == len(frame)
        checks.extend([result[0] for result in results])
        summary, fold_table = fold_importance(values, frame.cycle, name)
        importance.append(summary)
        by_cycle.append(fold_table)
        directions.append(direction_tables(frame, values, name))
        print(f"\n{name} top features\n{summary.head(12).to_string(index=False)}", flush=True)

    out = REPORTS / "step21_shap"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(importance, ignore_index=True)
    summary["description"] = summary.feature.map(dictionary.rule)
    direction = pd.concat(directions, ignore_index=True)
    summary.to_csv(out / "feature_importance.csv", index=False)
    pd.concat(by_cycle, ignore_index=True).to_csv(out / "importance_by_cycle.csv", index=False)
    direction.to_csv(out / "direction_by_value.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "fold_checks.csv", index=False)
    plot_importance(summary, dictionary, out)
    plot_directions(direction, out)
    print(f"SHAP results saved to {out}", flush=True)


if __name__ == "__main__":
    main()
