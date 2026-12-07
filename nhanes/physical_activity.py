"""Physical activity from the NHANES PAQ questionnaire, added to the 317 features (step 29).

The 317 features have no physical activity: PAQ changed in 2007-08 (GPAQ, a typical week) from the
2005-06 version (past 30 days, one row per leisure activity in PAQIAF), so no PAQ variable is in all
seven cycles. Four features are harmonized here; each is log(1 + value) so the linear and kNN models
are not dominated by a few very large values (trees are unaffected by the transform).

- pa_leisure_met: leisure-time MET-minutes per week. 2007+: 8 x vigorous + 4 x moderate recreational
  minutes (days x minutes per day). 2005-06: sum of MET x times x minutes over the PAQIAF activities
  of the past 30 days, x 7 / 30.
- pa_transport_min: minutes per week walking or bicycling to get somewhere. 2007+: PAQ640 x PAD645.
  2005-06: PAQ050Q / PAQ050U (times per day, week or month) x PAD080.
- pa_work_met: work MET-minutes per week, 8 x vigorous + 4 x moderate (2007+ only; 2005-06 missing).
- pa_sedentary_min: minutes sitting on a typical day, PAD680 (2007+ only; 2005-06 missing).

"No" to a domain gives 0; refused / don't know gives missing. Minutes per day are capped at 960 (16 h).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from nhanes.metrics import trapezoidal_auprc
from nhanes.paths import DATA

CYCLES = {"2005-06": "D", "2007-08": "E", "2009-10": "F", "2011-12": "G", "2013-14": "H",
          "2015-16": "I", "2017-18": "J"}
FEATURES = ["pa_leisure_met", "pa_transport_min", "pa_work_met", "pa_sedentary_min"]
ARMS = {"baseline": [], "physical_activity": FEATURES}
DESIGN = ["SDMVSTRA", "SDMVPSU"]
MODELS = ("elastic_net", "xgboost", "catboost", "knn")
CAP = 960


def read(cycle, name):
    folder = DATA / f"{cycle[:4]}-20{cycle[-2:]}"
    return pd.read_sas(folder / f"{name}_{CYCLES[cycle]}.xpt", format="xport").set_index("SEQN")


def weekly(gate, days, minutes, met=1.0):
    """gate 1 yes / 2 no; days per week 1-7; minutes per day 10-960 (capped). No -> 0."""
    d = days.where(days.between(1, 7))
    m = minutes.where(minutes.between(1, 7000)).clip(upper=CAP)
    return (met * d * m).where(gate.eq(1)).mask(gate.eq(2), 0)


def gpaq(p):
    leisure = weekly(p.PAQ650, p.PAQ655, p.PAD660, 8) + weekly(p.PAQ665, p.PAQ670, p.PAD675, 4)
    work = weekly(p.PAQ605, p.PAQ610, p.PAD615, 8) + weekly(p.PAQ620, p.PAQ625, p.PAD630, 4)
    transport = weekly(p.PAQ635, p.PAQ640, p.PAD645)
    sedentary = p.PAD680.where(p.PAD680.between(0, 1440))
    return pd.DataFrame({"pa_leisure_met": leisure, "pa_transport_min": transport,
                         "pa_work_met": work, "pa_sedentary_min": sedentary})


def paq_2005(p, iaf):
    times = iaf.PADTIMES.where(iaf.PADTIMES.between(1, 900))
    minutes = iaf.PADDURAT.where(iaf.PADDURAT.between(1, 900)).clip(upper=CAP)
    per_activity = (iaf.PADMETS * times * minutes).groupby(level=0).sum(min_count=1)
    complete = (iaf.assign(ok=times.notna() & minutes.notna()).groupby(level=0).ok.all())
    leisure = (per_activity.where(complete) * 7 / 30).reindex(p.index)
    # PAD200 vigorous / PAD320 moderate leisure activity in the past 30 days: 1 yes, 2 no, 3 unable
    none = p.PAD200.isin([2, 3]) & p.PAD320.isin([2, 3])
    leisure = leisure.mask(none, 0)
    per_week = p.PAQ050U.map({1: 7, 2: 1, 3: 7 / 30}) * p.PAQ050Q.where(p.PAQ050Q.between(1, 900))
    transport = (per_week * p.PAD080.where(p.PAD080.between(1, 900)).clip(upper=CAP)).where(p.PAD020.eq(1))
    transport = transport.mask(p.PAD020.isin([2, 3]), 0)
    return pd.DataFrame({"pa_leisure_met": leisure, "pa_transport_min": transport,
                         "pa_work_met": np.nan, "pa_sedentary_min": np.nan}, index=p.index)


def build(data):
    """The four features for every NHANES participant, in the order of `data`."""
    parts = []
    for cycle in CYCLES:
        p = read(cycle, "PAQ")
        found = paq_2005(p, read(cycle, "PAQIAF")) if cycle == "2005-06" else gpaq(p)
        parts.append(found.assign(cycle=cycle))
    pa = pd.concat(parts)
    pa.index = pa.index.astype(int)
    out = data[["SEQN", "cycle"]].merge(pa.reset_index().rename(columns={"index": "SEQN"}),
                                        on=["SEQN", "cycle"], how="left", validate="one_to_one")
    for name in FEATURES:
        out[name] = np.log1p(out[name])
    return out


def fit_arms(model, train, test, features, dictionary, xgb_params, arms=ARMS):
    """The 317 features, then 317 + each arm's columns; same fixed settings as step 27."""
    from catboost import CatBoostClassifier
    from sklearn.neighbors import KNeighborsClassifier

    from nhanes.loco import CAT_FIXED, cat_frame, fit_xgb, logreg_matrix
    from nhanes.nhis_transfer import model_score

    found = {}
    for arm, extra in arms.items():
        columns = features + extra
        if model in ("elastic_net", "knn"):
            with threadpool_limits(limits=1):
                a, b = logreg_matrix(train[columns], test[columns], dictionary)
                if model == "elastic_net":
                    found[arm] = model_score(a, b, train.depression, 0.01)[0]
                else:
                    found[arm] = KNeighborsClassifier(n_neighbors=400).fit(a, train.depression).predict_proba(b)[:, 1]
        elif model == "xgboost":
            settings = {k: xgb_params[k] for k in ("max_depth", "min_child_weight")}
            fitted = fit_xgb(train[columns], train.depression, None, None, settings,
                             n_estimators=xgb_params["n_estimators"])
            found[arm] = fitted.predict_proba(test[columns])[:, 1]
        else:
            categorical = [c for c in columns if dictionary.get(c) == "categorical"]
            settings = {k: v for k, v in CAT_FIXED.items() if k not in ("iterations", "od_type", "od_wait")}
            fitted = CatBoostClassifier(depth=4, iterations=260, cat_features=categorical, **settings)
            fitted.fit(cat_frame(train[columns], categorical), train.depression)
            found[arm] = fitted.predict_proba(cat_frame(test[columns], categorical))[:, 1]
    return found


def paired_folds(predictions, arms=ARMS):
    rows = []
    for (model, cycle), p in predictions.groupby(["model", "cycle"], sort=True):
        def scores(column):
            return {"auroc": roc_auc_score(p.depression, p[column]),
                    "auprc": trapezoidal_auprc(p.depression, p[column]),
                    "auroc_weighted": roc_auc_score(p.depression, p[column], sample_weight=p.WTMEC2YR)}
        base = scores("baseline")
        for arm in arms:
            if arm == "baseline":
                continue
            new = scores(arm)
            row = {"model": model, "arm": arm, "test_cycle": cycle, "n": len(p)}
            for k in base:
                row[f"baseline_{k}"], row[f"with_arm_{k}"], row[f"delta_{k}"] = base[k], new[k], new[k] - base[k]
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_intervals(predictions, arms=ARMS, alpha=0.05, seed=42):
    """Paired Rao-Wu PSU bootstrap of the 7-cycle mean AUROC change, Bonferroni over the models (step 27)."""
    from nhanes.nhis_ablation import replicate_auroc, replicate_factors

    models = sorted(predictions.model.unique())
    q = alpha / (2 * len(models))
    deltas = {}
    for i, cycle in enumerate(sorted(predictions.cycle.unique())):
        p_cycle = predictions[predictions.cycle.eq(cycle)]
        first = p_cycle[p_cycle.model.eq(models[0])]
        factors, inverse = replicate_factors(first, seed + i)
        for model in models:
            p = p_cycle[p_cycle.model.eq(model)]
            if not p.SEQN.reset_index(drop=True).equals(first.SEQN.reset_index(drop=True)):
                raise ValueError("Every model must score the same participants in the same order")
            y = p.depression.to_numpy()
            base = replicate_auroc(y, p.baseline.to_numpy(), factors, inverse)
            for arm in arms:
                if arm != "baseline":
                    new = replicate_auroc(y, p[arm].to_numpy(), factors, inverse)
                    deltas.setdefault((model, arm), []).append(new - base)
    return pd.DataFrame([{"model": model, "arm": arm, "n_test_cycles": len(v),
                          "adjusted_lower_auroc": np.quantile(np.mean(v, axis=0), q),
                          "adjusted_upper_auroc": np.quantile(np.mean(v, axis=0), 1 - q)}
                         for (model, arm), v in deltas.items()])
