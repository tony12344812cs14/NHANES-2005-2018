"""BRFSS-derived proxy scores added one at a time to the 317 NHANES features (step 28).

Each proxy is an XGBoost model trained on BRFSS answers from the features BRFSS shares with NHANES,
then applied to every NHANES participant. Every proxy is added alone to the 317 features and compared
with the 317-feature model on the same seven held-out NHANES cycles, as in step 27.
Data: CDC BRFSS 2010 (PHQ-8 module) and 2022 (social determinants module), public XPT files in
$NHANES_DATA/brfss/ (CDBRFS10.XPT, LLCP2022.XPT).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from nhanes.metrics import trapezoidal_auprc
from nhanes.paths import DATA

FILES = {2010: DATA / "brfss" / "CDBRFS10.XPT", 2022: DATA / "brfss" / "LLCP2022.XPT"}
DESIGN = ["SDMVSTRA", "SDMVPSU"]
MODELS = ("elastic_net", "xgboost", "catboost", "knn")

# proxy name -> (BRFSS year, column, negative codes, positive codes)
PROXIES = {
    "brfss_phq8": (2010, "PHQ8_GE10", (0,), (1,)),
    "depression_dx": (2022, "ADDEPEV3", (2,), (1,)),
    "social_isolation": (2022, "SDHISOLT", (4, 5), (1, 2, 3)),      # always / usually / sometimes
    "frequent_stress": (2022, "SDHSTRE1", (3, 4, 5), (1, 2)),       # always / usually
    "life_dissatisfaction": (2022, "LSATISFY", (1, 2), (3, 4)),     # dissatisfied / very dissatisfied
    "low_emotional_support": (2022, "EMTSUPRT", (1, 2), (3, 4, 5)),  # sometimes / rarely / never
}
PHQ8_ITEMS = ["ADPLEASR", "ADDOWN", "ADSLEEP", "ADENERGY", "ADEAT1", "ADFAIL", "ADTHINK", "ADMOVE"]


def load_year(year):
    """Adults aged 20+ who are not currently pregnant."""
    d = pd.read_sas(FILES[year], format="xport", encoding="latin1")
    age = d.AGE.where(d.AGE.between(18, 99)) if year == 2010 else d._AGE80
    d = d.assign(age=age).loc[age.ge(20) & d.PREGNANT.ne(1)].reset_index(drop=True)
    if year == 2010:
        items = d[PHQ8_ITEMS]
        days = items.where((items >= 1) & (items <= 14)).mask(items.eq(88), 0)
        # BRFSS asks days in the past 2 weeks; standard PHQ-8 scoring: 0-1 / 2-6 / 7-11 / 12-14 days
        score = pd.cut(days.stack(), [-1, 1, 6, 11, 14], labels=[0, 1, 2, 3]).astype(int).unstack()
        complete = days.notna().all(axis=1)
        d["PHQ8_GE10"] = score.reindex(d.index).sum(axis=1).ge(10).astype(float).where(complete)
    return d


def yes_no(s):
    """BRFSS 1 yes / 2 no -> NHANES 1 yes / 2 no; refusals and don't know -> NaN."""
    return s.where(s.isin([1, 2]))


def income7(s, top):
    """BRFSS income bands -> <10k / 10-15k / 15-20k / 20-25k / 25-35k / 35-75k / 75k+."""
    return s.map({1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 6, **{code: 7 for code in range(8, top + 1)}})


def source_features(d, year):
    """Recode BRFSS answers onto the NHANES feature names they share."""
    out = {
        "RIDAGEYR": d.age.clip(upper=80),
        "RIAGENDR": (d.SEX if year == 2010 else d._SEX).where(lambda s: s.isin([1, 2])),
        "RIDRETH1": (d._RACEGR2 if year == 2010 else d._RACEGR4).map({5: 1, 1: 3, 2: 4, 3: 5, 4: 5}),
        "DMDEDUC2": d.EDUCA.map({1: 1, 2: 1, 3: 1, 4: 3, 5: 4, 6: 5}),
        "DMDMARTL": d.MARITAL.map({1: 1, 2: 3, 3: 2, 4: 4, 5: 5, 6: 6}),
        "fam_income_cat": income7(d.INCOME2, 8) if year == 2010 else income7(d.INCOME3, 11),
        "HIQ011": yes_no(d.HLTHPLAN if year == 2010 else d._HLTHPLN),
        "HSD010": d.GENHLTH.where(d.GENHLTH.between(1, 5)),
        "HUQ010": d.GENHLTH.where(d.GENHLTH.between(1, 5)),
        "WHD010": (d.HTIN3 if year == 2010 else d.HTIN4),
        "WHD020": (d.WTKG2 if year == 2010 else d.WTKG3) / 100 * 2.20462,
        "diabetes_status": (d.DIABETE2 if year == 2010 else d.DIABETE4).map({1: 2, 2: 0, 3: 0, 4: 1}),
        "MCQ010": yes_no(d.ASTHMA2 if year == 2010 else d.ASTHMA3),
        "MCQ160C": yes_no(d.CVDCRHD4),
        "MCQ160E": yes_no(d.CVDINFR4),
        "MCQ160F": yes_no(d.CVDSTRK3),
        "smoking_status": d._SMOKER3.map({1: 2, 2: 2, 3: 1, 4: 0}),
        # 2010: 1-3 active duty now / last 12 months / earlier, 4 reserves or guard training only, 5 never
        "military_service": (d.VETERAN2.map({1: 1, 2: 1, 3: 1, 4: 0, 5: 0}) if year == 2010
                             else d.VETERAN3.map({1: 1, 2: 0})),
        "OCD150": (d.EMPLOY if year == 2010 else d.EMPLOY1).map({1: 1, 2: 1, **{k: 0 for k in range(3, 9)}}),
        "SIALANG": d.QSTLANG.where(d.QSTLANG.isin([1, 2])),
    }
    asthma = out["MCQ010"]
    out["asthma_current"] = d.ASTHNOW.map({1: 1, 2: 0}).mask(asthma.eq(2), 0)
    sex = out["RIAGENDR"]
    out["RHD280"] = d.HADHYST2.map({1: 1, 2: 0}).mask(sex.eq(1), -1)
    # Alcohol is left out: BRFSS asks about the past 30 days and NHANES about the past year, so
    # occasional drinkers are non-drinkers in BRFSS but not in NHANES.
    if year == 2010:
        out["PFQ054"] = yes_no(d.USEEQUIP)
    else:  # 2010 asks arthritis only in an optional state module
        out["MCQ160A"] = yes_no(d.HAVARTH4)
        out["MCQ220"] = pd.Series(np.where(d.CHCSCNC1.eq(1) | d.CHCOCNC1.eq(1), 1.0,
                                           np.where(d.CHCSCNC1.eq(2) & d.CHCOCNC1.eq(2), 2.0, np.nan)))
        out["KIQ022"] = yes_no(d.CHCKDNY2)
        out["PFQ057"] = yes_no(d.DECIDE)
        out["HOQ065"] = d.RENTHOM1.where(d.RENTHOM1.isin([1, 2, 3]))
        out["sleep_hours"] = d.SLEPTIM1.where(d.SLEPTIM1.between(1, 24)).clip(upper=12)
    for name in ("WHD010",):
        out[name] = out[name].where(out[name].between(48, 90))
    out["WHD020"] = out["WHD020"].where(out["WHD020"].between(75, 650))
    return pd.DataFrame(out)


def shared_target(nhanes, names):
    """NHANES copies of the shared features, collapsed to the BRFSS coding; the 317 inputs stay intact."""
    a = nhanes[names].copy()
    a["RIDAGEYR"] = a.RIDAGEYR.clip(upper=80)
    a["RIDRETH1"] = a.RIDRETH1.replace({2: 1})  # BRFSS does not separate Mexican American
    a["DMDEDUC2"] = a.DMDEDUC2.replace({2: 1})
    a["fam_income_cat"] = a.fam_income_cat.map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 6, 9: 6, 10: 6, 11: 7})
    a["OCD150"] = a.OCD150.map({1: 1, 2: 0, 3: 0, 4: 0})
    return a


def build_scores(nhanes):
    """Proxy probabilities for every NHANES participant, plus the BRFSS validation of each proxy."""
    from nhanes.nhis_ablation import fit_proxy_scores

    scores, audit = {}, []
    for year in sorted({spec[0] for spec in PROXIES.values()}):
        raw = load_year(year)
        shared = source_features(raw, year)
        aligned = shared_target(nhanes, shared.columns.to_list())
        proxies = {name: spec[1:] for name, spec in PROXIES.items() if spec[0] == year}
        found, rows = fit_proxy_scores(raw, shared, aligned, proxies)
        scores.update(found)
        audit += [dict(row, year=year, n_shared_features=shared.shape[1], n_brfss_adults=len(raw)) for row in rows]
    return pd.DataFrame(scores, index=nhanes.index)[list(PROXIES)], pd.DataFrame(audit)


def fit_arms(model, train, test, features, dictionary, xgb_params):
    """Baseline 317 features, then each proxy added alone; same fixed settings as step 27."""
    from catboost import CatBoostClassifier
    from sklearn.neighbors import KNeighborsClassifier

    from nhanes.loco import CAT_FIXED, cat_frame, fit_xgb, logreg_matrix
    from nhanes.nhis_transfer import model_score

    arms = {}
    if model in ("elastic_net", "knn"):
        with threadpool_limits(limits=1):
            a, b = logreg_matrix(train[features], test[features], dictionary)
            for arm in ("baseline", *PROXIES):
                if arm == "baseline":
                    x, y = a, b
                else:
                    mean, scale = train[arm].mean(), train[arm].std(ddof=0)
                    x = np.column_stack([a, (train[arm] - mean) / scale])
                    y = np.column_stack([b, (test[arm] - mean) / scale])
                if model == "elastic_net":
                    arms[arm] = model_score(x, y, train.depression, 0.01)[0]
                else:
                    arms[arm] = KNeighborsClassifier(n_neighbors=400).fit(x, train.depression).predict_proba(y)[:, 1]
        return arms
    for arm in ("baseline", *PROXIES):
        columns = features if arm == "baseline" else features + [arm]
        if model == "xgboost":
            settings = {k: xgb_params[k] for k in ("max_depth", "min_child_weight")}
            fitted = fit_xgb(train[columns], train.depression, None, None, settings,
                             n_estimators=xgb_params["n_estimators"])
            arms[arm] = fitted.predict_proba(test[columns])[:, 1]
        else:
            categorical = [c for c in columns if dictionary.get(c) == "categorical"]
            settings = {k: v for k, v in CAT_FIXED.items() if k not in ("iterations", "od_type", "od_wait")}
            fitted = CatBoostClassifier(depth=4, iterations=260, cat_features=categorical, **settings)
            fitted.fit(cat_frame(train[columns], categorical), train.depression)
            arms[arm] = fitted.predict_proba(cat_frame(test[columns], categorical))[:, 1]
    return arms


def paired_folds(predictions):
    """Per model and cycle: AUROC, AUPRC (trapezoidal) and weighted AUROC of every arm, and the change."""
    rows = []
    for (model, cycle), p in predictions.groupby(["model", "cycle"], sort=True):
        base = {"auroc": roc_auc_score(p.depression, p.baseline),
                "auprc": trapezoidal_auprc(p.depression, p.baseline),
                "auroc_weighted": roc_auc_score(p.depression, p.baseline, sample_weight=p.WTMEC2YR)}
        for proxy in PROXIES:
            row = {"model": model, "proxy": proxy, "test_cycle": cycle, "n": len(p)}
            new = {"auroc": roc_auc_score(p.depression, p[proxy]),
                   "auprc": trapezoidal_auprc(p.depression, p[proxy]),
                   "auroc_weighted": roc_auc_score(p.depression, p[proxy], sample_weight=p.WTMEC2YR)}
            for k in base:
                row[f"baseline_{k}"], row[f"with_proxy_{k}"], row[f"delta_{k}"] = base[k], new[k], new[k] - base[k]
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_intervals(predictions, alpha=0.05, seed=42):
    """Paired Rao-Wu PSU bootstrap of the 7-cycle mean AUROC change, Bonferroni over the four models."""
    from nhanes.nhis_ablation import REPLICATES, replicate_auroc, replicate_factors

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
            base = replicate_auroc(p.depression.to_numpy(), p.baseline.to_numpy(), factors, inverse)
            for proxy in PROXIES:
                new = replicate_auroc(p.depression.to_numpy(), p[proxy].to_numpy(), factors, inverse)
                deltas.setdefault((model, proxy), []).append(new - base)
    rows = []
    for (model, proxy), values in deltas.items():
        mean = np.mean(values, axis=0)
        rows.append({"model": model, "proxy": proxy, "n_test_cycles": len(values),
                     "adjusted_lower_auroc": np.quantile(mean, q), "adjusted_upper_auroc": np.quantile(mean, 1 - q)})
    return pd.DataFrame(rows)
