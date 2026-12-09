"""Load and align NHIS adult records and fit the shared Elastic Net models."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import special
from scipy.optimize import minimize
from sklearn.utils.class_weight import compute_sample_weight

from nhanes.harmonize import PER_YEAR, to_alq121
from nhanes.loco import logreg_matrix


KEEP_1_2 = {
    "RIAGENDR": "SEX_A",
    "DMDCITZN": "CITZNSTP_A",
    "HUQ071": "HOSPONGT_A",
    "HIQ011": "HICOV_A",
    "MCQ010": "ASEV_A",
    "MCQ160A": "ARTHEV_A",
    "MCQ160C": "CHDEV_A",
    "MCQ160D": "ANGEV_A",
    "MCQ160E": "MIEV_A",
    "MCQ160F": "STREV_A",
    "MCQ220": "CANEV_A",
    "PFQ049": "SOCWRKLIM_A",
    "PFQ054": "EQUIP_A",
}

BINARY = {
    "born_us": "NATUSBORN_A",
    "military_service": "AFVET_A",
    "HIQ031A": "HIKIND01_A",
    "HIQ031B": "HIKIND02_A",
    "HIQ031C": "HIKIND03_A",
    "HIQ031D": "HIKIND04_A",
    "HIQ031F": "HIKIND06_A",
    "HIQ031H": "HIKIND08_A",
    "HIQ031I": "HIKIND09_A",
    "htn_dx": "HYPEV_A",
    "chol_dx": "CHLEV_A",
    "OCD150": "EMPLASTWK_A",
}
SOURCE_C = 0.01
L1_RATIO = 0.5


def load_adults(archive):
    """Read the eligible CDC 2022 Sample Adult records and PHQ-8 labels."""
    with ZipFile(archive) as zip_file, zip_file.open("adult22.csv") as csv:
        raw = pd.read_csv(csv, low_memory=False)
    items = [f"PHQ8{i}_A" for i in range(1, 9)]
    eligible = (raw.AGEP_A.between(20, 85) & raw.PREGNOW_A.ne(1)
                & raw[items].isin([1, 2, 3, 4]).all(axis=1))
    d = raw.loc[eligible].reset_index(drop=True)
    phq8 = d[items].sub(1).sum(axis=1)
    return d, phq8.ge(10).astype(int)


def source_features(d):
    """Recode the 44 items shared by NHIS and NHANES."""
    out = {name: d[column].where(d[column].isin([1, 2])) for name, column in KEEP_1_2.items()}
    out.update({name: d[column].map({1: 1, 2: 0}) for name, column in BINARY.items()})
    out["RIDAGEYR"] = d.AGEP_A.clip(upper=80)
    out["RIDRETH1"] = d.HISPALLP_A.map({2: 3, 3: 4, 4: 5, 5: 5, 6: 5, 7: 5}).where(
        d.HISPALLP_A.ne(1), d.HISDETP_A.map({1: 1, 2: 2}),
    )
    out["DMDEDUC2"] = d.EDUCP_A.map({0: 1, 1: 1, 2: 1, 3: 3, 4: 3, 5: 4, 6: 4, 7: 4, 8: 5, 9: 5, 10: 5})
    out["DMDMARTL"] = d.MARSTAT_A.map({1: 1, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6})
    out["INDFMPIR"] = d.POVRATTC_A.where(d.POVRATTC_A.between(0, 11)).clip(upper=5)
    out["HSD010"] = d.PHSTAT_A.where(d.PHSTAT_A.between(1, 5))
    out["HUQ030"] = d.USUALPL_A.where(d.USUALPL_A.between(1, 3))
    out["htn_med"] = d.HYPMED_A.map({1: 1, 2: 0}).mask(d.HYPEV_A.eq(2), 0)
    out["chol_med"] = d.CHLMED_A.map({1: 1, 2: 0}).mask(d.CHLEV_A.eq(2), 0)
    out["diabetes_status"] = d.DIBEV_A.map({1: 2, 2: 0}).mask(d.PREDIB_A.eq(1) & d.DIBEV_A.eq(2), 1)
    out["asthma_current"] = d.ASTILL_A.map({1: 1, 2: 0}).mask(d.ASEV_A.eq(2), 0)
    out["PFQ057"] = d.COGMEMDFF_A.map({1: 2, 2: 1, 3: 1, 4: 1})
    out["smoking_status"] = d.SMKCIGST_A.map({1: 2, 2: 2, 3: 1, 4: 0})
    out["sleep_hours"] = d.SLPHOURS_A.where(d.SLPHOURS_A.between(1, 24)).clip(upper=12)
    annual_days = d.DRK12MN_A.where(d.DRK12MN_A.between(0, 365)) * d.DRK12MTP_A.map(PER_YEAR)
    annual_days = annual_days.mask(d.DRK12MN_A.eq(0) | d.DRKLIFE_A.eq(2), 0).clip(upper=365)
    out["alcohol_freq"] = to_alq121(annual_days)
    out["drinks_per_day"] = (
        d.DRKAVG12M_A.where(d.DRKAVG12M_A.between(1, 95)).clip(upper=15).mask(annual_days.eq(0), 0)
    )
    out["HOQ065"] = d.HOUTENURE_A.where(d.HOUTENURE_A.between(1, 3))
    out["WHD010"] = d.HEIGHTTC_A.where(d.HEIGHTTC_A.between(59, 76))
    out["WHD020"] = d.WEIGHTLBTC_A.where(d.WEIGHTLBTC_A.between(100, 299))
    return pd.DataFrame(out)


def shared_target(target, names):
    """Recode overlaps for scoring while leaving the full NHANES input intact."""
    aligned = target[names].copy()
    aligned["RIDAGEYR"] = aligned.RIDAGEYR.clip(upper=80)
    aligned["DMDEDUC2"] = aligned.DMDEDUC2.replace({2: 1})
    aligned["OCD150"] = aligned.OCD150.map({1: 1, 2: 0, 3: 0, 4: 0})
    men = target.RIAGENDR.eq(1)
    height_in_range = np.where(men, aligned.WHD010.between(63, 76), aligned.WHD010.between(59, 70))
    weight_in_range = np.where(men, aligned.WHD020.between(126, 299), aligned.WHD020.between(100, 274))
    # NHIS suppresses both measurements if either falls outside its public-use range.
    suppress = (aligned.WHD010.notna() & ~height_in_range) | (aligned.WHD020.notna() & ~weight_in_range)
    aligned.loc[suppress, ["WHD010", "WHD020"]] = np.nan
    return aligned


def elastic_net_coefficients(x, labels, c, *, class_weight="balanced"):
    """Fit a weighted elastic net with an unpenalized intercept."""
    n, d = x.shape
    y = np.asarray(labels, dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("The training sample must contain both outcome classes")
    weight = compute_sample_weight(class_weight, y) / n
    l1 = L1_RATIO / (c * n)
    l2 = (1 - L1_RATIO) / (c * n)

    def loss_and_gradient(parts):
        beta = parts[:d] - parts[d:2 * d]
        logit = x @ beta + parts[-1]
        loss = weight @ np.logaddexp(0, (1 - 2 * y) * logit)
        loss += l1 * parts[:-1].sum() + 0.5 * l2 * (beta @ beta)
        error = weight * (special.expit(logit) - y)
        gradient = x.T @ error + l2 * beta
        return loss, np.r_[gradient + l1, -gradient + l1, error.sum()]

    result = minimize(loss_and_gradient, np.zeros(2 * d + 1), jac=True,
                      method="L-BFGS-B", bounds=[(0, None)] * (2 * d) + [(None, None)],
                      options={"maxiter": 3000, "ftol": 1e-11, "gtol": 1e-6})
    if not result.success:
        raise RuntimeError(f"Elastic net did not converge: {result.message}")
    return result.x[:d] - result.x[d:2 * d], result.x[-1]


def source_score(source, labels, aligned, dictionary):
    """Only NHIS learns the survey feature encoding, coefficients, and intercept."""
    a, b = logreg_matrix(source, aligned, dictionary)
    beta, intercept = elastic_net_coefficients(a, labels, SOURCE_C)
    return b @ beta + intercept


def model_score(x_train, x_test, labels, c):
    coefficients, intercept = elastic_net_coefficients(x_train, labels, c)
    return special.expit(x_test @ coefficients + intercept), coefficients[-1]
