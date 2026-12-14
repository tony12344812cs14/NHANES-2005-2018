"""Compare the Step 31 SMOTE to mixed-type resampling in the Elastic Net branch."""

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from nhanes.e2_analysis import OUTPUT as STEP31, add_comparison, baseline_scores, fit_elastic, save_comparisons, smote
from nhanes.loco import logreg_preprocessor
from nhanes.nhis_transfer import elastic_net_coefficients
from nhanes.paths import RESULTS
from nhanes.tabpfn_loco import IDENTITY, SEED, load_predictions, write_csv


SMOTE_CASE = "elastic_smote25"
SMOTENC_CASE = "elastic_smotenc25"
POSITIVE_FRACTION = 0.25


def elastic_scores(train, test, labels, *, class_weight=None):
    beta, intercept = elastic_net_coefficients(train, labels, 0.01, class_weight=class_weight)
    return expit(test @ beta + intercept)


def smote_category_audit(generated, transformer):
    encoder = transformer.named_transformers_["cat"]
    widths = [len(levels) if infrequent is None else len(levels) - len(infrequent) + 1
              for levels, infrequent in zip(encoder.categories_, encoder.infrequent_categories_)]
    starts = np.r_[0, np.cumsum(widths[:-1])]
    encoded = generated[:, transformer.output_indices_["cat"]]
    fractional = (encoded > 1e-12) & (encoded < 1 - 1e-12)
    mixed_groups = np.logical_or.reduceat(fractional, starts, axis=1).sum(axis=1)
    return {
        "smote_rows_with_mixed_category": float(np.mean(mixed_groups > 0)),
        "smote_mixed_categories_per_row": float(mixed_groups.mean()),
    }


def category_aware_sample(prepared, transformer, labels, categorical, seed):
    from imblearn.over_sampling import SMOTENC

    numeric = transformer.transformers[0][2]
    continuous = [name for name in numeric if not name.endswith("__na")]
    skip_flags = [name for name in numeric if name.endswith("__na")]
    preserved = [*categorical, *skip_flags]
    numeric_encoder = transformer.named_transformers_["num"]
    standardized = numeric_encoder.transform(prepared[numeric])
    if standardized.shape[1] != len(numeric):
        raise ValueError("Every SMOTENC continuous field and skip flag must have a fitted scale")
    scaled = pd.DataFrame(standardized[:, :len(continuous)], index=prepared.index, columns=continuous)
    mixed = pd.concat([prepared[preserved], scaled], axis=1)
    target_positive = round(np.count_nonzero(labels == 0) * POSITIVE_FRACTION / (1 - POSITIVE_FRACTION))
    sampler = SMOTENC(categorical_features=preserved, sampling_strategy={1: target_positive}, random_state=seed)
    resampled, target = sampler.fit_resample(mixed, labels)
    synthetic = resampled.iloc[len(labels):].copy()

    unseen = sum(len(set(synthetic[name]) - set(prepared[name])) for name in preserved)
    if unseen:
        raise ValueError(f"SMOTENC generated {unseen} unseen training levels")
    scaler = numeric_encoder.named_steps["standardscaler"]
    synthetic[continuous] = (synthetic[continuous] * scaler.scale_[:len(continuous)]
                             + scaler.mean_[:len(continuous)])
    for flag in skip_flags:
        # Apply the true fold's median to a selected not-applicable value.
        synthetic.loc[synthetic[flag].eq(1), flag.removesuffix("__na")] = np.nan
    return transformer.transform(synthetic), target, unseen


def score_fold(train, test, features, categorical, dictionary, seed):
    with threadpool_limits(limits=1):
        transformer, convert = logreg_preprocessor(train[features], dictionary)
        prepared = convert(train[features])
        real = transformer.fit_transform(prepared)
        encoded_test = transformer.transform(convert(test[features]))
        labels = train.depression.to_numpy()

        reference = fit_elastic(train, test, features, dictionary)
        recoded = elastic_scores(real, encoded_test, labels, class_weight="balanced")
        coding_diff = float(np.max(np.abs(reference - recoded)))
        print(f"{test.cycle.iloc[0]} coding check: max |difference| = {coding_diff:.8g}", flush=True)
        if coding_diff > 0.001:
            raise ValueError("The shared coding does not reproduce the original Elastic Net predictions")

        sampled, smote_labels = smote(real, labels, seed, POSITIVE_FRACTION)
        audit = smote_category_audit(sampled[len(labels):], transformer)
        smote_score = elastic_scores(sampled, encoded_test, smote_labels)
        generated, smotenc_labels, unseen = category_aware_sample(prepared, transformer, labels, categorical, seed)
        np.testing.assert_array_equal(smotenc_labels, smote_labels)
        category_score = elastic_scores(np.vstack((real, generated)), encoded_test, smotenc_labels)

    return test[IDENTITY].assign(score=smote_score, smotenc=category_score), {
        "n_train": len(labels), "n_synthetic": len(generated),
        "resampled_positive_rate": float(smotenc_labels.mean()), "coding_max_abs_difference": coding_diff,
        "smotenc_unseen_levels": unseen, **audit,
    }


def run_smotenc(data, features, categorical, dictionary, out):
    if len(categorical) != 162:
        raise ValueError("Expected 162 original categorical fields")
    cache = RESULTS / "step32_qa_followup" / "smotenc"
    cache.mkdir(parents=True, exist_ok=True)
    records, direct, audits = [], [], []
    for cycle in sorted(data.cycle.unique()):
        train, test = data.loc[data.cycle.ne(cycle)], data.loc[data.cycle.eq(cycle)]
        score_path, audit_path = cache / f"fold_{cycle}.csv.gz", cache / f"audit_{cycle}.csv"
        if not score_path.is_file() or not audit_path.is_file():
            print(f"{cycle}: fitting Elastic Net with SMOTE and SMOTENC", flush=True)
            predictions, audit = score_fold(train, test, features, categorical, dictionary, SEED + int(cycle[:4]))
            write_csv(predictions, score_path)
            write_csv(pd.DataFrame([{"cycle": cycle, **audit}]), audit_path)
        predictions = load_predictions(score_path, test, float_precision="round_trip")
        audits.append(pd.read_csv(audit_path))
        tabpfn, elastic, source = baseline_scores(test, cycle)
        add_comparison(records, test, SMOTE_CASE, tabpfn, predictions.score, (tabpfn, elastic), source)
        add_comparison(records, test, SMOTENC_CASE, tabpfn, predictions.smotenc, (tabpfn, elastic), source)
        add_comparison(direct, test, SMOTENC_CASE, tabpfn, predictions.smotenc, (tabpfn, predictions.score), "Step 32 SMOTE")
        print(f"{cycle}: predictions paired", flush=True)

    save_comparisons(records, out, "smotenc")
    save_comparisons(direct, out, "smotenc_vs_smote")
    write_csv(pd.concat(audits, ignore_index=True), out / "smote_category_audit.csv")
    step31 = pd.read_csv(STEP31 / "imbalance_folds.csv").query("case == @SMOTE_CASE").set_index("cycle")
    rerun = pd.read_csv(out / "smotenc_folds.csv").query("case == @SMOTE_CASE").set_index("cycle")
    np.testing.assert_allclose(rerun.delta_auroc, step31.loc[rerun.index, "delta_auroc"], atol=1e-5, rtol=0)
    print(f"SMOTE ΔAUROC: Step 31 {step31.delta_auroc.mean():+.8f}, this run {rerun.delta_auroc.mean():+.8f}", flush=True)
