"""Core modelling, DeLong evaluation, stratified analysis, SHAP, and stability modules."""

import numpy as np
import pandas as pd
import xgboost as xgb
from lingam import DirectLiNGAM
from lingam.utils import make_prior_knowledge, predict_adaptive_lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from labels import GROUPS, LABELS

ALGORITHMS = ("LR", "RF", "XGB")


# ------------------------------------------------------------------
# 1. Data split & model specifications
# ------------------------------------------------------------------
def split(y, test_size=0.2, random_state=42):
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y))
    return train_idx, test_idx


def estimator(algorithm):
    if algorithm == "LR":
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=1, max_iter=500, tol=1e-8)
        )
    if algorithm == "RF":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=6,
        )
    if algorithm == "XGB":
        return XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            tree_method="hist",
            random_state=42,
            n_jobs=6,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")


def cross_validate(x, y, train, out):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for number, (fit, val) in enumerate(folds.split(train, y.iloc[train]), 1):
        i, j = train[fit], train[val]
        row = dict(
            fold=number,
            n_train=len(i),
            n_validation=len(j),
            fractures=int(y.iloc[j].sum()),
        )
        for alg in ALGORITHMS:
            model = estimator(alg).fit(x.iloc[i], y.iloc[i])
            row[alg] = roc_auc_score(y.iloc[j], model.predict_proba(x.iloc[j])[:, 1])
        print("Fold", number, flush=True)
        rows.append(row)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "folds.csv", index=False)
    scores[list(ALGORITHMS)].agg(["mean", "std"]).T.to_csv(out / "cv_summary.csv")


# ------------------------------------------------------------------
# 2. Paired DeLong evaluation, strata & SHAP contributions
# ------------------------------------------------------------------
def placements(values, reference):
    order = np.sort(reference)
    return (
        np.searchsorted(order, values, "left") + np.searchsorted(order, values, "right")
    ) / (2 * len(order))


def interval(pos, neg):
    estimate = pos.mean()
    margin = 1.959964 * np.sqrt(pos.var(ddof=1) / len(pos) + neg.var(ddof=1) / len(neg))
    return dict(estimate=estimate, low=estimate - margin, high=estimate + margin)


def delong(y, scores):
    if min(sum(y == 1), sum(y == 0)) < 2:
        raise ValueError("At least 2 cases and 2 controls are required.")
    parts = {}
    for name, pred in scores.items():
        case = pred[y == 1]
        control = pred[y == 0]
        parts[name] = (placements(case, control), 1 - placements(control, case))
    result = {key: interval(*values) for key, values in parts.items()}
    for reduced in ["E", "D", "F"]:
        result["G-" + reduced] = interval(
            *(a - b for a, b in zip(parts["G"], parts[reduced], strict=True))
        )
    return result


def strata(test):
    yield "All", "All", np.ones(len(test), dtype=bool)
    for code, sex in enumerate(["Women", "Men"]):
        for label, age in [
            ("65–74", test.age < 75),
            ("75–84", test.age.between(75, 84)),
            ("≥85", test.age >= 85),
        ]:
            yield sex, label, (test.sex_code.eq(code) & age).to_numpy()


def contributions(model, test, name, out):
    data = xgb.DMatrix(test, nthread=5)
    booster = model.get_booster()
    values = booster.predict(data, pred_contribs=True)
    np.testing.assert_allclose(
        values.sum(1), booster.predict(data, output_margin=True), rtol=1e-5, atol=2e-5
    )
    shap = values[:, :-1]
    mean = pd.Series(
        np.abs(shap.astype(float)).mean(0), index=test.columns, name="mean_abs_SHAP"
    ).sort_values(ascending=False)
    mean.to_csv(out / f"shap_{name}.csv", index_label="feature")
    idx = np.random.default_rng(2026).choice(len(test), 5000, replace=False)
    return shap[idx], test.values[idx], list(test.columns), mean.head(15)


def evaluate(x, y, train, test, out):
    target = y.iloc[test].to_numpy()
    rows = []
    curves = {}
    plots = {}
    for alg in ALGORITHMS:
        scores = {}
        curves[alg] = {}
        for key, cols in GROUPS.items():
            print(alg, key, flush=True)
            features = x[cols]
            valid = features.iloc[test]
            model = estimator(alg).fit(features.iloc[train], y.iloc[train])
            scores[key] = model.predict_proba(valid)[:, 1]
            curves[alg][key] = roc_curve(target, scores[key])[:2]
            if alg == "XGB" and key in ["B", "C", "G"]:
                plots[key] = contributions(model, valid, key, out)
        for sex, age, mask in strata(x.iloc[test]):
            sub = {key: p[mask] for key, p in scores.items()}
            outcome = target[mask]
            for key, stats in delong(outcome, sub).items():
                if key in scores and sex == "All":
                    stats["AP"] = average_precision_score(target, scores[key])
                    stats["Brier"] = brier_score_loss(target, scores[key])
                rows.append(
                    dict(
                        algorithm=alg,
                        model=key,
                        sex=sex,
                        age=age,
                        n=len(outcome),
                        cases=outcome.sum(),
                        **stats,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(out / "performance.csv", index=False)
    return table, curves, plots


# ------------------------------------------------------------------
# 3. DirectLiNGAM fracture-equation resampling stability
# ------------------------------------------------------------------
def equation(data, columns, verify=False):
    mask = data.std(0) > 0
    if not mask[-1]:
        raise ValueError("Outcome has zero variance in resample.")
    if not mask.all():
        data = data[:, mask]
    z = (data - data.mean(0)) / data.std(0)
    names = columns[mask[:-1]]
    target = len(names)
    beta = predict_adaptive_lasso(z, list(range(target)), target)
    if verify:
        prior = make_prior_knowledge(
            target + 1,
            exogenous_variables=[names.get_loc(c) for c in ("age", "sex_code")],
            sink_variables=[target],
        )
        graph = DirectLiNGAM(random_state=1000, prior_knowledge=prior).fit(z)
        np.testing.assert_allclose(graph.adjacency_matrix_[-1, :-1], beta, atol=1e-7)
    return pd.Series(beta, index=names).reindex(columns)


def estimate_stability(x, y, train, out, verify=False):
    data = x.assign(fracture=y).iloc[train].to_numpy(dtype=float)
    beta = equation(data, x.columns)
    rows = {}
    for seed in range(1000, 1100):
        idx = np.random.default_rng(seed).integers(len(data), size=10000)
        rows[seed] = equation(data[idx], x.columns, verify and seed == 1000)
    runs = pd.DataFrame(rows).T
    runs.to_csv(out / "resamples.csv", index_label="seed")
    return beta, runs


def report_stability(shap, beta, runs, out):
    if (
        not (set(shap.index) == set(beta.index) == set(runs.columns) == set(LABELS))
        or not shap.index.is_unique
    ):
        raise ValueError("Feature codes do not match LABELS.")
    selected = runs.abs() > 0
    result = pd.DataFrame(
        {
            "predictor": pd.Series(LABELS),
            "mean_abs_SHAP": shap,
            "full_train_beta": beta,
            "estimable": runs.count(),
            "selected": selected.sum(),
            "frequency_100": selected.mean(),
            "median_selected": runs.where(selected).median(),
        }
    )
    result["SHAP_rank"] = shap.rank(ascending=False, method="average")
    result["highlight"] = (result.frequency_100 > 0.80) & (
        result.median_selected.abs() >= 0.02
    )
    result.sort_values(["SHAP_rank", "predictor"]).to_csv(
        out / "selection.csv", index_label="feature"
    )
    summary = []
    for scope, part in [
        ("complete", result[result.estimable == len(runs)]),
        ("all", result),
    ]:
        summary.append(
            dict(
                scope=scope,
                n=len(part),
                rho=part.mean_abs_SHAP.corr(part.frequency_100, method="spearman"),
            )
        )
    pd.DataFrame(summary).to_csv(out / "correlation.csv", index=False)
