"""Model candidates, honest evaluation and explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config as cfg

SCORING = {
    "log_loss": "neg_log_loss",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
}
N_SPLITS = 5


def candidates() -> dict[str, Pipeline]:
    """All models, ordered from simplest to most complex. Imputation is fitted per fold."""

    def impute() -> SimpleImputer:
        return SimpleImputer(strategy="median")

    return {
        "Majority class": make_pipeline(impute(), DummyClassifier(strategy="prior")),
        "Logistic regression": make_pipeline(
            impute(),
            StandardScaler(),
            FunctionTransformer(np.clip, kw_args={"a_min": -cfg.MAX_ABS_Z, "a_max": cfg.MAX_ABS_Z}),
            LogisticRegression(C=0.1, max_iter=5000),
        ),
        "Decision tree": make_pipeline(
            impute(),
            DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=cfg.SEED),
        ),
        "AdaBoost": make_pipeline(
            impute(),
            AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=cfg.SEED),
        ),
        "Random forest": make_pipeline(
            impute(), RandomForestClassifier(400, min_samples_leaf=3, random_state=cfg.SEED)
        ),
        "XGBoost": make_pipeline(
            impute(),
            XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=cfg.SEED,
                n_jobs=1,
            ),
        ),
    }


def benchmark(X: pd.DataFrame, y: pd.Series, repeats: int = 10) -> pd.DataFrame:
    """Repeated stratified cross-validation. Every model sees identical folds."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=repeats, random_state=cfg.SEED)
    rows = {}
    for name, model in candidates().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        row = {}
        for metric in SCORING:
            values = scores[f"test_{metric}"] * (-1 if metric == "log_loss" else 1)
            row[metric] = values.mean()
            # Repeats reuse the same rows, so divide by the folds, not by folds x repeats.
            row[f"{metric}_se"] = values.std(ddof=1) / np.sqrt(N_SPLITS)
        rows[name] = row
    return pd.DataFrame(rows).T.rename_axis("model")


def select_model(results: pd.DataFrame) -> str:
    """One-standard-error rule: the simplest model statistically tied with the best."""
    best = results["log_loss"].idxmin()
    limit = results.loc[best, "log_loss"] + results.loc[best, "log_loss_se"]
    return next(name for name in results.index if results.loc[name, "log_loss"] <= limit)


def out_of_fold(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, repeats: int = 10, folds: int = 10
) -> pd.Series:
    """Mean probability for each country, always from models that never saw that country."""
    total = np.zeros(len(X))
    for repeat in range(repeats):
        splitter = StratifiedKFold(folds, shuffle=True, random_state=cfg.SEED + repeat)
        for train, test in splitter.split(X, y):
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            total[test] += fitted.predict_proba(X.iloc[test])[:, 1]
    return pd.Series(total / repeats, index=X.index, name="probability")


def bootstrap_interval(
    y: np.ndarray, score: np.ndarray, metric=roc_auc_score, n: int = 2000
) -> tuple[float, float]:
    """95% percentile bootstrap over countries."""
    rng = np.random.default_rng(cfg.SEED)
    y, score = np.asarray(y), np.asarray(score)
    draws = []
    while len(draws) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            draws.append(metric(y[idx], score[idx]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def summarise(y: pd.Series, probability: pd.Series) -> dict:
    """Headline metrics from out-of-fold probabilities."""
    predicted = (probability >= 0.5).astype(int)
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "roc_auc": roc_auc_score(y, probability),
        "roc_auc_ci": bootstrap_interval(y, probability),
        "average_precision": average_precision_score(y, probability),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "brier": brier_score_loss(y, probability),
        "confusion": confusion_matrix(y, predicted).tolist(),
    }


def linear_parameters(model: Pipeline) -> pd.DataFrame:
    """Everything needed to reproduce the logistic model by hand (or in JavaScript)."""
    imputer, scaler, logit = model[0], model[1], model[-1]
    return pd.DataFrame(
        {
            "median": imputer.statistics_,
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "coef": logit.coef_[0],
        },
        index=list(cfg.FEATURES),
    )


def contributions(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Exact log-odds contribution of each indicator, relative to the average country."""
    p = linear_parameters(model)
    z = (X.fillna(p["median"]) - p["mean"]) / p["scale"]
    return z.clip(-cfg.MAX_ABS_Z, cfg.MAX_ABS_Z) * p["coef"]


def coefficient_intervals(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, n: int = 500
) -> pd.DataFrame:
    """Bootstrap the standardised coefficients to show which directions are stable."""
    rng = np.random.default_rng(cfg.SEED)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(X), len(X))
        draws.append(clone(model).fit(X.iloc[idx], y.iloc[idx])[-1].coef_[0])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    coef = clone(model).fit(X, y)[-1].coef_[0]
    return pd.DataFrame({"coef": coef, "low": low, "high": high}, index=list(cfg.FEATURES))
