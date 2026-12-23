"""Reproduce the audit that retired version 1 of this project."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OrdinalEncoder

from . import config as cfg

V1_FEATURES = [
    "Institutional_Strength_Base",
    "Education_Index",
    "Urban_Population_Pct",
    "Governance_Average",
    "Region",
    "Population_Millions",
    "Island_Nation",
    "Small_State",
    "Oil_Gas_Exporter",
    "Mineral_Rich",
]


def load_legacy() -> pd.DataFrame:
    """The dataset used by version 1."""
    return pd.read_csv(cfg.LEGACY_CSV)


def audit_legacy(panel: pd.DataFrame) -> dict:
    """Measure duplication, leakage, implausible values and the real test performance."""
    df = load_legacy()
    X = df[V1_FEATURES].copy()
    X[["Region"]] = OrdinalEncoder().fit_transform(X[["Region"]])
    y = df["Status"]
    split = {"test_size": 0.2, "random_state": cfg.SEED, "stratify": y}
    X_train, X_test, y_train, y_test = train_test_split(X, y, **split)
    model = AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=cfg.SEED)
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=StratifiedKFold(5)).mean()
    predicted = model.fit(X_train, y_train).predict(X_test)

    # Institutional_Strength_Base is one constant per region, so a threshold on it is a region list.
    rule = (df["Institutional_Strength_Base"] >= 0.7).astype(int)
    singapore = df[df["Country"] == "Singapore"]["Population_Millions"].tolist()
    actual = panel.query("iso3 == 'sgp' and year == 2024")["population"].iloc[0] / 1e6
    return {
        "rows": len(df),
        "unique_countries": int(df["Country"].nunique()),
        "positives": int(y.sum()),
        "majority_baseline": float((y == 0).mean()),
        "leaky_values_per_region": int(
            df.groupby("Region")["Institutional_Strength_Base"].nunique().max()
        ),
        "v1_cv_accuracy": float(cv_accuracy),
        "v1_test_accuracy": accuracy_score(y_test, predicted),
        "v1_test_recall": recall_score(y_test, predicted),
        "v1_test_balanced_accuracy": balanced_accuracy_score(y_test, predicted),
        "v1_test_positives": int(y_test.sum()),
        "one_rule_accuracy": accuracy_score(y, rule),
        "singapore_population_v1": singapore,
        "singapore_population_actual": float(actual),
    }
