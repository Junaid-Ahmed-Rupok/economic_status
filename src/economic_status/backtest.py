"""Do the model's past "mistakes" turn into high-income countries?"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as cfg
from .data import make_snapshot
from .modeling import bootstrap_interval, candidates, out_of_fold

OUTCOME_YEARS = (2024, 2025)


def reached_high_income(panel: pd.DataFrame) -> pd.Series:
    """True if a country was above the official line in 2024 or 2025."""
    recent = panel[panel["year"].isin(OUTCOME_YEARS)].dropna(subset=[cfg.INCOME_COLUMN])
    above = recent[cfg.INCOME_COLUMN] > recent["year"].map(cfg.HIGH_INCOME_THRESHOLD)
    return above.groupby(recent["iso3"]).any()


def backtest(panel: pd.DataFrame, year: int, model_name: str, repeats: int = 10) -> pd.DataFrame:
    """Rank countries that were not yet high income in ``year`` by model probability."""
    snap = make_snapshot(panel, year)
    probability = out_of_fold(candidates()[model_name], snap.X, snap.y, repeats=repeats)
    frame = snap.meta[["name", "region", cfg.INCOME_COLUMN]].assign(probability=probability)
    frame = frame[snap.y == 0]
    frame["reached"] = reached_high_income(panel).reindex(frame.index)
    frame = frame.dropna(subset=["reached"]).astype({"reached": bool})
    return frame.sort_values("probability", ascending=False)


def score(frame: pd.DataFrame, top: int = 10) -> dict:
    """Compare the ranking with chance and with the obvious rival: current income."""
    return {
        "n": len(frame),
        "reached": int(frame["reached"].sum()),
        "base_rate": frame["reached"].mean(),
        f"hits_top_{top}": int(frame.head(top)["reached"].sum()),
        "auc_model": roc_auc_score(frame["reached"], frame["probability"]),
        "auc_model_ci": bootstrap_interval(frame["reached"], frame["probability"]),
        "auc_income": roc_auc_score(frame["reached"], frame[cfg.INCOME_COLUMN]),
        "auc_income_ci": bootstrap_interval(frame["reached"], frame[cfg.INCOME_COLUMN]),
        "hits_top_10_income": int(frame.nlargest(top, cfg.INCOME_COLUMN)["reached"].sum()),
    }
