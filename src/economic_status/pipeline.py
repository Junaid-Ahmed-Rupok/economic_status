"""End-to-end run: evaluate, backtest, audit, explain, draw and export."""

from __future__ import annotations

import json
import logging

import pandas as pd

from . import audit, backtest, figures, modeling, web
from . import config as cfg
from .data import load_panel, make_snapshot

log = logging.getLogger(__name__)
BACKTEST_YEARS = range(2006, 2016)


def _rounded(value):
    if isinstance(value, dict):
        return {str(k): _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    if isinstance(value, int):
        return value
    return round(float(value), 4) if hasattr(value, "__float__") else value


def run() -> dict:
    """Regenerate every number and picture in the repository from the data snapshot."""
    figures.setup()
    cfg.METRICS_JSON.parent.mkdir(exist_ok=True)
    panel = load_panel()
    snap = make_snapshot(panel, cfg.REFERENCE_YEAR)

    log.info("Benchmarking on %d countries", len(snap.X))
    results = modeling.benchmark(snap.X, snap.y)
    chosen = modeling.select_model(results)
    model = modeling.candidates()[chosen]
    if chosen != "Logistic regression":
        raise RuntimeError(f"{chosen} was selected; explanations and the explorer assume logistic")
    probability = modeling.out_of_fold(model, snap.X, snap.y)
    model.fit(snap.X, snap.y)

    log.info("Backtesting")
    shortlist = backtest.backtest(panel, cfg.BACKTEST_YEAR, chosen)
    by_year = {y: backtest.score(backtest.backtest(panel, y, chosen)) for y in BACKTEST_YEARS}

    metrics = _rounded(
        {
            "reference_year": cfg.REFERENCE_YEAR,
            "selected_model": chosen,
            "headline": modeling.summarise(snap.y, probability),
            "benchmark": results.to_dict(orient="index"),
            "backtest": backtest.score(shortlist),
            "backtest_by_year": by_year,
            "v1_audit": audit.audit_legacy(panel),
        }
    )
    cfg.METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    predictions = snap.meta[["name", "region", cfg.INCOME_COLUMN]].assign(
        high_income=snap.y, probability=probability.round(4)
    )
    predictions.to_csv(cfg.PREDICTIONS_CSV, lineterminator="\n")
    shortlist.round(4).to_csv(cfg.BACKTEST_CSV, lineterminator="\n")

    log.info("Drawing figures")
    figures.benchmark(results, chosen)
    figures.backtest(shortlist, panel)
    figures.backtest_years(
        pd.DataFrame(by_year).T.astype({"auc_model": float, "auc_income": float})
    )
    figures.surprises(predictions)
    figures.drivers(modeling.coefficient_intervals(model, snap.X, snap.y))
    contribution = modeling.contributions(model, snap.X).loc["bgd"]
    figures.country(contribution, snap.X.loc["bgd"], "Bangladesh", probability["bgd"])
    figures.audit()
    figures.evaluation(snap.y, probability, metrics["headline"]["confusion"])
    web.export(model, snap, probability)
    return metrics
