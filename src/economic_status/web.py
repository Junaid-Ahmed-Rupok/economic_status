"""Export the fitted model and country data for the static explorer in docs/."""

from __future__ import annotations

import json

import pandas as pd
from sklearn.pipeline import Pipeline

from . import config as cfg
from .data import Snapshot
from .modeling import linear_parameters


def export(model: Pipeline, snap: Snapshot, out_of_fold: pd.Series) -> dict:
    """Write docs/data.js. The browser repeats the exact logistic calculation."""
    params = linear_parameters(model)
    indicators = [
        {"key": i.column, "label": i.label, "unit": i.unit}
        | {k: float(params.loc[i.column, k]) for k in ("median", "mean", "scale", "coef")}
        | {"min": float(snap.X[i.column].min()), "max": float(snap.X[i.column].max())}
        for i in cfg.INDICATORS
    ]
    fitted = model.predict_proba(snap.X)[:, 1]
    countries = []
    for position, (iso3, row) in enumerate(snap.X.iterrows()):
        meta = snap.meta.loc[iso3]
        countries.append(
            {
                "id": iso3,
                "num": None if pd.isna(meta["iso_numeric"]) else int(meta["iso_numeric"]),
                "name": meta["name"],
                "lat": meta["latitude"],
                "lon": meta["longitude"],
                "gni": meta[cfg.INCOME_COLUMN],
                "high": int(snap.y[iso3]),
                "p": round(float(fitted[position]), 6),
                "oof": round(float(out_of_fold[iso3]), 4),
                "x": [None if pd.isna(v) else float(v) for v in row],
            }
        )
    payload = {
        "year": snap.year,
        "threshold": cfg.HIGH_INCOME_THRESHOLD[snap.year],
        "maxAbsZ": cfg.MAX_ABS_Z,
        "intercept": float(model[-1].intercept_[0]),
        "indicators": indicators,
        "countries": countries,
    }
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    cfg.WEB_DATA_JS.write_text(f"window.MODEL={text};\n", encoding="utf-8")
    return payload
