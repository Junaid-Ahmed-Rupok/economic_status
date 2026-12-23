"""Build, validate and slice the World Development Indicators snapshot."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from urllib.request import urlopen

import pandas as pd

from . import config as cfg

log = logging.getLogger(__name__)

EXTRA_SERIES = {cfg.INCOME_COLUMN: "ny_gnp_pcap_cd", "population": "sp_pop_totl"}


@dataclass(frozen=True)
class Snapshot:
    """A cross-section of countries as they looked in one year."""

    year: int
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame


def _download(path: str) -> pd.DataFrame:
    with urlopen(cfg.SOURCE_URL + path, timeout=90) as response:
        return pd.read_csv(io.BytesIO(response.read()), keep_default_na=True)


def _download_series(item: tuple[str, str]) -> pd.Series:
    column, code = item
    frame = _download(f"datapoints/ddf--datapoints--{code}--by--geo--time.csv")
    frame = frame.rename(columns={"geo": "iso3", "time": "year", code: column})
    frame = frame[frame["year"] >= cfg.FIRST_PANEL_YEAR]
    return frame.set_index(["iso3", "year"])[column]


def refresh() -> None:
    """Re-download every series and overwrite the committed snapshot."""
    series = {i.column: i.code for i in cfg.INDICATORS} | EXTRA_SERIES
    with ThreadPoolExecutor(max_workers=6) as pool:
        columns = list(pool.map(_download_series, series.items()))
    panel = pd.concat(columns, axis=1).sort_index()
    for iso3, year, column in cfg.KNOWN_ERRORS:
        panel.loc[(iso3, year), column] = float("nan")
    panel = panel.reset_index()

    countries = _download("ddf--entities--geo--country.csv")
    countries = countries.rename(
        columns={
            "country": "iso3",
            "world_6region": "region",
            "iso3166_1_numeric": "iso_numeric",
        }
    )[["iso3", "name", "region", "iso_numeric", "latitude", "longitude"]]
    countries = countries[countries["iso3"].isin(panel["iso3"])].sort_values("iso3")
    countries["iso_numeric"] = countries["iso_numeric"].astype("Int64")

    validate_panel(panel)
    cfg.PANEL_CSV.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(cfg.PANEL_CSV, index=False, float_format="%.6g", lineterminator="\n")
    countries.to_csv(cfg.COUNTRIES_CSV, index=False, lineterminator="\n")
    manifest = {
        "source": "World Bank, World Development Indicators (CC BY 4.0)",
        "mirror": cfg.SOURCE_URL,
        "retrieved": date.today().isoformat(),
        "rows": len(panel),
        "series": series,
        "sha256": {p.name: file_sha256(p) for p in (cfg.PANEL_CSV, cfg.COUNTRIES_CSV)},
    }
    cfg.MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("Saved %d country-years for %d economies", len(panel), panel["iso3"].nunique())


def file_sha256(path) -> str:
    """Hash a text file, ignoring platform line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def validate_panel(panel: pd.DataFrame) -> None:
    """Fail loudly on the faults that invalidated the v1 dataset."""
    if panel.duplicated(["iso3", "year"]).any():
        raise ValueError("Duplicate country-year rows")
    for ind in cfg.INDICATORS:
        values = panel[ind.column].dropna()
        if values.empty:
            raise ValueError(f"{ind.column} has no data")
        if not values.between(ind.low, ind.high).all():
            raise ValueError(
                f"{ind.column} outside [{ind.low}, {ind.high}]: {values.min()} to {values.max()}"
            )
    if (panel[cfg.INCOME_COLUMN].dropna() <= 0).any():
        raise ValueError("GNI per capita must be positive")


def load_panel() -> pd.DataFrame:
    """Load the committed snapshot (no network needed)."""
    panel = pd.read_csv(cfg.PANEL_CSV)
    validate_panel(panel)
    return panel


def load_countries() -> pd.DataFrame:
    """Country names, regions and coordinates, indexed by ISO3 code."""
    return pd.read_csv(cfg.COUNTRIES_CSV, dtype={"iso_numeric": "Int64"}).set_index("iso3")


def make_snapshot(panel: pd.DataFrame, year: int) -> Snapshot:
    """Describe each country using only observations dated ``year`` or earlier."""
    window = panel[panel["year"].between(year - cfg.LOOKBACK_YEARS, year)].sort_values("year")
    X = window.groupby("iso3")[list(cfg.FEATURES)].last()

    current = panel[panel["year"] == year].set_index("iso3")
    income = current[cfg.INCOME_COLUMN].dropna()
    X = X.loc[X.index.intersection(income.index)]
    X = X[X.isna().sum(axis=1) <= cfg.MAX_MISSING].sort_index()

    y = (income.loc[X.index] > cfg.HIGH_INCOME_THRESHOLD[year]).astype(int).rename("high_income")
    meta = load_countries().reindex(X.index)
    meta[[cfg.INCOME_COLUMN, "population"]] = current.loc[
        X.index, [cfg.INCOME_COLUMN, "population"]
    ]
    return Snapshot(year, X, y, meta)
