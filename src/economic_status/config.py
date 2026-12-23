"""Single source of truth: paths, indicators, thresholds and modelling constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PANEL_CSV = ROOT / "data" / "wdi_panel.csv"
COUNTRIES_CSV = ROOT / "data" / "countries.csv"
MANIFEST_JSON = ROOT / "data" / "manifest.json"
LEGACY_CSV = ROOT / "data" / "legacy" / "governance_v1.csv"
METRICS_JSON = ROOT / "reports" / "metrics.json"
PREDICTIONS_CSV = ROOT / "reports" / "predictions.csv"
BACKTEST_CSV = ROOT / "reports" / "backtest_2010.csv"
ASSETS = ROOT / "assets"
WEB_DATA_JS = ROOT / "docs" / "data.js"

SOURCE_URL = (
    "https://raw.githubusercontent.com/open-numbers/"
    "ddf--open_numbers--world_development_indicators/master/"
)

SEED = 42
REFERENCE_YEAR = 2024
BACKTEST_YEAR = 2010
FIRST_PANEL_YEAR = 2000
LOOKBACK_YEARS = 5  # use the latest observation at most this many years old
MAX_MISSING = 5  # drop countries missing more indicators than this
INCOME_COLUMN = "gni_per_capita"
MAX_ABS_Z = 3.0  # cap on how far one unusual value can push the logistic model

# Upstream glitches, masked so the last credible observation is used instead.
# Fiji: 112 mobile subscriptions per 100 people in 2022, then 361 and 574.
KNOWN_ERRORS: tuple[tuple[str, int, str], ...] = (
    ("fji", 2023, "mobile"),
    ("fji", 2024, "mobile"),
)


@dataclass(frozen=True)
class Indicator:
    """One World Development Indicator used as a model input."""

    column: str
    code: str
    label: str
    unit: str
    low: float
    high: float


# None of these is denominated in money. The label is derived from GNI per capita, so any
# income, output, price or spending variable would leak the answer. A test enforces this.
INDICATORS: tuple[Indicator, ...] = (
    Indicator("life_expectancy", "sp_dyn_le00_in", "Life expectancy", "years", 10, 90),
    Indicator("infant_mortality", "sp_dyn_imrt_in", "Infant mortality", "per 1,000 births", 0, 250),
    Indicator("fertility", "sp_dyn_tfrt_in", "Fertility", "births per woman", 0, 9),
    Indicator("population_65_plus", "sp_pop_65up_to_zs", "Population aged 65+", "%", 0, 50),
    Indicator("urban_population", "sp_urb_totl_in_zs", "Urban population", "%", 0, 100),
    Indicator("electricity_access", "eg_elc_accs_zs", "Electricity access", "%", 0, 100),
    Indicator("internet_users", "it_net_user_zs", "Internet users", "%", 0, 100),
    Indicator("broadband", "it_net_bbnd_p2", "Fixed broadband", "per 100 people", 0, 90),
    Indicator("mobile", "it_cel_sets_p2", "Mobile subscriptions", "per 100 people", 0, 600),
    Indicator("tertiary_enrolment", "se_ter_enrr", "Tertiary enrolment", "% gross", 0, 200),
    Indicator("agriculture_jobs", "sl_agr_empl_zs", "Jobs in agriculture", "%", 0, 100),
    Indicator("vulnerable_jobs", "sl_emp_vuln_zs", "Vulnerable employment", "%", 0, 100),
    Indicator("co2_per_capita", "en_ghg_co2_pc_ce_ar5", "CO₂ per person", "tonnes", 0, 250),
    Indicator("basic_water", "sh_h2o_basw_zs", "Basic drinking water", "%", 0, 100),
    Indicator("renewable_energy", "eg_fec_rnew_zs", "Renewable energy use", "%", 0, 100),
    Indicator("physicians", "sh_med_phys_zs", "Physicians", "per 1,000 people", 0, 15),
    Indicator(
        "female_labour", "sl_tlf_cact_fe_zs", "Women in the labour force", "% of women 15+", 0, 100
    ),
)
FEATURES: tuple[str, ...] = tuple(i.column for i in INDICATORS)
LABELS: dict[str, str] = {i.column: i.label for i in INDICATORS}

# World Bank high-income line: GNI per capita (Atlas method, current US$) must exceed this.
# Keyed by the data year; the classification takes effect on 1 July of the following year.
HIGH_INCOME_THRESHOLD: dict[int, int] = {
    2005: 10_725,
    2006: 11_115,
    2007: 11_455,
    2008: 11_905,
    2009: 12_195,
    2010: 12_275,
    2011: 12_475,
    2012: 12_615,
    2013: 12_745,
    2014: 12_735,
    2015: 12_475,
    2016: 12_235,
    2017: 12_055,
    2018: 12_375,
    2019: 12_535,
    2020: 12_695,
    2021: 13_205,
    2022: 13_845,
    2023: 14_005,
    2024: 13_935,
    2025: 14_375,
}
