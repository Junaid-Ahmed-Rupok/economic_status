"""Tests for the claims that matter: clean data, no leakage, honest numbers."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from economic_status import backtest, cli, modeling
from economic_status import config as cfg
from economic_status import data as data_module


@pytest.fixture(scope="session")
def panel() -> pd.DataFrame:
    return data_module.load_panel()


@pytest.fixture(scope="session")
def snap(panel):
    return data_module.make_snapshot(panel, cfg.REFERENCE_YEAR)


@pytest.fixture(scope="session")
def metrics() -> dict:
    return json.loads(cfg.METRICS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def fitted(snap):
    return modeling.candidates()["Logistic regression"].fit(snap.X, snap.y)


# Data


def test_snapshot_matches_manifest():
    manifest = json.loads(cfg.MANIFEST_JSON.read_text(encoding="utf-8"))
    for path in (cfg.PANEL_CSV, cfg.COUNTRIES_CSV):
        assert data_module.file_sha256(path) == manifest["sha256"][path.name]


def test_validation_rejects_v1_faults(panel):
    with pytest.raises(ValueError, match="Duplicate"):
        data_module.validate_panel(pd.concat([panel, panel.head(1)]))
    broken = panel.copy()
    broken.loc[0, "life_expectancy"] = 900
    with pytest.raises(ValueError, match="life_expectancy"):
        data_module.validate_panel(broken)


def test_one_row_per_country(snap):
    assert snap.X.index.is_unique
    assert snap.X.index.equals(snap.y.index)


def test_label_is_the_official_rule(snap):
    expected = snap.meta[cfg.INCOME_COLUMN] > cfg.HIGH_INCOME_THRESHOLD[cfg.REFERENCE_YEAR]
    assert (snap.y == expected).all()


# Leakage


def test_no_monetary_features():
    # World Bank code fragments for national accounts, prices and money-denominated series.
    money = re.compile(r"^(ny|ne|nv|nd|gc|fp|fm|fs|bx|bm|bn|bg|dt|pa)_|_(cd|kd|cn|kn|pp)(_|$)")
    assert cfg.INCOME_COLUMN not in cfg.FEATURES
    assert [i.code for i in cfg.INDICATORS if money.search(i.code)] == []


def test_snapshot_cannot_see_the_future(panel):
    year = cfg.BACKTEST_YEAR
    changed = panel.copy()
    changed.loc[changed["year"] > year, list(cfg.FEATURES)] = 1.0
    before = data_module.make_snapshot(panel, year)
    after = data_module.make_snapshot(changed, year)
    pd.testing.assert_frame_equal(before.X, after.X)


def test_out_of_fold_never_scores_a_training_row(snap):
    class Spy:
        """Fails if asked to predict a row that it was trained on."""

        def get_params(self, deep=False):
            return {}

        def fit(self, X, y):
            self.seen = set(X.index)
            return self

        def predict_proba(self, X):
            assert self.seen.isdisjoint(X.index)
            return np.full((len(X), 2), 0.5)

    assert (modeling.out_of_fold(Spy(), snap.X, snap.y, repeats=1) == 0.5).all()


# Modelling


def test_one_standard_error_rule_prefers_simple():
    table = pd.DataFrame(
        {"log_loss": [0.60, 0.25, 0.24], "log_loss_se": [0.01, 0.02, 0.02]},
        index=["baseline", "simple", "complex"],
    )
    assert modeling.select_model(table) == "simple"


def test_contributions_rebuild_the_probability(snap, fitted):
    log_odds = modeling.contributions(fitted, snap.X).sum(axis=1) + fitted[-1].intercept_[0]
    np.testing.assert_allclose(1 / (1 + np.exp(-log_odds)), fitted.predict_proba(snap.X)[:, 1])


def test_extreme_value_has_bounded_influence(snap, fitted):
    row = snap.X.loc[["bgd"]].copy()
    row["co2_per_capita"] = 1e6
    effect = modeling.contributions(fitted, row)["co2_per_capita"].iloc[0]
    coef = modeling.linear_parameters(fitted).loc["co2_per_capita", "coef"]
    assert effect == pytest.approx(cfg.MAX_ABS_Z * coef)


def test_performance_has_not_regressed(snap, metrics):
    model = clone(modeling.candidates()[metrics["selected_model"]])
    probability = modeling.out_of_fold(model, snap.X, snap.y, repeats=2)
    auc = modeling.summarise(snap.y, probability)["roc_auc"]
    assert auc == pytest.approx(metrics["headline"]["roc_auc"], abs=0.01)


def test_backtest_only_ranks_countries_below_the_line(panel):
    frame = backtest.backtest(panel, 2010, "Logistic regression", repeats=1)
    assert (frame[cfg.INCOME_COLUMN] <= cfg.HIGH_INCOME_THRESHOLD[2010]).all()


# Published artefacts


def test_explorer_uses_the_same_model(snap, fitted):
    text = cfg.WEB_DATA_JS.read_text(encoding="utf-8")
    web = json.loads(text.removeprefix("window.MODEL=").rstrip().rstrip(";"))
    params = modeling.linear_parameters(fitted)
    np.testing.assert_allclose([i["coef"] for i in web["indicators"]], params["coef"], rtol=1e-3)
    assert len(web["countries"]) == len(snap.X)


def test_readme_numbers_match_metrics(metrics):
    readme = (cfg.ROOT / "README.md").read_text(encoding="utf-8")
    for name, row in metrics["benchmark"].items():
        cells = [row[k] for k in ("roc_auc", "average_precision", "balanced_accuracy", "log_loss")]
        line = next(x for x in readme.splitlines() if x.startswith("|") and name in x)
        assert re.findall(r"\d\.\d{3}", line) == [f"{v:.3f}" for v in cells], name
    headline, past, v1 = metrics["headline"], metrics["backtest"], metrics["v1_audit"]
    low, high = headline["roc_auc_ci"]
    for claim in (
        f"{headline['n']} countries",
        f"{headline['roc_auc']:.3f} (95% interval {low:.3f} to {high:.3f})",
        f"{past['hits_top_10']} of its top 10",
        f"{past['auc_model']:.2f} against {past['auc_income']:.2f}",
        f"{v1['v1_cv_accuracy']:.1%}",
        f"{v1['one_rule_accuracy']:.1%}",
    ):
        assert claim in readme, claim


def test_cli_explains_a_country(capsys):
    cli.main(["explain", "Bangladesh"])
    assert "Bangladesh (2024)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Did you mean"):
        cli.main(["explain", "Bangla"])
