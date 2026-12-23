"""Every static figure in the README and model card."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.calibration import calibration_curve

from . import config as cfg
from .audit import load_legacy
from .theme import GRID, HIGH, INK, MUTED, OTHER, SURFACE, apply, save, titled


def _legend(ax, high: str, other: str, **kwargs) -> None:
    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=color, label=label)
        for color, label in ((HIGH, high), (OTHER, other))
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=INK, handletextpad=0.3, **kwargs)


def _dots(ax, x, y, colors, size=90):
    ax.scatter(x, y, s=size, c=colors, edgecolors=SURFACE, linewidths=1.8, zorder=3)


def benchmark(results: pd.DataFrame, chosen: str) -> None:
    """Cross-validated ranking quality for each candidate."""
    data = results.drop(index="Majority class").iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 4.9))
    fig.subplots_adjust(left=0.2, right=0.93, top=0.74, bottom=0.15)
    colors = [HIGH if name == chosen else OTHER for name in data.index]
    ax.hlines(
        data.index,
        data["roc_auc"] - data["roc_auc_se"],
        data["roc_auc"] + data["roc_auc_se"],
        color=colors,
        lw=2,
    )
    _dots(ax, data["roc_auc"], data.index, colors, 120)
    for name, value in data["roc_auc"].items():
        ax.annotate(f"{value:.3f}", (value, name), (0, 11), textcoords="offset points", ha="center")
    ax.set(xlim=(0.85, 1.0), ylim=(-0.5, len(data) - 0.3))
    ax.set_xlabel("ROC AUC (0.5 is guessing, 1.0 is perfect). Bars show ±1 standard error")
    ax.grid(axis="x")
    titled(
        fig,
        "The simplest model ties with the fanciest",
        "10 × 5-fold cross-validation. Gold marks the model picked by the one-standard-error rule.",
    )
    save(fig, "benchmark")


def backtest(frame: pd.DataFrame, panel: pd.DataFrame, top: int = 15) -> None:
    """The 2010 shortlist, and what happened next."""
    data = frame.head(top).iloc[::-1]
    colors = np.where(data["reached"], HIGH, OTHER)
    end = panel[panel["year"] == cfg.REFERENCE_YEAR].set_index("iso3")[cfg.INCOME_COLUMN]
    start_share = data[cfg.INCOME_COLUMN] / cfg.HIGH_INCOME_THRESHOLD[cfg.BACKTEST_YEAR]
    end_share = end.reindex(data.index) / cfg.HIGH_INCOME_THRESHOLD[cfg.REFERENCE_YEAR]
    rows = np.arange(len(data))

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 8.2), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.775, bottom=0.07, wspace=0.08)
    left.barh(rows, data["probability"], height=0.52, color=colors)
    left.axvline(0.5, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    left.text(0.507, -0.8, "50%", color=MUTED, va="center")
    for row, value in zip(rows, data["probability"], strict=True):
        box = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5}
        left.text(value + 0.012, row, f"{value:.0%}", va="center", color=INK, bbox=box)
    left.set_yticks(rows, data["name"])
    left.set(xlim=(0, 0.82), ylim=(-1.1, len(data) - 0.4))
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_title("Model's probability in 2010, blind to income", loc="left", fontsize=13, pad=10)

    right.hlines(rows, start_share, end_share, color=colors, lw=2)
    right.scatter(start_share, rows, s=60, facecolors=SURFACE, edgecolors=colors, lw=2, zorder=3)
    _dots(right, end_share, rows, colors, 100)
    right.axvline(1, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    right.text(1.02, -0.8, "High-income line", color=MUTED, va="center")
    right.set_xlim(0.3, 1.75)
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_title(
        "Income as a share of that line: 2010 (hollow) to 2024 (solid)",
        loc="left",
        fontsize=13,
        pad=10,
    )
    for ax in (left, right):
        ax.grid(axis="x")
    fig.legend(
        handles=[
            Line2D([], [], marker="s", ls="", ms=9, color=c, label=label)
            for c, label in ((HIGH, "High income in 2024 or 2025"), (OTHER, "Not yet"))
        ],
        loc="upper left",
        bbox_to_anchor=(0.033, 0.885),
        ncols=2,
        frameon=False,
        labelcolor=INK,
        handletextpad=0.3,
    )
    titled(
        fig,
        "In 2010 the model called three countries rich too early. All three got there.",
        "The 15 likeliest among countries that were not high income in 2010.",
    )
    save(fig, "backtest")


def backtest_years(scores: pd.DataFrame) -> None:
    """Repeat the backtest from every starting year to rule out a lucky pick."""
    fig, ax = plt.subplots(figsize=(11, 4.9))
    fig.subplots_adjust(left=0.08, right=0.8, top=0.76, bottom=0.12)
    for column, color, label in (
        ("auc_income", OTHER, "Current income"),
        ("auc_model", HIGH, "Model, blind to income"),
    ):
        ax.plot(scores.index, scores[column], color=color, lw=2, marker="o", ms=8, mec=SURFACE)
        ax.annotate(
            f"{label}\n{scores[column].iloc[-1]:.2f}",
            (scores.index[-1], scores[column].iloc[-1]),
            (12, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set(ylim=(0.8, 1.0), xticks=scores.index, yticks=np.arange(0.8, 1.01, 0.05))
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.grid(axis="y")
    titled(
        fig,
        "The model has signal, but current income predicts better",
        "ROC AUC for ranking who becomes high income by 2024 or 2025, by starting year.",
    )
    save(fig, "backtest_years")


LABELLED = {
    "chn": (9, -14), "arg": (-9, 6), "blr": (-8, 9), "guy": (9, 4), "nru": (-9, -4),
    "atg": (9, -4), "pan": (-9, 2), "bgd": (0, 13), "bdi": (0, 11), "cri": (0, -19),
    "syc": (9, -8), "omn": (9, -10), "mne": (-9, -6),
}  # fmt: skip


def surprises(predictions: pd.DataFrame) -> None:
    """Income against income-blind probability: the off-diagonal is the interesting part."""
    fig, ax = plt.subplots(figsize=(12, 7.4))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.82, bottom=0.1)
    colors = np.where(predictions["high_income"] == 1, HIGH, OTHER)
    income = predictions[cfg.INCOME_COLUMN]
    _dots(ax, income, predictions["probability"], colors, 75)
    line = cfg.HIGH_INCOME_THRESHOLD[cfg.REFERENCE_YEAR]
    ax.axvline(line, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.axhline(0.5, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.text(line * 0.96, 1.05, f"High-income line, ${line:,}", ha="right", color=MUTED)
    ax.text(235, 0.515, "50%", color=MUTED)
    ax.text(260, 0.9, "Looks rich, isn't (yet)", fontsize=15, family="Young Serif")
    ax.text(
        135_000, 0.32, "Rich, but doesn't look it", fontsize=15, family="Young Serif", ha="right"
    )
    for iso3, offset in LABELLED.items():
        if iso3 in predictions.index:
            row = predictions.loc[iso3]
            align = "center" if abs(offset[0]) < 3 else ("left" if offset[0] > 0 else "right")
            ax.annotate(
                row["name"], (row[cfg.INCOME_COLUMN], row["probability"]), offset,
                textcoords="offset points", fontsize=11, ha=align,
            )  # fmt: skip
    ax.set(xscale="log", xlim=(200, 150_000), ylim=(-0.04, 1.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("GNI per capita, 2024 (log scale). The model never sees this")
    ax.grid(True)
    _legend(ax, "High income", "Not high income", loc="lower right", bbox_to_anchor=(1, 0.05))
    titled(
        fig,
        "Where a country's life and its income disagree",
        "Predicted probability of being high income, from models that never saw that country.",
    )
    save(fig, "surprises")


def drivers(coefs: pd.DataFrame) -> None:
    """Standardised coefficients with bootstrap intervals."""
    data = coefs.sort_values("coef")
    names = [cfg.LABELS[c] for c in data.index]
    stable = (data["low"] > 0) | (data["high"] < 0)
    colors = np.where(data["coef"] > 0, HIGH, OTHER)
    fig, ax = plt.subplots(figsize=(11, 7.4))
    fig.subplots_adjust(left=0.24, right=0.95, top=0.83, bottom=0.1)
    ax.axvline(0, color=MUTED, lw=1)
    for name, row, color, ok in zip(names, data.itertuples(), colors, stable, strict=True):
        ax.hlines(name, row.low, row.high, color=color, lw=2, alpha=1 if ok else 0.55)
        ax.scatter(
            row.coef, name, s=100, zorder=3, lw=2,
            facecolors=color if ok else SURFACE, edgecolors=color,
        )  # fmt: skip
    ax.grid(axis="x")
    ax.set_xlabel(
        "Effect on log-odds of one standard deviation more. Hollow: interval crosses zero"
    )
    titled(
        fig,
        "Farm jobs and insecure work point away from wealth",
        "Logistic coefficients with 95% bootstrap intervals. Associations, not causes.",
    )
    save(fig, "drivers")


def country(contribution: pd.Series, values: pd.Series, name: str, probability: float) -> None:
    """Which indicators move one country away from the average."""
    data = contribution.sort_values()
    units = {i.column: i.unit for i in cfg.INDICATORS}

    def describe(column: str) -> str:
        unit = units[column]
        value = values[column]
        if pd.isna(value):
            return f"{cfg.LABELS[column]}  (no data)"
        text = f"{value:.1f}"
        return f"{cfg.LABELS[column]}  {text}{'%' if unit.startswith('%') else ' ' + unit}"

    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.83, bottom=0.1)
    ax.barh(
        [describe(c) for c in data.index],
        data,
        height=0.55,
        color=np.where(data > 0, HIGH, OTHER),
    )
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="x")
    ax.set_xlabel("Contribution to log-odds, compared with the average country")
    titled(
        fig,
        f"Why {name} does not look high income to the model",
        f"Probability of looking high income in {cfg.REFERENCE_YEAR}: {probability:.1%}. "
        "Blue pushes away from high income, gold towards it.",
    )
    save(fig, name.lower().replace(" ", "_"))


def audit() -> None:
    """One picture of why version 1 scored 98%."""
    df = load_legacy()
    column = "Institutional_Strength_Base"
    regions = df.groupby("Region")[column].first().sort_values().index
    rng = np.random.default_rng(cfg.SEED)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    fig.subplots_adjust(left=0.24, right=0.95, top=0.8, bottom=0.11)
    rows = df["Region"].map({r: i for i, r in enumerate(regions)})
    jitter = rng.uniform(-0.36, 0.36, len(df))
    order = (-df["Status"]).argsort()  # draw the rare exceptions on top
    ax.scatter(
        df[column].iloc[order], (rows + jitter).iloc[order], s=60, edgecolors=SURFACE, lw=1.2,
        c=np.where(df["Status"].iloc[order] == 1, HIGH, OTHER), zorder=3,
    )  # fmt: skip
    ax.axvline(0.675, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.text(0.665, 0.1, "This line alone: 98.7% accuracy", ha="right", color=MUTED)
    ax.set_yticks(range(len(regions)), regions)
    ax.set_xlabel("Institutional strength (every row in a region shares one value)")
    ax.grid(axis="y", color=GRID)
    _legend(
        ax, "Labelled developed", "Labelled developing", loc="upper left", bbox_to_anchor=(0, 0.98)
    )
    titled(
        fig,
        "Version 1 scored 98% because one column gave away the answer",
        "Each dot is one of the 150 original rows, spread vertically for legibility.",
    )
    save(fig, "audit")


def evaluation(y: pd.Series, probability: pd.Series, matrix: list[list[int]]) -> None:
    """Calibration and confusion matrix for the model card."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.74, bottom=0.13, wspace=0.35)
    observed, predicted = calibration_curve(y, probability, n_bins=6, strategy="quantile")
    left.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    left.plot(predicted, observed, color=HIGH, lw=2, marker="o", ms=9, mec=SURFACE)
    left.set(xlabel="Predicted probability", ylabel="Share actually high income")
    for axis in (left.xaxis, left.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.grid(True)
    left.set_title("Calibration (dashed line is perfect)", loc="left", fontsize=13, pad=10)

    cells = np.array(matrix)
    right.set(xlim=(-0.5, 1.5), ylim=(1.5, -0.5))
    for i in range(2):
        for j in range(2):
            fill = OTHER if i == j else GRID
            right.add_patch(plt.Rectangle((j - 0.485, i - 0.485), 0.97, 0.97, color=fill))
            right.text(j, i, cells[i, j], ha="center", va="center", fontsize=26, color="white")
    right.set_xticks([0, 1], ["Not high", "High"])
    right.set_yticks([0, 1], ["Not high", "High"])
    right.set(xlabel="Predicted income", ylabel="Actual income")
    right.set_title("Countries at the 50% cut-off", loc="left", fontsize=13, pad=10)
    right.spines["bottom"].set_visible(False)
    titled(
        fig,
        "Good probabilities, and mistakes on both sides",
        "Out-of-fold predictions: every country is scored by models that never saw it.",
    )
    save(fig, "evaluation")


def setup() -> None:
    """Prepare fonts and output folder."""
    cfg.ASSETS.mkdir(exist_ok=True)
    apply()
