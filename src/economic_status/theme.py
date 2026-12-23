"""Shared visual identity for every static figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from . import config as cfg  # noqa: E402

SURFACE = "#0C2130"
GRID = "#1E3A4B"
INK = "#EAF1EC"
MUTED = "#9DB4B8"
HIGH = "#C98A1B"  # high income, or pushes towards it
OTHER = "#3C8DD0"  # not high income, or pushes away from it


def apply() -> None:
    """Register the bundled fonts and set matplotlib defaults."""
    for font in (cfg.ROOT / "docs" / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": ["Instrument Sans", "DejaVu Sans"],
            "font.size": 12,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 1,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )


def titled(fig, title: str, subtitle: str, left: float = 0.04) -> None:
    """Left-aligned headline that states the finding, plus a line on how to read it."""
    height = fig.get_figheight()
    fig.text(left, 1 - 0.30 / height, title, va="top", fontsize=20, family="Young Serif")
    fig.text(left, 1 - 0.80 / height, subtitle, va="top", fontsize=12, color=MUTED)


def save(fig, name: str) -> None:
    """Write a figure to assets/ at README resolution."""
    fig.savefig(cfg.ASSETS / f"{name}.png", dpi=150)
    plt.close(fig)
