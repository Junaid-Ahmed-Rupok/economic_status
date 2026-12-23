"""Command line interface."""

from __future__ import annotations

import argparse
import logging

from . import __version__, data, modeling
from . import config as cfg


def explain(query: str) -> None:
    """Print one country's probability and its strongest drivers."""
    snap = data.make_snapshot(data.load_panel(), cfg.REFERENCE_YEAR)
    names = snap.meta["name"].str.lower()
    match = names[(names == query.lower()) | (names.index == query.lower())]
    if match.empty:
        similar = snap.meta["name"][names.str.contains(query.lower(), regex=False)].tolist()
        hint = f" Did you mean: {', '.join(similar[:5])}?" if similar else ""
        raise SystemExit(f"No data for '{query}'.{hint}")
    iso3 = match.index[0]
    # Leave the country out so the model cannot have memorised it.
    train = snap.X.index != iso3
    model = modeling.candidates()["Logistic regression"].fit(snap.X[train], snap.y[train])
    row = snap.X.loc[[iso3]]
    effects = modeling.contributions(model, row).iloc[0]
    status = "high income" if snap.y[iso3] else "not high income"
    print(f"\n{snap.meta.loc[iso3, 'name']} ({snap.year})")
    print(f"  Model probability of high income: {model.predict_proba(row)[0, 1]:.1%}")
    print(f"  Actual: {status}, GNI per capita ${snap.meta.loc[iso3, cfg.INCOME_COLUMN]:,.0f}\n")
    for column in effects.abs().sort_values(ascending=False).index[:6]:
        print(f"  {effects[column]:+.2f}  {cfg.LABELS[column]} ({row.iloc[0][column]:.1f})")


def main(argv: list[str] | None = None) -> None:
    """Entry point for the ``economic-status`` command."""
    parser = argparse.ArgumentParser(prog="economic-status", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="rebuild all metrics, figures and the explorer data")
    commands.add_parser("refresh", help="download the latest World Bank indicators")
    commands.add_parser("explain", help="explain one country").add_argument("country")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    if args.command == "explain":
        explain(args.country)
    elif args.command == "refresh":
        data.refresh()
    else:
        from .pipeline import run

        headline = run()["headline"]
        logging.info("Done. ROC AUC %.3f on %d countries", headline["roc_auc"], headline["n"])


if __name__ == "__main__":
    main()
