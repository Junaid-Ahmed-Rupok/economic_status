"""Streamlit dashboard. Run with: streamlit run app/streamlit_app.py"""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from economic_status import config as cfg
from economic_status.data import Snapshot, load_panel, make_snapshot
from economic_status.modeling import candidates, contributions

HIGH, OTHER = "#C98A1B", "#3C8DD0"
STATUS_COLORS = {"High income": HIGH, "Not high income": OTHER}

st.set_page_config(page_title="Economic Status", layout="wide")


@st.cache_data
def load_reports() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    metrics = json.loads(cfg.METRICS_JSON.read_text(encoding="utf-8"))
    return metrics, pd.read_csv(cfg.PREDICTIONS_CSV), pd.read_csv(cfg.BACKTEST_CSV)


@st.cache_resource
def fitted() -> tuple[Snapshot, object]:
    snap = make_snapshot(load_panel(), cfg.REFERENCE_YEAR)
    return snap, candidates()["Logistic regression"].fit(snap.X, snap.y)


metrics, predictions, shortlist = load_reports()
snap, model = fitted()
headline = metrics["headline"]
predictions["status"] = predictions["high_income"].map({1: "High income", 0: "Not high income"})

st.title("Guess a country's wealth without looking at its money")
st.write(
    f"The model reads {len(cfg.FEATURES)} non-monetary World Bank indicators. "
    "It never sees income, output or prices."
)
columns = st.columns(4)
columns[0].metric("Countries", headline["n"])
columns[1].metric("ROC AUC, held out", f"{headline['roc_auc']:.3f}")
columns[2].metric("Balanced accuracy", f"{headline['balanced_accuracy']:.1%}")
columns[3].metric("Always guessing 'not high'", f"{1 - headline['positives'] / headline['n']:.1%}")

world, explore, history, benchmark = st.tabs(["World", "Try a country", "2010 backtest", "Models"])

with world:
    figure = px.choropleth(
        predictions.assign(code=predictions["iso3"].str.upper()),
        locations="code",
        color="probability",
        hover_name="name",
        hover_data={"code": False, "status": True, "probability": ":.0%"},
        color_continuous_scale=[OTHER, "#7E8C93", HIGH],
        range_color=(0, 1),
    )
    figure.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=520)
    figure.update_geos(showframe=False, projection_type="natural earth", bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figure)
    st.caption("Held-out probability of being high income: no country is scored by its own data.")

with explore:
    names = snap.meta["name"].sort_values()
    iso3 = st.selectbox(
        "Country", names.index, index=names.index.get_loc("bgd"), format_func=names.get
    )
    values = snap.X.loc[iso3].copy()
    controls, result = st.columns(2, gap="large")
    with controls:
        for ind in cfg.INDICATORS:
            series = snap.X[ind.column]
            start = values[ind.column] if pd.notna(values[ind.column]) else series.median()
            low, high = float(series.min()), float(series.max())
            chosen = st.slider(
                f"{ind.label} ({ind.unit})", low, high, float(start), key=f"{iso3}-{ind.column}"
            )
            if pd.notna(values[ind.column]) or chosen != float(start):
                values[ind.column] = chosen
    with result:
        row = values.to_frame().T.astype(float)
        now = model.predict_proba(row)[0, 1]
        before = model.predict_proba(snap.X.loc[[iso3]])[0, 1]
        moved = f"{(now - before) * 100:+.1f} points" if abs(now - before) > 1e-6 else None
        st.metric("Probability of high income", f"{now:.1%}", moved)
        effects = contributions(model, row).iloc[0].rename(cfg.LABELS).sort_values()
        bars = px.bar(
            x=effects,
            y=effects.index,
            orientation="h",
            labels={"x": "Contribution to log-odds", "y": ""},
        )
        bars.update_traces(marker_color=[HIGH if v > 0 else OTHER for v in effects])
        bars.update_layout(height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0})
        st.plotly_chart(bars)
        st.caption("Sliders show what the model responds to, not the effect of a policy.")

with history:
    scores = metrics["backtest"]
    st.write(
        f"Of {scores['n']} countries that were not high income in 2010, {scores['reached']} are "
        f"now. The model's top 10 contains {scores['hits_top_10']} of them; ranking by 2010 "
        f"income finds {scores['hits_top_10_income']}."
    )
    table = shortlist.rename(
        columns={
            "name": "Country",
            "probability": "Probability in 2010",
            "gni_per_capita": "Income in 2010 (US$)",
            "reached": "High income by 2025",
        }
    ).drop(columns=["iso3", "region"])
    st.dataframe(table, hide_index=True)

with benchmark:
    table = pd.DataFrame(metrics["benchmark"]).T
    st.dataframe(table[["roc_auc", "average_precision", "balanced_accuracy", "log_loss"]].round(3))
    st.write(f"Selected with the one-standard-error rule: **{metrics['selected_model']}**.")
