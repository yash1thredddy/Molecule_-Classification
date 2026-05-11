"""Plotly + Streamlit render wrappers consuming pre-computed data from `utils.stats`.

Pure render — every function calls a Streamlit primitive and returns None.
Keeps `app.py` thin per CLAUDE.md."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def _plotly_template() -> str:
    """Locked light theme (spec §17.6 revised 2026-05-10) — see .streamlit/config.toml."""
    return "plotly_white"


# ---------------------------------------------------------------------------
# Task 5.6 — render_metric_tiles
# ---------------------------------------------------------------------------


def render_metric_tiles(summary: dict, prior: dict | None = None) -> None:
    cols = st.columns(5)
    cols[0].metric("Total", f"{summary['total']}", border=True)
    cols[1].metric(
        "Classified",
        f"{summary['classified']}",
        delta=(summary["classified"] - prior["classified"]) if prior else None,
        border=True,
    )
    cols[2].metric("NP ratio", f"{summary['np_ratio'] * 100:.0f}%", border=True)
    cols[3].metric("CF coverage", f"{summary['cf_coverage'] * 100:.0f}%", border=True)
    cols[4].metric("NP coverage", f"{summary['np_coverage'] * 100:.0f}%", border=True)


# ---------------------------------------------------------------------------
# Task 5.7 — render_sunburst (with treemap toggle)
# ---------------------------------------------------------------------------


def render_sunburst(hierarchy_df: pd.DataFrame, *, key: str = "cf_viz") -> None:
    """Plotly sunburst over the ClassyFire taxonomy. Offers a treemap toggle for
    dense hierarchies (§17.11).

    Plotly Express 6.x requires `data_frame=` when any arg is a string column
    reference (we used to mix Series + string `color="value"`, which silently
    worked on older plotly and now raises). Pass the frame explicitly and use
    column-name strings throughout.
    """
    if hierarchy_df.empty:
        st.info("No ClassyFire data to chart yet.")
        return
    viz = st.segmented_control(
        "Hierarchy view",
        options=["Sunburst", "Treemap"],
        default="Sunburst",
        key=f"{key}_mode",
        label_visibility="collapsed",
    )
    template = _plotly_template()
    common_kwargs = dict(
        ids="id",
        parents="parent",
        names="label",
        values="value",
        color="value",
        color_continuous_scale="Blues",
        template=template,
    )
    if viz == "Treemap":
        fig = px.treemap(hierarchy_df, **common_kwargs)
    else:
        fig = px.sunburst(hierarchy_df, **common_kwargs)
        fig.update_traces(
            insidetextorientation="radial",
            hovertemplate="<b>%{label}</b><br>Count: %{value}<extra></extra>",
        )
    fig.update_layout(margin=dict(t=20, l=0, r=0, b=0))
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Task 5.8 — render_donut
# ---------------------------------------------------------------------------


def render_donut(breakdown: dict) -> None:
    """3-state donut. Hover on Unknown shows the sub-breakdown by reason."""
    states = ["Natural Product", "Synthetic", "Unknown"]
    counts = [breakdown.get(s, 0) for s in states]
    if sum(counts) == 0:
        st.info("No compound-type data to chart yet.")
        return
    sub = breakdown.get("unknown_breakdown", {})
    unk_detail = ", ".join(f"{k}: {v}" for k, v in sub.items() if v) or "—"
    custom = ["", "", unk_detail]
    fig = px.pie(
        pd.DataFrame({"state": states, "count": counts}),
        names="state",
        values="count",
        hole=0.55,
        color="state",
        color_discrete_map={
            "Natural Product": "#2E8B57",
            "Synthetic": "#5B9BD5",
            "Unknown": "#999999",
        },
        template=_plotly_template(),
    )
    fig.update_traces(
        customdata=[[c] for c in custom],
        hovertemplate="<b>%{label}</b><br>%{value} rows (%{percent})<br>%{customdata[0]}<extra></extra>",
    )
    fig.update_layout(margin=dict(t=20, l=0, r=0, b=0))
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# render_top_pathways
# ---------------------------------------------------------------------------


def render_top_pathways(series: pd.Series) -> None:
    """Horizontal bar chart of NP pathway counts.

    Plotly Express with `orientation="h"` keeps the pathway labels readable on
    the left (no 90° rotation) and renders one bar per pathway with the count
    annotated outside. `category_orders` forces the natural sort by count so
    the largest pathway sits at the top.
    """
    if series.empty:
        st.info("No NP pathway data to chart yet.")
        return
    df = series.rename_axis("pathway").reset_index(name="count")
    df = df.sort_values("count", ascending=True)  # ascending → largest on top
    fig = px.bar(
        df,
        x="count",
        y="pathway",
        orientation="h",
        color="count",
        color_continuous_scale="Tealgrn",
        text="count",
        template=_plotly_template(),
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x} compounds<extra></extra>",
    )
    fig.update_layout(
        margin=dict(t=10, l=0, r=20, b=0),
        height=min(60 + 32 * len(df), 380),
        coloraxis_showscale=False,
        xaxis_title=None,
        yaxis_title=None,
        showlegend=False,
        bargap=0.25,
    )
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Task 5.10 — render_failures
# ---------------------------------------------------------------------------


def render_failures(failures: list[dict]) -> None:
    if not failures:
        return
    with st.expander(
        f"⚠ {len(failures)} rows didn't classify — click to inspect", expanded=False
    ):
        st.dataframe(pd.DataFrame(failures), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Property distribution histograms (batch stats panel — Tier-1 polish)
# ---------------------------------------------------------------------------


def render_property_distributions(result_df: pd.DataFrame) -> None:
    """Three small histograms (MW, LogP, TPSA) for batch dataset exploration.

    Properties live as display-formatted strings in the result frame
    (e.g. "180.16"); we coerce to numeric with `errors='coerce'` so failed
    parses become NaN and drop out cleanly.
    """
    specs = [
        ("MW", "Mol. weight (g/mol)", "#3B82F6"),
        ("LogP", "LogP", "#10B981"),
        ("TPSA", "TPSA (Å²)", "#F59E0B"),
    ]
    cols = st.columns(len(specs))
    template = _plotly_template()
    for col, (key, label, color) in zip(cols, specs):
        with col:
            if key not in result_df.columns:
                continue
            # pd.to_numeric on a Series always returns a Series; the union in
            # basedpyright's stubs covers scalar inputs too.
            series_any = pd.to_numeric(result_df[key], errors="coerce")
            series = pd.Series(series_any).dropna()
            if len(series) == 0:
                st.caption(f"No {label} data")
                continue
            fig = px.histogram(
                series,
                nbins=20,
                template=template,
                color_discrete_sequence=[color],
            )
            fig.update_layout(
                margin=dict(t=8, l=0, r=0, b=0),
                showlegend=False,
                xaxis_title=label,
                yaxis_title=None,
                height=180,
            )
            fig.update_traces(
                marker_line_width=0,
                hovertemplate=f"{label}: %{{x}}<br>Count: %{{y}}<extra></extra>",
            )
            st.plotly_chart(fig, width="stretch")
