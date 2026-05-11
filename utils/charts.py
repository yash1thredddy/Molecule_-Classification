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
    dense hierarchies (§17.11)."""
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
    common = dict(
        ids=hierarchy_df["id"],
        parents=hierarchy_df["parent"],
        names=hierarchy_df["label"],
        values=hierarchy_df["value"],
    )
    if viz == "Treemap":
        fig = px.treemap(
            **common, color="value", color_continuous_scale="Blues", template=template
        )
    else:
        fig = px.sunburst(
            **common, color="value", color_continuous_scale="Blues", template=template
        )
        fig.update_traces(
            insidetextorientation="radial",
            hovertemplate="<b>%{label}</b><br>Count: %{value}<extra></extra>",
        )
    fig.update_layout(margin=dict(t=20, l=0, r=0, b=0))
    st.plotly_chart(fig, use_container_width=True)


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
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Task 5.9 — render_top_pathways + render_source_breakdown
# ---------------------------------------------------------------------------


def render_top_pathways(series: pd.Series) -> None:
    if series.empty:
        st.info("No NP pathway data to chart yet.")
        return
    df = series.rename_axis("pathway").reset_index(name="count")
    st.bar_chart(df, x="count", y="pathway", horizontal=True, height=300)


def render_source_breakdown(
    series: pd.Series, pubchem_stats: dict | None = None
) -> None:
    if series.empty:
        st.info("No source data yet.")
        return
    df = series.rename_axis("source").reset_index(name="count")
    st.bar_chart(df, x="count", y="source", horizontal=True, height=200)
    if pubchem_stats:
        attempted = pubchem_stats.get("attempted", 0)
        resolved = pubchem_stats.get("resolved", 0)
        if attempted:
            st.caption(
                f"PubChem: {resolved}/{attempted} InChIKeys resolved "
                f"({resolved / attempted * 100:.0f}%)"
            )


# ---------------------------------------------------------------------------
# Task 5.10 — render_failures
# ---------------------------------------------------------------------------


def render_failures(failures: list[dict]) -> None:
    if not failures:
        return
    with st.expander(
        f"⚠ {len(failures)} rows didn't classify — click to inspect", expanded=False
    ):
        st.dataframe(pd.DataFrame(failures), hide_index=True, use_container_width=True)
