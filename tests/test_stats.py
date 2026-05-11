"""Tests for utils/stats.py — pure data-shaping, no Streamlit/Plotly."""

import pandas as pd
import pytest

from utils.stats import (
    compute_summary,
    classyfire_hierarchy,
    np_pathway_top_n,
    source_breakdown,
    compound_type_breakdown,
    failure_rows,
)


def _df(rows):
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task 5.1 — compute_summary
# ---------------------------------------------------------------------------


def test_summary_counts_and_ratios():
    df = _df([
        {"Status": "✓ ok", "CF: Kingdom": "Organic", "NP: Pathway": "Polyketides", "Source": "smiles"},
        {"Status": "✓ ok", "CF: Kingdom": "Organic", "NP: Pathway": "",            "Source": "inchi"},
        {"Status": "⚠ partial", "CF: Kingdom": "",      "NP: Pathway": "Alkaloids",   "Source": "inchikey"},
        {"Status": "✗ failed", "CF: Kingdom": "",       "NP: Pathway": "",            "Source": "none"},
    ])
    s = compute_summary(df)
    assert s["total"] == 4
    assert s["classified"] == 3   # not "failed"
    assert s["failed"] == 1
    assert s["cf_coverage"] == 0.5
    assert s["np_coverage"] == 0.5
    assert s["np_ratio"] == 2 / 3


# ---------------------------------------------------------------------------
# Task 5.2 — classyfire_hierarchy
# ---------------------------------------------------------------------------


def test_hierarchy_long_form_for_sunburst():
    df = pd.DataFrame([
        {"CF: Kingdom": "Organic", "CF: Superclass": "Lipids", "CF: Class": "Steroids", "CF: Subclass": "Cholestanes"},
        {"CF: Kingdom": "Organic", "CF: Superclass": "Lipids", "CF: Class": "Steroids", "CF: Subclass": "Cholestanes"},
        {"CF: Kingdom": "Organic", "CF: Superclass": "Alkaloids", "CF: Class": "", "CF: Subclass": ""},
    ])
    h = classyfire_hierarchy(df)
    assert {"id", "parent", "label", "value"} <= set(h.columns)
    organic = h[h["label"] == "Organic"]
    assert int(organic["value"].iloc[0]) == 3
    chol = h[h["label"] == "Cholestanes"]
    assert int(chol["value"].iloc[0]) == 2


# ---------------------------------------------------------------------------
# Task 5.3 — np_pathway_top_n
# ---------------------------------------------------------------------------


def test_top_n_sorts_and_folds_other():
    df = pd.DataFrame({"NP: Pathway": ["A","A","A","B","B","C","D","E","F","G","H","I"]})
    top = np_pathway_top_n(df, n=3)
    assert list(top.index)[:3] == ["A", "B", "C"]
    assert "Other" in top.index
    assert top["Other"] == 6


# ---------------------------------------------------------------------------
# Task 5.4 — source_breakdown + compound_type_breakdown
# ---------------------------------------------------------------------------


def test_source_breakdown_counts():
    df = pd.DataFrame({"Source": ["smiles","smiles","inchi","inchikey","none"]})
    b = source_breakdown(df)
    assert b["smiles"] == 2
    assert b["inchi"] == 1
    assert b["inchikey"] == 1
    assert b["none"] == 1


def test_compound_type_breakdown_three_buckets_with_unknown_subcounts():
    df = pd.DataFrame({"Compound Type": [
        "Natural Product",
        "Natural Product",
        "Synthetic",
        "Synthetic (CF inferred)",
        "Unknown (NP unavailable)",
        "Unknown (NP skipped)",
        "Unknown (NP not selected)",
    ]})
    b = compound_type_breakdown(df)
    assert b["Natural Product"] == 2
    assert b["Synthetic"] == 2
    assert b["Unknown"] == 3
    assert b["unknown_breakdown"]["NP unavailable"] == 1
    assert b["unknown_breakdown"]["NP skipped"] == 1
    assert b["unknown_breakdown"]["NP not selected"] == 1


# ---------------------------------------------------------------------------
# Task 5.5 — failure_rows
# ---------------------------------------------------------------------------


def test_failure_rows_extracts_failed_only():
    df = pd.DataFrame({
        "#": [0, 1, 2, 3],
        "Name": ["a", "b", "c", "d"],
        "Status": ["✓ ok", "⚠ partial", "✗ failed", "✗ batch_timeout"],
        "Notes": ["", "np_unavailable", "no usable structure", "pending when batch exceeded budget"],
    })
    rows = failure_rows(df)
    assert len(rows) == 2
    assert rows[0]["#"] == 2
    assert rows[1]["Status"] == "✗ batch_timeout"
