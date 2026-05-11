"""Pure data-shaping for the stats panel. No Streamlit/Plotly imports here —
these functions are testable in isolation and consumed by `utils/charts.py`."""

from __future__ import annotations

import pandas as pd


def compute_summary(result_df: pd.DataFrame) -> dict:
    """Headline metrics for the metric-tile row."""
    total = len(result_df)
    if total == 0:
        return {
            "total": 0,
            "classified": 0,
            "failed": 0,
            "cf_coverage": 0.0,
            "np_coverage": 0.0,
            "np_ratio": 0.0,
        }

    failed_mask = result_df["Status"].astype(str).str.startswith("✗")
    failed = int(failed_mask.sum())
    classified = total - failed

    cf_present = int(result_df["CF: Kingdom"].astype(str).str.strip().ne("").sum())
    np_present = int(result_df["NP: Pathway"].astype(str).str.strip().ne("").sum())

    return {
        "total": total,
        "classified": int(classified),
        "failed": failed,
        "cf_coverage": float(cf_present) / total,
        "np_coverage": float(np_present) / total,
        "np_ratio": (float(np_present) / classified) if classified else 0.0,
    }


def classyfire_hierarchy(result_df: pd.DataFrame) -> pd.DataFrame:
    """Long-form DataFrame suitable for `px.sunburst(ids=, parents=, values=, names=)`.

    Skips levels with empty labels — a row with no Subclass contributes only to
    its higher levels, not to a fake 'empty' leaf.
    """
    levels = ["CF: Kingdom", "CF: Superclass", "CF: Class", "CF: Subclass"]
    counts: dict[tuple[str, ...], int] = {}

    for _, row in result_df.iterrows():
        path: list[str] = []
        for lvl in levels:
            label = str(row.get(lvl, "")).strip()
            if not label:
                break
            path.append(label)
            counts[tuple(path)] = counts.get(tuple(path), 0) + 1

    nodes = []
    for node_path, value in counts.items():
        if not node_path:
            continue
        node_id = " / ".join(node_path)
        parent_id = " / ".join(node_path[:-1]) if len(node_path) > 1 else ""
        last_label = node_path[len(node_path) - 1]
        nodes.append(
            {"id": node_id, "parent": parent_id, "label": last_label, "value": value}
        )
    return pd.DataFrame(nodes)


def np_pathway_top_n(result_df: pd.DataFrame, n: int = 10) -> pd.Series:
    """Counts of the top N NP pathways. Rows with empty pathway are excluded.
    Pathways outside the top N are folded into a single 'Other' bucket."""
    s = result_df["NP: Pathway"].astype(str).str.strip()
    s = s[s.ne("")]
    counts = s.value_counts()
    if len(counts) <= n:
        return counts
    top = counts.head(n)
    other = int(counts.iloc[n:].sum())
    if other:
        top = pd.concat([top, pd.Series({"Other": other})])
    return top


def source_breakdown(result_df: pd.DataFrame) -> pd.Series:
    """Counts by parsed source: smiles | inchi | inchikey | none."""
    return result_df["Source"].astype(str).value_counts()


def compound_type_breakdown(result_df: pd.DataFrame) -> dict:
    """Donut-friendly 3-state collapse with hover-breakdown for Unknown."""
    s = result_df["Compound Type"].astype(str)
    np_count = int((s == "Natural Product").sum())
    syn_count = int(s.isin(["Synthetic", "Synthetic (CF inferred)"]).sum())  # pyright: ignore[reportArgumentType]
    unk_unavail = int((s == "Unknown (NP unavailable)").sum())
    unk_skip = int((s == "Unknown (NP skipped)").sum())
    unk_notsel = int((s == "Unknown (NP not selected)").sum())
    return {
        "Natural Product": np_count,
        "Synthetic": syn_count,
        "Unknown": unk_unavail + unk_skip + unk_notsel,
        "unknown_breakdown": {
            "NP unavailable": unk_unavail,
            "NP skipped": unk_skip,
            "NP not selected": unk_notsel,
        },
    }


def failure_rows(result_df: pd.DataFrame) -> list[dict]:
    """Rows whose Status starts with '✗'. Used by the conditional Failure section
    of the stats panel."""
    failed = result_df[result_df["Status"].astype(str).str.startswith("✗")]
    return failed[["#", "Name", "Status", "Notes"]].to_dict(orient="records")  # pyright: ignore[reportCallIssue, reportAttributeAccessIssue]
