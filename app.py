"""
Nobs Classification — Streamlit app.

Sync UI layer. Parses inputs, calls modules in `classifier/` and `utils/`,
renders results. No classification logic, no I/O wrappers — those live in their
respective modules per CLAUDE.md.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from io import BytesIO

import pandas as pd
import streamlit as st

from classifier import (
    ServiceSel,
    classify_many,
    create_classifier_client,
    get_circuit_snapshot,
    get_complete_classification,
    reset_all_circuits,
)
from components.ocl_editor import st_ocl_editor
from utils.charts import (
    render_donut,
    render_failures,
    render_metric_tiles,
    render_property_distributions,
    render_sunburst,
    render_top_pathways,
)
from utils.image import smiles_to_data_uri_factory, smiles_to_indexed_svg
from utils.molecule_io import (
    INCHIKEY_RE,
    ColumnMapping,
    detect_column_mappings,
    file_signature,
    load_table,
    parse_molecule,
    parse_row_with_mapping,
    parse_table_with_mapping,
)
from utils.properties import (
    PROPERTY_LABELS,
    PROPERTY_UNITS,
    compute_properties,
    compute_structure_stats,
)
from utils.pubchem import (
    cached_resolve_one_factory,
    resolve_batch,
    verify_batch_endpoint,
)
from utils.stats import (
    classyfire_hierarchy,
    compound_type_breakdown,
    compute_summary,
    failure_rows,
    np_pathway_top_n,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Nobs Classification",
    layout="wide",
    page_icon="🧪",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Module-level factory calls (LOAD-BEARING — must be module-level, not per-rerun)
# --------------------------------------------------------------------------- #

_smiles_to_data_uri = smiles_to_data_uri_factory()
_cached_resolve_one = cached_resolve_one_factory()

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MAX_BATCH_ROWS = 2000
DEFAULT_IMAGE_ON_THRESHOLD = 100
HARD_IMAGE_CAP = 500
BATCH_WALLCLOCK_BUDGET_SEC = 600

# --------------------------------------------------------------------------- #
# Session-state initialisation
# --------------------------------------------------------------------------- #

_DEFAULTS = {
    "services": "both",
    "use_pubchem": True,
    "is_classifying": False,
    "ocl_unavailable": False,
    "batch_file_sig": None,
    "batch_result": None,
    "batch_mapping": None,
    "batch_pubchem_stats": None,
    "prior_summary": None,
    "editor_last_commit": 0,
    "editor_open": True,
}
for k, v in _DEFAULTS.items():
    st.session_state.setdefault(k, v)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #


def _render_sidebar() -> None:
    """Service health + upstream-availability warnings only.

    The services selector (Both / NPClassifier / ClassyFire) used to live here
    but moved into each tab next to the input — burying a primary action in
    the sidebar made it easy to miss. The sidebar is reserved for status now.
    """
    with st.sidebar:
        st.header("Service health")
        snap = get_circuit_snapshot()
        any_open = False
        chips = []
        for label, prefix in [
            ("classyfire_gnps", "CF·GNPS"),
            ("classyfire_wishart", "CF·Wishart"),
            ("npclassifier", "NP"),
        ]:
            c = snap.get(label, {})
            failures = c.get("failures", 0)
            threshold = c.get("threshold", 3)
            ok = failures < threshold
            chips.append(f"{prefix} {'✓' if ok else '⚠'}")
            any_open = any_open or (not ok)
        st.caption("  ·  ".join(chips))
        if any_open:
            if st.button("↻ Reset service health", key="reset_breakers"):
                n = reset_all_circuits()
                st.toast(f"Reset {n} circuit(s).", icon="↻")
                st.rerun()

        cf_open = snap.get("classyfire_gnps", {}).get("failures", 0) >= snap.get(
            "classyfire_gnps", {}
        ).get("threshold", 3) and snap.get("classyfire_wishart", {}).get(
            "failures", 0
        ) >= snap.get("classyfire_wishart", {}).get("threshold", 3)
        np_open = snap.get("npclassifier", {}).get("failures", 0) >= snap.get(
            "npclassifier", {}
        ).get("threshold", 3)
        if cf_open:
            st.warning(
                "ClassyFire is currently unavailable (both endpoints in cooldown)."
            )
        if np_open:
            st.warning("NPClassifier is currently unavailable.")


_SERVICES_FORMAT = {
    "both": "Both",
    "npclassifier": "NPClassifier",
    "classyfire": "ClassyFire",
}


def _services_picker(*, key_suffix: str) -> ServiceSel:
    """Compact services selector + explainer popover, lives next to the input
    in each tab so the user sees their choice while they're working.

    Per-tab keys (`services_<suffix>`) keep the two tabs independent — single
    runs and batch runs commonly have different intents. A "What's the
    difference?" popover sits to the right of the selector.
    """
    pick_key = f"services_{key_suffix}"
    # Seed each tab's key from the global default once, so first render shows "Both".
    st.session_state.setdefault(pick_key, st.session_state.get("services", "both"))
    col_pick, col_info = st.columns([4, 1], vertical_alignment="center")
    with col_pick:
        choice = st.segmented_control(
            "Classification services",
            options=["both", "npclassifier", "classyfire"],
            format_func=lambda x: _SERVICES_FORMAT[x],
            disabled=st.session_state["is_classifying"],
            key=pick_key,
            label_visibility="collapsed",
        )
    with col_info:
        with st.popover("ℹ Which?"):
            st.markdown(
                "- **NPClassifier** — natural-product pathway/superclass/class, keyed by SMILES.\n"
                "- **ClassyFire** — chemical taxonomy (Kingdom → Subclass), keyed by InChIKey.\n\n"
                "InChIKey → SMILES resolution via PubChem is always on so NPClassifier can run "
                "on InChIKey-only rows."
            )
    if choice not in ("both", "classyfire", "npclassifier"):
        return "both"
    return choice


# --------------------------------------------------------------------------- #
# Single-molecule tab helpers
# --------------------------------------------------------------------------- #


def _inline_ocl_html(smiles: str) -> str:
    """OCL render for the inline (in-card) 2D structure on the result card.

    Loads OCL into the parent (Streamlit) window so re-renders across reruns
    reuse the same script — pinned to v8.18.0 (unversioned redirects through
    unpkg are slower).
    """
    safe = smiles.replace("`", "\\`")
    return f"""
<div id="ocl-inline" style="width:100%;height:320px;display:flex;align-items:center;justify-content:center;font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:12px;color:#9CA3AF;background:#FFFFFF;">
  …
</div>
<script>
(function() {{
  'use strict';
  const parentWin = window.parent;
  const parentDoc = parentWin.document;
  const value = `{safe}`;
  const target = document.getElementById('ocl-inline');
  const parser = new DOMParser();

  function setSvg(svgString) {{
    while (target.firstChild) target.removeChild(target.firstChild);
    const doc = parser.parseFromString(svgString, 'image/svg+xml');
    const svgNode = doc.documentElement;
    if (svgNode && svgNode.nodeName.toLowerCase() === 'svg') {{
      svgNode.setAttribute('width', '100%');
      svgNode.setAttribute('height', '100%');
      svgNode.style.display = 'block';
      target.appendChild(svgNode);
      // Crop viewBox to the molecule's actual bounding box so
      // preserveAspectRatio "meet" scales content (not canvas padding) to
      // fill the iframe. getBBox needs the node in the DOM to measure.
      try {{
        const bbox = svgNode.getBBox();
        const pad = 6;
        svgNode.setAttribute(
          'viewBox',
          (bbox.x - pad) + ' ' + (bbox.y - pad) + ' ' +
          (bbox.width + 2*pad) + ' ' + (bbox.height + 2*pad)
        );
        svgNode.setAttribute('preserveAspectRatio', 'xMidYMid meet');
      }} catch (e) {{ /* getBBox can throw on detached nodes; OK to skip */ }}
    }} else {{
      target.textContent = 'Render error';
    }}
  }}

  function render() {{
    const OCL = parentWin.OCL;
    if (!OCL) return;
    try {{
      const mol = OCL.Molecule.fromSmiles(value);
      setSvg(mol.toSVG(560, 360));
    }} catch (e) {{
      target.textContent = 'Invalid structure';
    }}
  }}

  if (typeof parentWin.OCL === 'undefined') {{
    const script = parentDoc.createElement('script');
    script.src = 'https://unpkg.com/openchemlib@8.18.0/dist/openchemlib-full.js';
    script.onload = render;
    script.onerror = function() {{ target.textContent = 'OCL unavailable'; }};
    parentDoc.head.appendChild(script);
  }} else {{
    render();
  }}
}})();
</script>
"""


@st.dialog("Molecule Structure", width="large")
def _show_structure_dialog(smiles: str | None, inchikey: str | None) -> None:  # noqa: ARG001
    """Expanded molecule view with atom numbers and molecular properties.

    Pattern mirrors Impulator's compound-detail dialog: RDKit MolDraw2DSVG
    with `addAtomIndices=True`, embedded via st.markdown inside a centered
    flex div (this path avoids the st.html sanitiser stripping xmlns from
    the SVG declaration). Then Formula/MW/Atoms/Bonds metric tiles, then
    a single isomeric-SMILES code block. InChIKey is intentionally omitted —
    it already lives in the main card; the dialog is for structural detail.
    """
    if not smiles:
        return
    svg = smiles_to_indexed_svg(smiles, 700, 450)
    if svg:
        st.markdown(
            '<div style="display:flex;justify-content:center;background:#fff;'
            f'border-radius:8px;padding:12px;">{svg}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.error("Could not render structure")
    stats = compute_structure_stats(smiles)
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Formula", stats.get("Formula", "—"))
        c2.metric("Mol. Weight", stats.get("MW", "—"))
        c3.metric("Atoms", stats.get("Atoms", "—"))
        c4.metric("Bonds", stats.get("Bonds", "—"))
    isomeric = stats.get("Isomeric_SMILES") if stats else None
    if isomeric:
        st.markdown("**Isomeric SMILES**")
        st.code(isomeric, language=None)


_COMPOUND_TYPE_THEME = {
    "Natural Product": ("#065F46", "#D1FAE5", "#10B981"),
    "Synthetic": ("#1E40AF", "#DBEAFE", "#3B82F6"),
    "Synthetic (CF inferred)": ("#1E40AF", "#DBEAFE", "#3B82F6"),
}


def _esc(value: str | None) -> str:
    """HTML-escape a value for safe embedding in st.html. None / empty → ''."""
    import html

    return html.escape(str(value)) if value else ""


def _chip(label: str, value: str, *, kind: str, href: str | None = None) -> str:
    """One classification chip. kind is 'cf' or 'np' for color theming."""
    inner = (
        f'<a class="nobs-chip nobs-chip-{kind} nobs-chip-link" href="{_esc(href)}" '
        f'target="_blank" rel="noopener">'
        if href
        else f'<div class="nobs-chip nobs-chip-{kind}">'
    )
    closer = "</a>" if href else "</div>"
    return (
        f'{inner}<div class="nobs-chip-label">{_esc(label)}</div>'
        f'<div class="nobs-chip-value">{_esc(value)}</div>{closer}'
    )


def _render_classification_cards(
    result: dict, smiles: str | None, inchikey: str | None
) -> None:
    """Polished single-compound result: structure + identity + properties + classification."""
    compound_type = result.get("Compound_Type") or "Unknown"
    text_color, bg_color, accent = _COMPOUND_TYPE_THEME.get(
        compound_type, ("#374151", "#F3F4F6", "#9CA3AF")
    )

    inline_ocl_html = _inline_ocl_html(smiles) if smiles else None

    # NPClassifier first per UX request, ClassyFire second.
    np_chips: list[str] = []
    for label, key in [
        ("Pathway", "NP_Pathway"),
        ("Superclass", "NP_Superclass"),
        ("Class", "NP_Class"),
    ]:
        val = result.get(key)
        if val:
            np_chips.append(_chip(label, str(val), kind="np"))
    cf_chips: list[str] = []
    for label, key in [
        ("Kingdom", "Kingdom"),
        ("Superclass", "Superclass"),
        ("Class", "Class"),
        ("Subclass", "Subclass"),
    ]:
        val = result.get(key)
        if val:
            cf_chips.append(_chip(label, str(val), kind="cf"))

    arrow = '<span class="nobs-arrow" aria-hidden="true">→</span>'
    np_flow_html = arrow.join(np_chips) if np_chips else ""
    cf_flow_html = arrow.join(cf_chips) if cf_chips else ""

    flows: list[str] = []
    if np_flow_html:
        flows.append(
            '<div class="nobs-flow">'
            '<div class="nobs-flow-header"><span class="nobs-flow-dot nobs-flow-dot-np"></span>'
            "<span>NPClassifier</span></div>"
            f'<div class="nobs-chips">{np_flow_html}</div>'
            "</div>"
        )
    if cf_flow_html:
        flows.append(
            '<div class="nobs-flow">'
            '<div class="nobs-flow-header"><span class="nobs-flow-dot nobs-flow-dot-cf"></span>'
            "<span>ClassyFire</span></div>"
            f'<div class="nobs-chips">{cf_flow_html}</div>'
            "</div>"
        )
    if not flows:
        flows.append(
            '<div class="nobs-empty">No classification returned — try a different input or check service health.</div>'
        )
    flows_html = "".join(flows)

    # RDKit-derived molecular properties — side panel (definition-list style)
    # next to the structure; classification owns the prominent space below.
    props = compute_properties(smiles)
    prop_rows: list[str] = []
    for key, val in props.items():
        unit = PROPERTY_UNITS.get(key, "")
        display = f"{val} {unit}".strip() if unit else val
        prop_rows.append(
            f'<div class="nobs-prop-label">{_esc(PROPERTY_LABELS.get(key, key))}</div>'
            f'<div class="nobs-prop-value">{_esc(display)}</div>'
        )
    props_html = (
        '<div class="nobs-props-title">Molecular properties</div>'
        f'<div class="nobs-props">{"".join(prop_rows)}</div>'
        if prop_rows
        else ""
    )

    details: list[str] = []
    if result.get("Direct_Parent"):
        details.append(
            f'<div class="nobs-detail"><span class="nobs-detail-label">Direct parent</span>'
            f'<span class="nobs-detail-value">{_esc(result["Direct_Parent"])}</span></div>'
        )
    if result.get("Molecular_Framework"):
        details.append(
            f'<div class="nobs-detail"><span class="nobs-detail-label">Molecular framework</span>'
            f'<span class="nobs-detail-value">{_esc(result["Molecular_Framework"])}</span></div>'
        )
    if result.get("NP_isglycoside"):
        details.append(
            '<div class="nobs-detail nobs-detail-flag">'
            '<span class="nobs-detail-label">Glycoside</span>'
            '<span class="nobs-detail-value">Yes</span></div>'
        )
    details_html = (
        f'<div class="nobs-details">{"".join(details)}</div>' if details else ""
    )

    ids_rows: list[str] = []
    if smiles:
        ids_rows.append(
            '<div class="nobs-id-row">'
            '<span class="nobs-id-label">SMILES</span>'
            f'<code class="nobs-id-value">{_esc(smiles)}</code>'
            "</div>"
        )
    if inchikey:
        ids_rows.append(
            '<div class="nobs-id-row">'
            '<span class="nobs-id-label">InChIKey</span>'
            f'<code class="nobs-id-value">{_esc(inchikey)}</code>'
            "</div>"
        )
    ids_html = f'<div class="nobs-ids">{"".join(ids_rows)}</div>' if ids_rows else ""

    type_badge_html = (
        f'<div class="nobs-type-badge" style="color:{text_color};background:{bg_color};'
        f'border-color:{accent};">'
        f'<span class="nobs-type-dot" style="background:{accent};"></span>'
        f"<span>{_esc(compound_type)}</span></div>"
    )

    # Typography scale (revised for legibility — bigger fonts, more spacing):
    #   section title 13px, chip label 11px, chip value 16px, id value 14px.
    html_block = """
<style>
.nobs-right-stack {
  display: flex; flex-direction: column; gap: 20px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", sans-serif;
  color: #111827;
}
.nobs-ids-stack {
  margin-top: 18px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", sans-serif;
}
.nobs-type-badge {
  display: inline-flex; align-items: center; gap: 10px;
  padding: 8px 16px;
  border-radius: 999px;
  font-size: 15px; font-weight: 600;
  border: 1px solid;
  align-self: flex-start;
  letter-spacing: 0.01em;
}
.nobs-type-dot { width: 9px; height: 9px; border-radius: 50%; }
.nobs-ids { display: flex; flex-direction: column; gap: 10px; }
.nobs-id-row {
  display: flex; align-items: center; gap: 14px;
  font-size: 14px;
}
.nobs-id-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #6B7280;
  min-width: 80px;
}
.nobs-id-value {
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 14px;
  background: #F3F4F6;
  padding: 6px 12px;
  border-radius: 6px;
  color: #111827;
  word-break: break-all;
  line-height: 1.4;
}
.nobs-section-title {
  margin: 32px 0 16px 0;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #6B7280;
}
.nobs-props-title {
  margin: 0 0 -4px 0;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #6B7280;
}
.nobs-props {
  display: grid;
  grid-template-columns: max-content 1fr;
  column-gap: 24px;
  row-gap: 12px;
  padding: 18px 20px;
  background: #F9FAFB;
  border: 1px solid #E5E7EB;
  border-radius: 12px;
}
.nobs-prop-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #6B7280;
  align-self: baseline;
}
.nobs-prop-value {
  font-size: 14px;
  font-weight: 600;
  color: #111827;
  font-variant-numeric: tabular-nums;
  font-family: ui-monospace, "SF Mono", Menlo, sans-serif;
  letter-spacing: -0.01em;
  text-align: right;
}
.nobs-flows { display: flex; flex-direction: column; gap: 24px; }
.nobs-flow { display: flex; flex-direction: column; gap: 12px; }
.nobs-flow-header {
  display: flex; align-items: center; gap: 10px;
  font-size: 16px; font-weight: 600; color: #111827;
}
.nobs-flow-dot { width: 11px; height: 11px; border-radius: 50%; }
.nobs-flow-dot-cf { background: #3B82F6; }
.nobs-flow-dot-np { background: #10B981; }
.nobs-chips {
  display: flex; align-items: center; flex-wrap: wrap; gap: 10px;
}
.nobs-chip {
  display: flex; flex-direction: column; gap: 6px;
  padding: 14px 18px;
  border-radius: 12px;
  border: 1px solid;
  min-width: 150px;
  transition: transform .12s ease, box-shadow .12s ease;
  text-decoration: none;
}
.nobs-chip:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(0,0,0,0.06);
}
.nobs-chip-cf { background: #EFF6FF; border-color: #BFDBFE; color: #1E3A8A; }
.nobs-chip-cf .nobs-chip-label { color: #2563EB; }
.nobs-chip-np { background: #ECFDF5; border-color: #A7F3D0; color: #064E3B; }
.nobs-chip-np .nobs-chip-label { color: #059669; }
.nobs-chip-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.nobs-chip-value {
  font-size: 16px;
  font-weight: 600;
  line-height: 1.35;
}
.nobs-chip-link { cursor: pointer; }
.nobs-arrow {
  color: #D1D5DB;
  font-size: 22px;
  font-weight: 400;
  user-select: none;
}
.nobs-empty {
  font-size: 14px; color: #9CA3AF; padding: 16px 0;
}
.nobs-details {
  display: flex; flex-wrap: wrap; gap: 10px;
  margin-top: 28px;
  padding-top: 24px;
  border-top: 1px solid #F3F4F6;
}
.nobs-detail {
  display: inline-flex; gap: 12px; align-items: baseline;
  padding: 10px 14px;
  background: #F9FAFB;
  border: 1px solid #E5E7EB;
  border-radius: 8px;
  text-decoration: none;
  color: inherit;
  font-size: 14px;
}
.nobs-detail-label {
  font-size: 11px; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; color: #6B7280;
}
.nobs-detail-value { color: #111827; font-weight: 500; }
.nobs-detail-flag {
  background: #FEF3C7; border-color: #FDE68A; color: #92400E;
}
.nobs-detail-flag .nobs-detail-label { color: #D97706; }
.nobs-body-section { margin-top: 8px; }
.nobs-body-section .nobs-section-title:first-child { margin-top: 8px; }
</style>
"""

    # Hero row layout:
    #   Left col  → OCL 2D structure + Expand button below.
    #   Right col → compound-type badge + molecular properties panel.
    # Full-width below the row: SMILES + InChIKey rows, then chemical classification.
    right_html = (
        html_block
        + f'<div class="nobs-right-stack">{type_badge_html}{props_html}</div>'
    )
    ids_full_html = f'<div class="nobs-ids-stack">{ids_html}</div>' if ids_html else ""
    body_html = (
        '<div class="nobs-body-section">'
        '<div class="nobs-section-title">Chemical classification</div>'
        f'<div class="nobs-flows">{flows_html}</div>'
        f"{details_html}"
        "</div>"
    )

    with st.container(border=True):
        col_struct, col_body = st.columns([1, 1], gap="medium")
        with col_struct:
            if inline_ocl_html:
                st.iframe(src=inline_ocl_html, height=324)
            else:
                st.caption("No structure available")
            if smiles or inchikey:
                if st.button(
                    "🔍 Expand structure",
                    key="single_expand_btn",
                    width="stretch",
                ):
                    _show_structure_dialog(smiles, inchikey)
        with col_body:
            st.html(right_html)
        if ids_full_html:
            st.html(ids_full_html)
        st.html(body_html)


def _render_single_tab() -> None:
    bundle = st.session_state.get("single_result")
    has_result = bundle is not None
    # editor_open is the source of truth for which mode is visible.
    # Initialised True by _DEFAULTS; written False when a classify completes,
    # and True when the user clicks "Edit and reclassify".
    editor_open = st.session_state["editor_open"]

    # The single tab has two mutually-exclusive modes:
    #   - result view: header row holds the title + an "Edit and reclassify"
    #     button. Clicking the button swaps to editor mode (erases the result
    #     from the viewport — the underlying bundle survives in case the user
    #     re-classifies the same molecule).
    #   - editor mode: title only, editor component below. The component owns
    #     the canvas, the text input and the Classify button; all editor↔text
    #     sync runs in JS inside the iframe so Streamlit only reruns when the
    #     user actually clicks Classify.
    if has_result and not editor_open:
        # Indigo→purple gradient so the secondary "Edit" action reads as a
        # deliberate affordance against the neutral page surface. Targeted via
        # Streamlit's per-widget `.st-key-<key>` wrapper class so this CSS
        # cannot leak to other buttons on the page.
        st.markdown(
            """
<style>
.st-key-edit_reclassify_btn button {
  background: linear-gradient(135deg, #6366F1 0%, #A855F7 100%) !important;
  color: #FFFFFF !important;
  border: 1px solid transparent !important;
  font-weight: 600 !important;
  box-shadow: 0 2px 6px rgba(99, 102, 241, 0.25) !important;
  transition: transform 120ms ease, box-shadow 120ms ease, filter 120ms ease !important;
}
.st-key-edit_reclassify_btn button:hover {
  filter: brightness(1.06);
  box-shadow: 0 4px 14px rgba(99, 102, 241, 0.38) !important;
  transform: translateY(-1px);
}
.st-key-edit_reclassify_btn button:active { transform: translateY(0); }
.st-key-edit_reclassify_btn button p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}
</style>
            """,
            unsafe_allow_html=True,
        )
        col_title, col_action = st.columns([3, 1], vertical_alignment="bottom")
        with col_title:
            st.subheader("Classify a single molecule")
        with col_action:
            if st.button(
                "✏️ Edit and reclassify",
                key="edit_reclassify_btn",
                width="stretch",
            ):
                st.session_state["editor_open"] = True
                st.rerun()
        _render_classification_cards(
            bundle["result"], bundle["smiles"], bundle["inchikey"]
        )
        return

    st.subheader("Classify a single molecule")
    services = _services_picker(key_suffix="single")
    initial_smiles = (bundle.get("smiles") or "") if has_result else ""
    editor_value = st_ocl_editor(
        initial_smiles=initial_smiles,
        is_classifying=st.session_state["is_classifying"],
        key="single_editor",
    )

    if not editor_value:
        return

    commit_id = editor_value.get("commit_id") or 0
    last_commit = st.session_state.get("editor_last_commit", 0)
    if not commit_id or commit_id == last_commit:
        return

    raw = (editor_value.get("raw") or "").strip()
    parsed = parse_molecule(raw)
    if not parsed.ok:
        st.error(f"Couldn't parse input: {parsed.error}")
        # Mark this commit as seen so we don't loop on the error.
        st.session_state["editor_last_commit"] = commit_id
        return

    smiles = parsed.smiles
    inchikey = parsed.inchikey
    use_pubchem = st.session_state.get("use_pubchem", True)

    if services in ("both", "npclassifier") and inchikey and not smiles and use_pubchem:
        with st.spinner("Resolving InChIKey via PubChem…", show_time=True):
            smiles = _cached_resolve_one(inchikey)
        if not smiles:
            st.warning(
                "PubChem could not resolve this InChIKey to SMILES; running ClassyFire only."
            )

    async def _run():
        async with create_classifier_client() as client:
            return await get_complete_classification(
                client,
                smiles=smiles or "",
                inchikey=inchikey or "",
                services=services,
            )

    st.session_state["is_classifying"] = True
    try:
        with st.spinner("Classifying…", show_time=True):
            result = asyncio.run(_run())
    finally:
        st.session_state["is_classifying"] = False

    st.session_state["single_result"] = {
        "result": result,
        "smiles": smiles,
        "inchikey": inchikey,
    }
    st.session_state["editor_last_commit"] = commit_id
    st.session_state["editor_open"] = False
    st.rerun()


# --------------------------------------------------------------------------- #
# Batch tab helpers
# --------------------------------------------------------------------------- #


def _coverage_panel(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    services: ServiceSel,
    use_pubchem: bool,
) -> None:
    n = len(df)
    smi_n = (
        int(df[mapping.smiles_col].astype(str).str.strip().ne("").sum())
        if mapping.smiles_col
        else 0
    )
    inchi_n = (
        int(df[mapping.inchi_col].astype(str).str.strip().ne("").sum())
        if mapping.inchi_col
        else 0
    )
    ik_n = (
        int(df[mapping.inchikey_col].astype(str).str.strip().ne("").sum())
        if mapping.inchikey_col
        else 0
    )
    ready_local = smi_n + inchi_n
    if mapping.inchikey_col:
        smi_blank = (
            (df[mapping.smiles_col].astype(str).str.strip() == "")
            if mapping.smiles_col
            else pd.Series(True, index=df.index)
        )
        ic_blank = (
            (df[mapping.inchi_col].astype(str).str.strip() == "")
            if mapping.inchi_col
            else pd.Series(True, index=df.index)
        )
        ik_present = df[mapping.inchikey_col].astype(str).str.strip() != ""
        needs_pubchem = int((smi_blank & ic_blank & ik_present).sum())
    else:
        needs_pubchem = 0

    st.caption(f"{n} rows · {smi_n} SMILES · {inchi_n} InChI · {ik_n} InChIKey")
    if services == "both":
        suffix = (
            f"{ready_local} ready locally · {needs_pubchem} need PubChem (will attempt) · CF runs on all {n}"
            if use_pubchem
            else f"{ready_local} ready locally · {needs_pubchem} will run ClassyFire only (PubChem off)"
        )
    elif services == "classyfire":
        suffix = f"{n} ready locally — no PubChem needed"
    else:
        suffix = (
            f"{ready_local} ready locally · {needs_pubchem} need PubChem (will attempt)"
            if use_pubchem
            else f"{ready_local} will run · {needs_pubchem} skipped (PubChem off) — toggle PubChem or add ClassyFire"
        )
    st.caption(suffix)


def _run_batch(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    services: ServiceSel,
    *,
    retry_indices: list[int] | None = None,
) -> None:
    """Classify a batch end-to-end and write `batch_result` to session state.

    When `retry_indices` is provided, only those original row indices are
    reclassified; results are merged back into the existing `batch_result`
    so successful rows from the prior run are preserved.
    """
    st.session_state["is_classifying"] = True
    use_pubchem = st.session_state.get("use_pubchem", True)
    pubchem_attempted = 0
    pubchem_resolved = 0
    is_retry = retry_indices is not None
    target_df = df.iloc[retry_indices] if is_retry else df  # pyright: ignore[reportArgumentType]
    target_label = "Retrying" if is_retry else "Classifying"

    status = st.status(
        f"{target_label} {len(target_df)} rows…", expanded=True, state="running"
    )
    progress = st.empty()

    async def _pipeline():
        nonlocal pubchem_attempted, pubchem_resolved
        status.update(label="Parsing rows…")
        parsed_rows = await parse_table_with_mapping(target_df, mapping)

        if services in ("both", "npclassifier") and use_pubchem:
            ik_needed = [
                p.inchikey
                for p in parsed_rows
                if p.inchikey and not p.smiles and INCHIKEY_RE.match(p.inchikey)
            ]
            if ik_needed:
                pubchem_attempted = len(ik_needed)
                status.update(
                    label=f"Resolving {pubchem_attempted} InChIKeys via PubChem…"
                )
                async with create_classifier_client() as client:
                    await verify_batch_endpoint(client)
                    resolved_map = await resolve_batch(client, ik_needed)
                for i, p in enumerate(parsed_rows):
                    if p.inchikey in resolved_map and resolved_map[p.inchikey]:
                        p.smiles = resolved_map[p.inchikey]
                        pubchem_resolved += 1

        status.update(
            label=f"Calling classifiers ({len(parsed_rows)} rows, concurrency 4)…"
        )
        rows_for_call = [(p.smiles or "", p.inchikey or "") for p in parsed_rows]

        # Progress reporter with ETA. Wall-clock rate is approximate but useful —
        # the running average smooths over per-row spikes from PubChem or retries.
        progress_start = time.perf_counter()

        def _on_progress(done: int, total: int) -> None:
            elapsed = time.perf_counter() - progress_start
            if done > 1 and elapsed > 1.0:
                rate = done / elapsed
                remaining = max(total - done, 0) / max(rate, 1e-6)
                if remaining < 5:
                    eta = "almost done"
                elif remaining < 90:
                    eta = f"~{remaining:.0f}s remaining"
                else:
                    eta = f"~{remaining / 60:.1f} min remaining"
                progress.markdown(f"Classified **{done}/{total}** rows · {eta}")
            else:
                progress.markdown(f"Classified **{done}/{total}** rows…")

        async with create_classifier_client() as client:
            try:
                cls_results = await asyncio.wait_for(
                    classify_many(
                        client,
                        rows_for_call,
                        services=services,
                        on_progress=_on_progress,
                    ),
                    timeout=BATCH_WALLCLOCK_BUDGET_SEC,
                )
            except asyncio.TimeoutError:
                cls_results = [None] * len(parsed_rows)
                st.warning(
                    f"Batch exceeded the {BATCH_WALLCLOCK_BUDGET_SEC // 60}-minute wall-clock budget. "
                    "Pending rows marked '✗ batch_timeout' so you can re-run just those rows."
                )
        return parsed_rows, cls_results

    t0 = time.perf_counter()
    parsed_rows, cls_results = asyncio.run(_pipeline())
    # Clear the inline progress line — the st.status block above already
    # carries the final "Classified N rows in T s" summary.
    progress.empty()

    rows_out = []
    for i, (p, c) in enumerate(zip(parsed_rows, cls_results)):
        if p.parse_error == "rdkit_timeout":
            status_str, notes = (
                "✗ rdkit_timeout",
                "RDKit conversion timed out — likely a pathological structure",
            )
        elif p.parse_error:
            status_str, notes = "✗ failed", p.parse_error
        elif c is None:
            status_str, notes = (
                "✗ batch_timeout",
                "pending when batch exceeded 10-min budget",
            )
        else:
            cf_ok = bool(c.get("Kingdom"))
            np_ok = bool(c.get("NP_Pathway"))
            if services == "both":
                if cf_ok and np_ok:
                    status_str, notes = "✓ ok", ""
                elif cf_ok or np_ok:
                    status_str, notes = "⚠ partial", ""
                else:
                    status_str, notes = "✗ failed", "no classification returned"
            elif services == "classyfire":
                status_str, notes = (
                    ("✓ ok", "") if cf_ok else ("✗ failed", "cf_unavailable")
                )
            else:
                if not p.smiles:
                    status_str, notes = "⚠ partial", "np_skipped_no_smiles"
                else:
                    status_str, notes = (
                        ("✓ ok", "") if np_ok else ("✗ failed", "np_unavailable")
                    )

        # RDKit-derived properties — empty dict for failed parses, which yields
        # empty strings in the columns below.
        props = compute_properties(p.smiles) if p.smiles else {}

        rows_out.append(
            {
                "#": retry_indices[i] if is_retry else i,
                "Name": p.name or "",
                "SMILES": p.smiles or "",
                "InChIKey": p.inchikey or "",
                "Status": status_str,
                # NPClassifier first (matches single-card order) — present even
                # for classyfire-only runs as empty strings.
                "NP: Pathway": (c or {}).get("NP_Pathway", ""),
                "NP: Superclass": (c or {}).get("NP_Superclass", ""),
                "NP: Class": (c or {}).get("NP_Class", ""),
                # ClassyFire columns — present even for npclassifier-only runs
                # as empty strings. ChEMONT (Class) deliberately omitted —
                # redundant with `CF: Class` and adds noise to the table.
                "CF: Kingdom": (c or {}).get("Kingdom", ""),
                "CF: Superclass": (c or {}).get("Superclass", ""),
                "CF: Class": (c or {}).get("Class", ""),
                "CF: Subclass": (c or {}).get("Subclass", ""),
                "CF: Direct Parent": (c or {}).get("Direct_Parent", ""),
                "CF: Molecular Framework": (c or {}).get("Molecular_Framework", ""),
                "Compound Type": (c or {}).get(
                    "Compound_Type", "Unknown (NP unavailable)"
                ),
                "Notes": notes,
                # RDKit properties — `Formula` is qualitative, the rest are
                # display-formatted strings (PROPERTY_VISIBLE_DEFAULT picks the
                # subset shown by default; the toggle reveals the rest).
                "Formula": props.get("Formula", ""),
                "MW": props.get("MW", ""),
                "LogP": props.get("LogP", ""),
                "TPSA": props.get("TPSA", ""),
                "HBD": props.get("HBD", ""),
                "HBA": props.get("HBA", ""),
                "RotBonds": props.get("RotBonds", ""),
            }
        )

    new_df = pd.DataFrame(rows_out)
    if is_retry and isinstance(st.session_state.get("batch_result"), pd.DataFrame):
        # Merge retry rows back into the existing result. Drop existing rows
        # whose `#` matches a retried index, then append the fresh rows and
        # restore the original order.
        prior = st.session_state["batch_result"]
        keep_mask = ~prior["#"].isin(set(retry_indices or []))
        result_df = (
            pd.concat([prior.loc[keep_mask], new_df], ignore_index=True)
            .sort_values("#", kind="stable")
            .reset_index(drop=True)
        )
    else:
        result_df = new_df

    st.session_state["batch_result"] = result_df
    st.session_state["batch_pubchem_stats"] = {
        "attempted": pubchem_attempted,
        "resolved": pubchem_resolved,
    }
    st.session_state["is_classifying"] = False
    wall = time.perf_counter() - t0
    n_failed = int(result_df["Status"].astype(str).str.startswith("✗").sum())
    label_verb = "Retried" if is_retry else "Classified"
    status.update(
        label=f"{label_verb} {len(new_df)} rows in {wall:.1f}s.", state="complete"
    )
    st.toast(f"{label_verb} {len(new_df)} rows in {wall:.1f}s", icon="✅")
    if n_failed:
        st.toast(f"⚠ {n_failed} rows still failed", icon="⚠️")


_QUICK_FILTER_CHIPS = (
    # (key, label_template, predicate_col, predicate_match, accent, bg, fg)
    (
        "natural",
        "🌿 {n} Natural Products",
        "Compound Type",
        "Natural Product",
        "#10B981",
        "#D1FAE5",
        "#065F46",
    ),
    (
        "synthetic",
        "🧪 {n} Synthetic",
        "Compound Type",
        "Synthetic",
        "#3B82F6",
        "#DBEAFE",
        "#1E40AF",
    ),
    (
        "partial",
        "⚠ {n} Partial",
        "Status",
        "⚠",
        "#F59E0B",
        "#FEF3C7",
        "#92400E",
    ),
    (
        "failed",
        "✗ {n} Failed",
        "Status",
        "✗",
        "#EF4444",
        "#FEE2E2",
        "#991B1B",
    ),
)


def _quick_filter_counts(df: pd.DataFrame) -> dict[str, int]:
    return {
        "natural": int(df["Compound Type"].astype(str).str.startswith("Natural").sum()),
        "synthetic": int(
            df["Compound Type"].astype(str).str.startswith("Synthetic").sum()
        ),
        "partial": int(df["Status"].astype(str).str.startswith("⚠").sum()),
        "failed": int(df["Status"].astype(str).str.startswith("✗").sum()),
    }


def _apply_quick_filter(df: pd.DataFrame, qf: str | None) -> pd.DataFrame:
    if not qf:
        return df
    for key, _label, col, match, *_ in _QUICK_FILTER_CHIPS:
        if key == qf:
            return df.loc[df[col].astype(str).str.startswith(match)]  # pyright: ignore[reportReturnType]
    return df


def _render_filter_chips(result_df: pd.DataFrame) -> None:
    counts = _quick_filter_counts(result_df)
    current = st.session_state.get("result_quick_filter")

    # Per-chip styling via Streamlit's `.st-key-<key>` wrapper class. Each chip
    # gets its own gradient so the strip reads as a category palette, not a
    # toolbar. Active chip carries a thicker shadow + brighter accent.
    style_rules = []
    for key, _label, _col, _match, accent, bg, fg in _QUICK_FILTER_CHIPS:
        active = current == key
        style_rules.append(f"""
.st-key-chip_{key} button {{
  background: {bg} !important;
  color: {fg} !important;
  border: 1px solid {"transparent" if not active else accent} !important;
  font-weight: 600 !important;
  box-shadow: {f"0 0 0 2px {accent}55, 0 4px 12px {accent}40" if active else f"0 1px 3px {accent}20"} !important;
  transition: transform 120ms ease, box-shadow 120ms ease, filter 120ms ease !important;
}}
.st-key-chip_{key} button:hover {{
  filter: brightness(0.97);
  transform: translateY(-1px);
}}
.st-key-chip_{key} button p {{
  color: {fg} !important;
  font-weight: 600 !important;
}}
""")
    st.markdown(f"<style>{''.join(style_rules)}</style>", unsafe_allow_html=True)

    cols = st.columns(len(_QUICK_FILTER_CHIPS) + 1)
    for col, (key, label, _c, _m, *_) in zip(cols[:-1], _QUICK_FILTER_CHIPS):
        with col:
            if st.button(
                label.format(n=counts[key]),
                key=f"chip_{key}",
                width="stretch",
                help="Click to filter — click again to clear.",
            ):
                st.session_state["result_quick_filter"] = (
                    None if current == key else key
                )
                st.rerun(scope="fragment")
    with cols[-1]:
        if current:
            if st.button("× Clear", key="chip_clear", width="stretch"):
                st.session_state["result_quick_filter"] = None
                st.rerun(scope="fragment")


# Status / Compound Type chip prefixes for the table — emoji + colored unicode
# carry just enough visual weight to scan without breaking dataframe sort.
_STATUS_DISPLAY = {
    "✓ ok": "🟢 ok",
    "⚠ partial": "🟡 partial",
    "✗ failed": "🔴 failed",
    "✗ batch_timeout": "🔴 timeout",
    "✗ rdkit_timeout": "🔴 rdkit-timeout",
}
_COMPOUND_TYPE_DISPLAY = {
    "Natural Product": "🌿 Natural Product",
    "Synthetic": "🧪 Synthetic",
    "Synthetic (CF inferred)": "🧪 Synthetic (CF inferred)",
}


@st.fragment
def _render_result_table(result_df: pd.DataFrame) -> None:
    n = len(result_df)
    if n <= DEFAULT_IMAGE_ON_THRESHOLD:
        default_on, disabled = True, False
    elif n <= HARD_IMAGE_CAP:
        default_on, disabled = False, False
    else:
        default_on, disabled = False, True

    # Make Structure-column images transparent to clicks so a click on the
    # thumbnail bubbles up to the row-select handler (which opens the molecule
    # dialog). Without this, Streamlit's ImageColumn captures the click and
    # shows its own bare-image lightbox instead of our dialog with metadata.
    st.markdown(
        """
<style>
[data-testid="stDataFrame"] img {
  pointer-events: none;
  cursor: pointer;
}
[data-testid="stDataFrame"] [role="gridcell"]:has(img) {
  cursor: pointer;
}
</style>
        """,
        unsafe_allow_html=True,
    )

    # Top: aggregate chip strip (Tier-1 visual — single-card aesthetic carried
    # into batch, click-to-filter so the strip is also the primary filter UI).
    _render_filter_chips(result_df)

    st.session_state.setdefault("image_toggle", default_on)
    c_img, c_props = st.columns(2)
    with c_img:
        image_on = st.checkbox(
            f"Show molecule images ({'auto-on ≤' + str(DEFAULT_IMAGE_ON_THRESHOLD) if n <= DEFAULT_IMAGE_ON_THRESHOLD else 'manual; >' + str(HARD_IMAGE_CAP) + ' blocked'})",
            disabled=disabled,
            key="image_toggle",
        )
    with c_props:
        show_all_props = st.checkbox(
            "Show all properties (Formula, HBD, HBA, RotBonds)",
            key="show_all_properties",
        )
    if disabled:
        st.caption(
            f"Image rendering disabled for batches >{HARD_IMAGE_CAP} rows. Filter first, then enable."
        )

    # Substring search keeps the multiselect for granular control; quick chips
    # above cover the common cases.
    c1, c2 = st.columns([2, 1])
    with c1:
        search = st.text_input(
            "Search by Name / SMILES / InChIKey",
            placeholder="aspirin or BSYNRYM…",
            key="result_search",
            label_visibility="collapsed",
        )
    with c2:
        all_statuses = [
            "✓ ok",
            "⚠ partial",
            "✗ failed",
            "✗ batch_timeout",
            "✗ rdkit_timeout",
        ]
        status_filter = st.multiselect(
            "Status",
            options=all_statuses,
            default=all_statuses,
            key="result_status_filter",
            label_visibility="collapsed",
        )

    filtered = _apply_quick_filter(
        result_df, st.session_state.get("result_quick_filter")
    )
    if search:
        needle = search.lower()
        cols_to_search = [
            c for c in ("Name", "SMILES", "InChIKey") if c in filtered.columns
        ]
        if cols_to_search:
            mask = pd.concat(
                [
                    filtered[c]
                    .astype(str)
                    .str.lower()
                    .str.contains(needle, na=False, regex=False)
                    for c in cols_to_search
                ],
                axis=1,
            ).any(axis=1)
            filtered = filtered.loc[mask]  # pyright: ignore[reportAttributeAccessIssue]
    if status_filter and "Status" in filtered.columns:  # pyright: ignore[reportAttributeAccessIssue]
        filtered = filtered.loc[filtered["Status"].isin(status_filter)]  # pyright: ignore[reportAttributeAccessIssue]
    st.caption(f"Showing {len(filtered)} of {len(result_df)} rows.")

    display_df = filtered.copy()  # pyright: ignore[reportAttributeAccessIssue]
    # Replace Status / Compound Type strings with chip-prefixed variants for
    # the on-screen table only. Exports keep the canonical values.
    if "Status" in display_df.columns:
        display_df["Status"] = display_df["Status"].map(
            lambda s: _STATUS_DISPLAY.get(s, s)
        )
    if "Compound Type" in display_df.columns:
        display_df["Compound Type"] = display_df["Compound Type"].map(
            lambda c: _COMPOUND_TYPE_DISPLAY.get(c, c)
        )
    if image_on:
        # Insert Structure right after Name so the image sits next to identity,
        # not buried among classification columns.
        if "Name" in display_df.columns:
            name_loc = display_df.columns.get_loc("Name")
            insert_at = int(name_loc) + 1 if isinstance(name_loc, int) else 2
        else:
            insert_at = 2
        display_df.insert(
            insert_at, "Structure", display_df["SMILES"].map(_smiles_to_data_uri)
        )

    # Hide the hidden-by-default property columns unless the toggle is on.
    if not show_all_props:
        display_df = display_df.drop(
            columns=[
                c
                for c in ("Formula", "HBD", "HBA", "RotBonds")
                if c in display_df.columns
            ]
        )

    col_config: dict = {
        "#": None,  # hide — it's the original-row identifier, not user-facing
        "Structure": st.column_config.ImageColumn("Structure", width="small"),
        "SMILES": st.column_config.TextColumn("SMILES", width="medium"),
        "InChIKey": st.column_config.TextColumn("InChIKey", width="medium"),
        "MW": st.column_config.TextColumn("MW (g/mol)", width="small"),
        "TPSA": st.column_config.TextColumn("TPSA (Å²)", width="small"),
        "LogP": st.column_config.TextColumn("LogP", width="small"),
    }
    event = st.dataframe(
        display_df,
        column_config=col_config,
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        width="stretch",
    )
    if event.selection.rows:  # pyright: ignore[reportAttributeAccessIssue]
        idx = event.selection.rows[0]  # pyright: ignore[reportAttributeAccessIssue]
        sel = display_df.iloc[idx]
        _show_structure_dialog(sel.get("SMILES") or None, sel.get("InChIKey") or None)


def _card(title: str):
    """Bordered card container with a title header — matches single-card style.

    `st.container(border=True)` gives the border + radius; the title sits inside
    the container so the chart aligns to a consistent baseline across the grid.
    """
    container = st.container(border=True)
    with container:
        st.markdown(
            f'<div style="font-size:13px;font-weight:600;color:#374151;'
            f'letter-spacing:0.02em;margin-bottom:6px;">{title}</div>',
            unsafe_allow_html=True,
        )
    return container


@st.fragment
def _render_stats_panel(result_df: pd.DataFrame) -> None:
    summary = compute_summary(result_df)
    prior = st.session_state.get("prior_summary")
    render_metric_tiles(summary, prior=prior)

    # PubChem resolution stats — useful provenance info kept as a small caption
    # under the metric tiles now that the Input Sources viz is gone.
    pc = st.session_state.get("batch_pubchem_stats") or {}
    pc_attempted = pc.get("attempted", 0)
    pc_resolved = pc.get("resolved", 0)
    if pc_attempted:
        st.caption(
            f"PubChem: {pc_resolved}/{pc_attempted} InChIKeys resolved "
            f"({pc_resolved / pc_attempted * 100:.0f}%)"
        )

    # Use data presence checks rather than column presence, so single-service
    # runs still work (all columns are always present, some just have empty strings).
    has_cf = result_df["CF: Kingdom"].astype(str).str.strip().ne("").any()
    has_np = result_df["NP: Pathway"].astype(str).str.strip().ne("").any()
    has_props = "MW" in result_df.columns and (
        result_df["MW"].astype(str).str.strip().ne("").any()
    )

    row1_left, row1_right = st.columns(2)
    if has_cf:
        with row1_left:
            with _card("CHEMICAL TAXONOMY (ClassyFire)"):
                render_sunburst(classyfire_hierarchy(result_df))
    if has_np or "Compound Type" in result_df.columns:
        with row1_right:
            with _card("COMPOUND ORIGIN"):
                render_donut(compound_type_breakdown(result_df))

    if has_np:
        with _card("NPCLASSIFIER — TOP 10 PATHWAYS"):
            render_top_pathways(np_pathway_top_n(result_df, n=10))

    if has_props:
        with _card("PROPERTY DISTRIBUTIONS"):
            render_property_distributions(result_df)

    failures = failure_rows(result_df)
    render_failures(failures)
    # Retry button shows only when there are recoverable failures (not
    # rdkit_timeout, which won't get better on retry).
    failed_indices = (
        result_df.loc[
            result_df["Status"].astype(str).isin(["✗ failed", "✗ batch_timeout"]),
            "#",
        ]
        .astype(int)
        .tolist()
        if "Status" in result_df.columns and "#" in result_df.columns
        else []
    )
    if failed_indices:
        st.session_state["batch_retry_indices"] = failed_indices

    st.session_state["prior_summary"] = summary


def _render_downloads(result_df: pd.DataFrame, source_filename: str) -> None:
    stem = (
        source_filename.rsplit(".", 1)[0] if "." in source_filename else source_filename
    )
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
    base = f"{stem}_classified_{ts}"

    export_df = result_df.copy()
    if "Structure" in export_df.columns:
        export_df = export_df.drop(columns=["Structure"])
    assert "Structure" not in export_df.columns, (
        "image column must be dropped before export"
    )

    csv_bytes = export_df.to_csv(index=False).encode()
    xlsx_buf = BytesIO()
    export_df.to_excel(xlsx_buf, engine="openpyxl", index=False)
    xlsx_bytes = xlsx_buf.getvalue()

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇ Download CSV",
            data=csv_bytes,
            file_name=f"{base}.csv",
            mime="text/csv",
        )
    with c2:
        st.download_button(
            "⬇ Download XLSX",
            data=xlsx_bytes,
            file_name=f"{base}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


_EXAMPLE_CSV = (
    "name,smiles,inchikey\n"
    "Aspirin,CC(=O)Oc1ccccc1C(=O)O,\n"
    "Caffeine,Cn1cnc2n(C)c(=O)n(C)c(=O)c12,\n"
    "Quercetin,Oc1cc(O)c2c(c1)OC(c1ccc(O)c(O)c1)=C(O)C2=O,\n"
    "Glucose,OCC1OC(O)C(O)C(O)C1O,\n"
    "Salicin,,LSXKDWGTSHCFOK-UHFFFAOYSA-N\n"
)


def _render_empty_state() -> None:
    """First-time / pre-upload hint: shape of the input + example download."""
    with st.container(border=True):
        st.markdown(
            '<div style="font-size:15px;font-weight:600;color:#111827;'
            'margin-bottom:8px;">Upload a CSV or XLSX to get started</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="color:#4B5563;font-size:13px;line-height:1.6;">'
            "We look for any of these columns (case-insensitive, common variants auto-detected):"
            '<ul style="margin:6px 0 8px 16px;padding:0;">'
            "<li><b>name</b> — compound name (optional)</li>"
            "<li><b>smiles</b> — canonical SMILES</li>"
            "<li><b>inchi</b> — IUPAC InChI string</li>"
            "<li><b>inchikey</b> — 27-char InChI key</li>"
            "</ul>"
            "At least one of SMILES / InChI / InChIKey is required per row."
            "</div>",
            unsafe_allow_html=True,
        )
        st.download_button(
            "⬇ Download example.csv",
            data=_EXAMPLE_CSV.encode(),
            file_name="nobs_example.csv",
            mime="text/csv",
            key="download_example_csv",
        )


def _render_mapping_chips(mapping: ColumnMapping) -> None:
    """Show auto-detected mapping as confirmed chips (read-only).

    Pairs with the "Edit mapping" button which falls back to the four
    selectboxes for manual override.
    """
    chips: list[tuple[str, str | None]] = [
        ("Name", mapping.name_col),
        ("SMILES", mapping.smiles_col),
        ("InChI", mapping.inchi_col),
        ("InChIKey", mapping.inchikey_col),
    ]
    pieces: list[str] = []
    for label, col in chips:
        if col:
            pieces.append(
                '<span style="display:inline-flex;align-items:center;gap:6px;'
                "padding:6px 12px;border-radius:999px;background:#ECFDF5;"
                "border:1px solid #A7F3D0;color:#065F46;font-size:12px;"
                'font-weight:500;margin:0 6px 6px 0;">'
                f'<span style="color:#10B981;font-weight:700;">✓</span>'
                f'<span style="color:#065F46;">{_esc(label)}</span>'
                f'<span style="color:#374151;">→</span>'
                f'<code style="color:#111827;font-size:11px;">{_esc(col)}</code>'
                "</span>"
            )
        else:
            pieces.append(
                '<span style="display:inline-flex;align-items:center;gap:6px;'
                "padding:6px 12px;border-radius:999px;background:#F9FAFB;"
                "border:1px dashed #D1D5DB;color:#6B7280;font-size:12px;"
                'font-weight:500;margin:0 6px 6px 0;">'
                f'<span style="color:#9CA3AF;">∅</span>'
                f"<span>{_esc(label)} — not mapped</span>"
                "</span>"
            )
    st.markdown(
        '<div style="margin-bottom:8px;">' + "".join(pieces) + "</div>",
        unsafe_allow_html=True,
    )


def _render_mapping_selectboxes(
    df: pd.DataFrame, detected: ColumnMapping
) -> ColumnMapping:
    cols = list(df.columns)
    none_label = "(none)"
    options = [none_label] + cols

    def _idx(val: str | None) -> int:
        return options.index(val) if val in options else 0

    c1, c2 = st.columns(2)
    with c1:
        name_col = st.selectbox(
            "Compound Name (optional)",
            options,
            index=_idx(detected.name_col),
            key="map_name",
        )
        smiles_col = st.selectbox(
            "SMILES column (optional)",
            options,
            index=_idx(detected.smiles_col),
            key="map_smi",
        )
    with c2:
        inchi_col = st.selectbox(
            "InChI column (optional)",
            options,
            index=_idx(detected.inchi_col),
            key="map_ic",
        )
        inchikey_col = st.selectbox(
            "InChIKey column (optional)",
            options,
            index=_idx(detected.inchikey_col),
            key="map_ik",
        )
    return ColumnMapping(
        name_col=None if name_col == none_label else name_col,
        smiles_col=None if smiles_col == none_label else smiles_col,
        inchi_col=None if inchi_col == none_label else inchi_col,
        inchikey_col=None if inchikey_col == none_label else inchikey_col,
    )


def _render_batch_tab() -> None:
    st.subheader("Classify a batch (CSV / XLSX)")
    with st.popover("ℹ How conversions work"):
        st.markdown(
            "| Row source | CF wants InChIKey | NP wants SMILES |\n"
            "|---|---|---|\n"
            "| SMILES   | RDKit local (fast) | direct (free) |\n"
            "| InChI    | RDKit local (fast) | RDKit local (fast) |\n"
            "| InChIKey | direct (free)      | **PubChem network call** |\n"
        )
    services = _services_picker(key_suffix="batch")

    uploaded = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx", "xls"])
    if uploaded is None:
        st.session_state["batch_result"] = None
        _render_empty_state()
        return

    file_bytes = uploaded.getvalue()
    sig = file_signature(file_bytes)
    if sig != st.session_state.get("batch_file_sig"):
        st.session_state["batch_file_sig"] = sig
        st.session_state["batch_result"] = None
        st.session_state["batch_mapping"] = None
        st.session_state.pop("mapping_edit_mode", None)

    df = load_table(file_bytes, uploaded.name)
    if len(df) > MAX_BATCH_ROWS:
        st.error(
            f"Maximum batch size is {MAX_BATCH_ROWS} rows. Split the file and run multiple batches."
        )
        return

    # Upload preview — small head sample so the user can verify the right
    # file was picked up before mapping columns and running classification.
    # Defaults to expanded the first time a file is uploaded; the user can
    # collapse for vertical space.
    with st.expander(
        f"📄 {uploaded.name} — {len(df)} rows · {len(df.columns)} columns  ·  preview first 5 rows",
        expanded=True,
    ):
        st.dataframe(df.head(5), hide_index=True, width="stretch")

    detected = st.session_state.get("batch_mapping") or detect_column_mappings(df)
    edit_mode = st.session_state.get("mapping_edit_mode", False)
    has_any_detected = any(
        [
            detected.name_col,
            detected.smiles_col,
            detected.inchi_col,
            detected.inchikey_col,
        ]
    )

    # When auto-detection found at least one column, show chips with an Edit
    # affordance. Otherwise fall straight through to selectboxes — the user
    # needs to map something.
    if has_any_detected and not edit_mode:
        head_l, head_r = st.columns([4, 1])
        with head_l:
            _render_mapping_chips(detected)
        with head_r:
            if st.button("✎ Edit mapping", key="edit_mapping_btn", width="stretch"):
                st.session_state["mapping_edit_mode"] = True
                st.rerun()
        mapping = detected
    else:
        mapping = _render_mapping_selectboxes(df, detected)
        if has_any_detected and st.button(
            "✓ Done editing", key="done_edit_mapping_btn"
        ):
            st.session_state["mapping_edit_mode"] = False
            st.rerun()
    st.session_state["batch_mapping"] = mapping

    if not (mapping.smiles_col or mapping.inchi_col or mapping.inchikey_col):
        st.info("Map at least one of SMILES / InChI / InChIKey to proceed.")
        return

    _coverage_panel(df, mapping, services, st.session_state["use_pubchem"])

    if st.button("Validate sample (first 5 rows)"):
        sample = df.head(5)
        oks = sum(
            1
            for _, r in sample.iterrows()
            if parse_row_with_mapping(r, mapping).source != "none"
        )
        st.info(f"{oks}/{len(sample)} sample rows parsed OK")

    if len(df) > 500:
        est = len(df) * 1.0
        st.warning(
            f"Classifying {len(df)} rows will take ~{est:.0f}s at current concurrency. "
            "Image rendering disabled by default above 100 rows."
        )

    if st.button(
        "Classify all", type="primary", disabled=st.session_state["is_classifying"]
    ):
        _run_batch(df, mapping, services)

    if st.session_state.get("batch_result") is not None:
        result_df = st.session_state["batch_result"]
        _render_stats_panel(result_df)
        # Retry surface — only shown when the stats pass identified recoverable
        # failures. Lives between stats and table so it sits next to the
        # failure expander.
        retry_indices = st.session_state.get("batch_retry_indices") or []
        if retry_indices and not st.session_state["is_classifying"]:
            if st.button(
                f"↻ Retry {len(retry_indices)} failed rows",
                key="retry_failed_btn",
                help="Re-classifies only the failed rows; successful rows are preserved.",
            ):
                st.session_state["batch_retry_indices"] = []
                _run_batch(df, mapping, services, retry_indices=retry_indices)
                st.rerun()
        _render_result_table(result_df)
        _render_downloads(result_df, source_filename=uploaded.name)


# --------------------------------------------------------------------------- #
# App entry point — wire tabs
# --------------------------------------------------------------------------- #

_render_sidebar()
st.title("Molecule Classification")
st.markdown(
    "**Author** Yashwanth Reddy Dasari &nbsp;·&nbsp; "
    "**Advisor** Dr. Guido Pauli, University of Illinois at Chicago"
)
st.markdown("Powered by **NPClassifier** and **ClassyFire**.")
with st.expander("ℹ About NPClassifier & ClassyFire", expanded=False):
    st.markdown(
        """
**NPClassifier** — a deep-learning classifier specialized for natural products,
developed by the Dorrestein and GNPS teams. Predicts the biosynthetic
**Pathway → Superclass → Class** a molecule belongs to. Input is **SMILES**.

[Open the NPClassifier service ↗](https://npclassifier.gnps2.org/) &nbsp;·&nbsp;
[Paper — *J. Nat. Prod.* 2021 ↗](https://pubs.acs.org/doi/10.1021/acs.jnatprod.1c00399) &nbsp;·&nbsp;
[Source on GitHub ↗](https://github.com/mwang87/NP-Classifier)

---

**ClassyFire** — a rule-based chemical taxonomy from the Wishart Lab.
Assigns a molecule a hierarchical chemotype: **Kingdom → Superclass →
Class → Subclass**, plus a Molecular Framework and a Direct Parent. Input
is **InChIKey** (the service returns cached results for known structures).

[Open the ClassyFire service ↗](http://classyfire.wishartlab.com/) &nbsp;·&nbsp;
[Paper — *J. Cheminform.* 2016 ↗](https://jcheminf.biomedcentral.com/articles/10.1186/s13321-016-0174-y)

---

*This app calls both services and reconciles their outputs into a single
classification card. InChIKey-only inputs are resolved to SMILES via
PubChem so NPClassifier can run.*
        """
    )
tab_single, tab_batch = st.tabs(["Single molecule", "Batch upload"])
with tab_single:
    _render_single_tab()
with tab_batch:
    _render_batch_tab()
