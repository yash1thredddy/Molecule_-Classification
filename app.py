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
import streamlit.components.v1 as components

from classifier import (
    ServiceSel,
    classify_many,
    create_classifier_client,
    get_circuit_snapshot,
    get_complete_classification,
    reset_all_circuits,
)
from utils.charts import (
    render_donut,
    render_failures,
    render_metric_tiles,
    render_source_breakdown,
    render_sunburst,
    render_top_pathways,
)
from utils.image import smiles_to_data_uri_factory, smiles_to_svg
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
    source_breakdown,
)

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Nobs Classification", layout="wide", page_icon="🧪")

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
    "image_toggle": True,
}
for k, v in _DEFAULTS.items():
    st.session_state.setdefault(k, v)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #


def _render_sidebar() -> ServiceSel:
    with st.sidebar:
        st.header("Classification services")
        with st.popover("ℹ What is ClassyFire vs NPClassifier?"):
            st.markdown(
                "- **ClassyFire** — chemical taxonomy (Kingdom → Subclass), keyed by InChIKey.\n"
                "- **NPClassifier** — natural-product pathway/superclass/class, keyed by SMILES."
            )
        services = st.segmented_control(
            "Services",
            options=["both", "classyfire", "npclassifier"],
            format_func=lambda x: {
                "both": "Both",
                "classyfire": "ClassyFire",
                "npclassifier": "NPClassifier",
            }[x],
            default=st.session_state["services"],
            disabled=st.session_state["is_classifying"],
            label_visibility="collapsed",
            key="services",
        )

        st.subheader("Service health")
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

        if services in ("both", "npclassifier"):
            with st.popover("ℹ PubChem"):
                st.markdown(
                    "Used to resolve InChIKey → SMILES so NPClassifier can run on InChIKey-only rows."
                )
            st.checkbox(
                "Resolve InChIKeys via PubChem",
                value=st.session_state["use_pubchem"],
                disabled=st.session_state["is_classifying"],
                key="use_pubchem",
            )

        cf_open = snap.get("classyfire_gnps", {}).get("failures", 0) >= snap.get(
            "classyfire_gnps", {}
        ).get("threshold", 3) and snap.get("classyfire_wishart", {}).get(
            "failures", 0
        ) >= snap.get("classyfire_wishart", {}).get("threshold", 3)
        np_open = snap.get("npclassifier", {}).get("failures", 0) >= snap.get(
            "npclassifier", {}
        ).get("threshold", 3)
        if cf_open and services in ("both", "classyfire"):
            st.warning(
                "ClassyFire is currently unavailable (both endpoints in cooldown). Switch to NPClassifier only."
            )
        if np_open and services in ("both", "npclassifier"):
            st.warning(
                "NPClassifier is currently unavailable. Switch to ClassyFire only."
            )

    if services not in ("both", "classyfire", "npclassifier"):
        return "both"
    return services


# --------------------------------------------------------------------------- #
# Single-molecule tab helpers
# --------------------------------------------------------------------------- #


@st.fragment
def _render_live_preview(input_value: str) -> None:
    """OpenChemLib via components.v1.html (iframe) for JS execution.

    Browser-side rendering — no Streamlit rerun while the user types.
    CDN failure → status text falls back; classification itself unaffected
    (server-side RDKit SVG renders the post-submit dialog).
    """
    safe_value = input_value.replace("`", "\\`")
    html = f"""
<div id="ocl-preview" style="width:244px;height:244px;border:1px solid #eee;border-radius:6px;display:flex;align-items:center;justify-content:center;font-family:monospace;font-size:11px;color:#666;">
  enter a structure…
</div>
<div id="ocl-status" style="font-size:11px;color:#888;margin-top:4px;height:14px;"></div>
<script>
(function() {{
  if (window.__noClsLivePreviewLoaded) {{
    window.__noClsCurrentValue = `{safe_value}`;
    return;
  }}
  window.__noClsLivePreviewLoaded = true;
  window.__noClsCurrentValue = `{safe_value}`;

  const previewEl = document.getElementById('ocl-preview');
  const statusEl = document.getElementById('ocl-status');
  const parser = new DOMParser();

  function setSvg(svgString) {{
    while (previewEl.firstChild) previewEl.removeChild(previewEl.firstChild);
    const doc = parser.parseFromString(svgString, 'image/svg+xml');
    const svgNode = doc.documentElement;
    if (svgNode && svgNode.nodeName.toLowerCase() === 'svg') {{
      previewEl.appendChild(svgNode);
    }} else {{
      previewEl.textContent = 'Render error';
    }}
  }}

  function setText(msg) {{
    while (previewEl.firstChild) previewEl.removeChild(previewEl.firstChild);
    previewEl.textContent = msg;
  }}

  const script = document.createElement('script');
  script.src = 'https://unpkg.com/openchemlib/dist/openchemlib-full.js';
  document.head.appendChild(script);

  setTimeout(function() {{
    if (!window.OCL) {{
      setText('Live preview unavailable');
      statusEl.textContent = 'OpenChemLib CDN unreachable.';
    }}
  }}, 3000);

  let last = '';
  const cache = {{}};
  const INCHIKEY_RE = /^[A-Z]{{14}}-[A-Z]{{10}}-[A-Z]$/;

  async function render(value) {{
    if (!window.OCL) return;
    if (!value) {{ setText('enter a structure…'); statusEl.textContent = ''; return; }}
    statusEl.textContent = '';
    try {{
      let smi = value;
      if (INCHIKEY_RE.test(value.trim())) {{
        const k = value.trim();
        if (cache[k]) {{
          smi = cache[k];
        }} else {{
          statusEl.textContent = 'Looking up InChIKey…';
          const r = await fetch('https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/' + encodeURIComponent(k) + '/property/ConnectivitySMILES/JSON');
          if (!r.ok) {{ statusEl.textContent = 'InChIKey not found in PubChem'; return; }}
          const d = await r.json();
          smi = d.PropertyTable.Properties[0].ConnectivitySMILES;
          cache[k] = smi;
          statusEl.textContent = '';
        }}
      }}
      const mol = OCL.Molecule.fromSmiles(smi);
      setSvg(mol.toSVG(244, 244));
    }} catch (e) {{
      statusEl.textContent = 'Invalid structure';
    }}
  }}

  setInterval(function() {{
    const v = window.__noClsCurrentValue || '';
    if (v !== last) {{ last = v; render(v); }}
  }}, 300);
}})();
</script>
"""
    components.html(html, height=280)


@st.dialog("Structure")
def _show_structure_dialog(smiles: str | None, inchikey: str | None) -> None:
    if smiles:
        svg = smiles_to_svg(smiles, width=600, height=500)
        if svg:
            st.html(svg)
        st.code(smiles, language="text")
    if inchikey:
        st.code(inchikey, language="text")


def _render_single_tab(services: ServiceSel) -> None:
    st.subheader("Classify a single molecule")
    col_input, col_preview = st.columns([2, 1])
    with col_input:
        raw = st.text_area(
            "SMILES, InChI, or InChIKey",
            value="",
            height=120,
            key="single_input",
            placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
        )
        clicked = st.button(
            "Classify", type="primary", disabled=st.session_state["is_classifying"]
        )
    with col_preview:
        _render_live_preview(raw or "")

    if not clicked:
        return

    parsed = parse_molecule(raw.strip())
    if not parsed.ok:
        st.error(f"Couldn't parse input: {parsed.error}")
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
                client, smiles=smiles or "", inchikey=inchikey or "", services=services
            )

    with st.spinner("Classifying…", show_time=True):
        result = asyncio.run(_run())

    st.markdown("### Result")
    st.dataframe(
        [{**result, "SMILES": smiles or "", "InChIKey": inchikey or ""}],
        hide_index=True,
        use_container_width=True,
    )
    if st.button("🔍 Expand structure"):
        _show_structure_dialog(smiles, inchikey)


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


def _run_batch(df: pd.DataFrame, mapping: ColumnMapping, services: ServiceSel) -> None:
    st.session_state["is_classifying"] = True
    use_pubchem = st.session_state.get("use_pubchem", True)
    pubchem_attempted = 0
    pubchem_resolved = 0

    status = st.status(f"Classifying {len(df)} rows…", expanded=True, state="running")
    progress = st.empty()

    async def _pipeline():
        nonlocal pubchem_attempted, pubchem_resolved
        status.update(label="Parsing rows…")
        parsed_rows = await parse_table_with_mapping(df, mapping)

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
                for p in parsed_rows:
                    if p.inchikey in resolved_map and resolved_map[p.inchikey]:
                        p.smiles = resolved_map[p.inchikey]
                        pubchem_resolved += 1

        status.update(
            label=f"Calling classifiers ({len(parsed_rows)} rows, concurrency 4)…"
        )
        rows_for_call = [(p.smiles or "", p.inchikey or "") for p in parsed_rows]

        def _on_progress(done: int, total: int) -> None:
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

        rows_out.append(
            {
                "#": i,
                "Name": p.name or "",
                "Source": p.source,
                "SMILES": p.smiles or "",
                "InChIKey": p.inchikey or "",
                "Status": status_str,
                # ClassyFire columns — present even for npclassifier-only runs (empty strings)
                "CF: Kingdom": (c or {}).get("Kingdom", ""),
                "CF: Superclass": (c or {}).get("Superclass", ""),
                "CF: Class": (c or {}).get("Class", ""),
                "CF: Subclass": (c or {}).get("Subclass", ""),
                "CF: Direct Parent": (c or {}).get("Direct_Parent", ""),
                "CF: Molecular Framework": (c or {}).get("Molecular_Framework", ""),
                "CF: ChEMONT (Class)": (c or {}).get("ChEMONT_ID_Class", ""),
                # NPClassifier columns — present even for classyfire-only runs (empty strings)
                "NP: Pathway": (c or {}).get("NP_Pathway", ""),
                "NP: Superclass": (c or {}).get("NP_Superclass", ""),
                "NP: Class": (c or {}).get("NP_Class", ""),
                "NP: Glycoside": bool((c or {}).get("NP_isglycoside", False)),
                "Compound Type": (c or {}).get(
                    "Compound_Type", "Unknown (NP unavailable)"
                ),
                "Notes": notes,
            }
        )

    result_df = pd.DataFrame(rows_out)
    st.session_state["batch_result"] = result_df
    st.session_state["batch_pubchem_stats"] = {
        "attempted": pubchem_attempted,
        "resolved": pubchem_resolved,
    }
    st.session_state["is_classifying"] = False
    elapsed = time.perf_counter() - t0
    n_failed = int(result_df["Status"].astype(str).str.startswith("✗").sum())
    status.update(
        label=f"Classified {len(result_df)} rows in {elapsed:.1f}s.", state="complete"
    )
    st.toast(f"Classified {len(result_df)} rows in {elapsed:.1f}s", icon="✅")
    if n_failed:
        st.toast(f"⚠ {n_failed} rows failed", icon="⚠️")


@st.fragment
def _render_result_table(result_df: pd.DataFrame) -> None:
    n = len(result_df)
    if n <= DEFAULT_IMAGE_ON_THRESHOLD:
        default_on, disabled = True, False
    elif n <= HARD_IMAGE_CAP:
        default_on, disabled = False, False
    else:
        default_on, disabled = False, True

    image_on = st.checkbox(
        f"Show molecule images ({'auto-on ≤' + str(DEFAULT_IMAGE_ON_THRESHOLD) if n <= DEFAULT_IMAGE_ON_THRESHOLD else 'manual; >' + str(HARD_IMAGE_CAP) + ' blocked'})",
        value=default_on,
        disabled=disabled,
        key="image_toggle",
    )
    if disabled:
        st.caption(
            f"Image rendering disabled for batches >{HARD_IMAGE_CAP} rows. Filter first, then enable."
        )

    # Substring search + Status multiselect (replaces dataframe_explorer per gate 4).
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

    filtered = result_df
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
    if image_on:
        display_df.insert(3, "Structure", display_df["SMILES"].map(_smiles_to_data_uri))

    col_config: dict = {
        "Structure": st.column_config.ImageColumn("Structure", width="small"),
        "SMILES": st.column_config.TextColumn("SMILES", width="medium"),
        "InChIKey": st.column_config.TextColumn("InChIKey", width="medium"),
        "NP: Glycoside": st.column_config.CheckboxColumn("NP: Glycoside"),
    }
    if "CF: ChEMONT (Class)" in display_df.columns:
        col_config["CF: ChEMONT (Class)"] = st.column_config.LinkColumn(
            "CF: ChEMONT (Class)",
            display_text=r"(.*)",
            help="Click to view ontology entry on ClassyFire",
        )
        display_df["CF: ChEMONT (Class)"] = display_df["CF: ChEMONT (Class)"].map(
            lambda v: f"http://classyfire.wishartlab.com/tax_nodes/{v}" if v else ""
        )

    event = st.dataframe(
        display_df,
        column_config=col_config,
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        use_container_width=True,
    )
    if event.selection.rows:  # pyright: ignore[reportAttributeAccessIssue]
        idx = event.selection.rows[0]  # pyright: ignore[reportAttributeAccessIssue]
        sel = display_df.iloc[idx]
        _show_structure_dialog(sel.get("SMILES") or None, sel.get("InChIKey") or None)


@st.fragment
def _render_stats_panel(result_df: pd.DataFrame) -> None:
    summary = compute_summary(result_df)
    prior = st.session_state.get("prior_summary")
    render_metric_tiles(summary, prior=prior)

    # Use data presence checks rather than column presence, so single-service
    # runs still work (all columns are always present, some just have empty strings).
    has_cf = result_df["CF: Kingdom"].astype(str).str.strip().ne("").any()
    has_np = result_df["NP: Pathway"].astype(str).str.strip().ne("").any()

    row1_left, row1_right = st.columns(2)
    if has_cf:
        with row1_left:
            st.markdown("**ClassyFire taxonomy**")
            render_sunburst(classyfire_hierarchy(result_df))
    if has_np or "Compound Type" in result_df.columns:
        with row1_right:
            st.markdown("**Compound origin**")
            render_donut(compound_type_breakdown(result_df))

    row2_left, row2_right = st.columns(2)
    if has_np:
        with row2_left:
            st.markdown("**NPClassifier — top 10 pathways**")
            render_top_pathways(np_pathway_top_n(result_df, n=10))
    with row2_right:
        st.markdown("**Input sources**")
        render_source_breakdown(
            source_breakdown(result_df),
            pubchem_stats=st.session_state.get("batch_pubchem_stats"),
        )

    render_failures(failure_rows(result_df))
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


def _render_batch_tab(services: ServiceSel) -> None:
    st.subheader("Classify a batch (CSV / XLSX)")
    with st.popover("ℹ How conversions work"):
        st.markdown(
            "| Row source | CF wants InChIKey | NP wants SMILES |\n"
            "|---|---|---|\n"
            "| SMILES   | RDKit local (fast) | direct (free) |\n"
            "| InChI    | RDKit local (fast) | RDKit local (fast) |\n"
            "| InChIKey | direct (free)      | **PubChem network call** |\n"
        )

    uploaded = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx", "xls"])
    if uploaded is None:
        st.session_state["batch_result"] = None
        return

    file_bytes = uploaded.getvalue()
    sig = file_signature(file_bytes)
    if sig != st.session_state.get("batch_file_sig"):
        st.session_state["batch_file_sig"] = sig
        st.session_state["batch_result"] = None
        st.session_state["batch_mapping"] = None

    # load_table signature: (file_bytes: bytes, filename: str) — bytes first.
    df = load_table(file_bytes, uploaded.name)
    if len(df) > MAX_BATCH_ROWS:
        st.error(
            f"Maximum batch size is {MAX_BATCH_ROWS} rows. Split the file and run multiple batches."
        )
        return

    detected = st.session_state.get("batch_mapping") or detect_column_mappings(df)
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

    mapping = ColumnMapping(
        name_col=None if name_col == none_label else name_col,
        smiles_col=None if smiles_col == none_label else smiles_col,
        inchi_col=None if inchi_col == none_label else inchi_col,
        inchikey_col=None if inchikey_col == none_label else inchikey_col,
    )
    st.session_state["batch_mapping"] = mapping

    if not (mapping.smiles_col or mapping.inchi_col or mapping.inchikey_col):
        st.info("Map at least one of SMILES / InChI / InChIKey to proceed.")
        return

    _coverage_panel(df, mapping, services, st.session_state["use_pubchem"])

    # Pre-classify validation: parse first 5 rows
    if st.button("Validate sample (first 5 rows)"):
        sample = df.head(5)
        oks = sum(
            1
            for _, r in sample.iterrows()
            if parse_row_with_mapping(r, mapping).source != "none"
        )
        st.info(f"{oks}/{len(sample)} sample rows parsed OK")

    if len(df) > 500:
        est = len(df) * 1.0  # rough: ~1s/row at concurrency 4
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
        _render_result_table(result_df)
        _render_downloads(result_df, source_filename=uploaded.name)


# --------------------------------------------------------------------------- #
# App entry point — wire tabs
# --------------------------------------------------------------------------- #

services = _render_sidebar()
tab_single, tab_batch = st.tabs(["Single molecule", "Batch upload"])
with tab_single:
    _render_single_tab(services)
with tab_batch:
    _render_batch_tab(services)
