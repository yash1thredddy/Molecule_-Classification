"""
Nobs Classification — Streamlit app.

Classifies molecules via ClassyFire (chemical taxonomy) + NPClassifier (natural-product
pathway/superclass/class). Accepts SMILES, InChI, or InChIKey, either as a single
input or as a CSV/XLSX upload.

This is initial scaffolding only — UI and feature decisions are deferred to a
follow-up session.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import streamlit as st

from classifier import create_classifier_client, get_complete_classification
from utils.molecule_io import (
    ParsedMolecule,
    load_table,
    parse_molecule,
    parse_table,
    pick_input_column,
)

st.set_page_config(page_title="Nobs Classification", layout="wide")


# --------------------------------------------------------------------------- #
# Async helpers
# --------------------------------------------------------------------------- #


async def _classify_one(parsed: ParsedMolecule) -> dict:
    """Run classification for a single parsed molecule."""
    async with create_classifier_client() as client:
        return await get_complete_classification(
            client,
            smiles=parsed.smiles or "",
            inchikey=parsed.inchikey or "",
        )


async def _classify_many(parsed_list: list[ParsedMolecule]) -> list[dict]:
    """Run classification for many molecules, sharing one client."""
    async with create_classifier_client() as client:
        return await asyncio.gather(
            *(
                get_complete_classification(
                    client,
                    smiles=p.smiles or "",
                    inchikey=p.inchikey or "",
                )
                for p in parsed_list
            )
        )


def run_async(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #


st.title("Nobs Classification")
st.caption("Classify molecules with ClassyFire + NPClassifier. Accepts SMILES, InChI, or InChIKey.")

single_tab, batch_tab = st.tabs(["Single molecule", "Batch upload"])

with single_tab:
    value = st.text_input(
        "Input",
        placeholder="SMILES (e.g. c1ccc(cc1)O), InChI (e.g. InChI=1S/...), or InChIKey",
    )
    if st.button("Classify", type="primary", disabled=not value.strip()):
        parsed = parse_molecule(value)
        if not parsed.ok:
            st.error(f"Could not parse input: {parsed.error}")
        else:
            st.info(
                f"Detected: **{parsed.input_type}** — "
                f"SMILES: `{parsed.smiles or '—'}` · InChIKey: `{parsed.inchikey or '—'}`"
            )
            if parsed.input_type == "inchikey":
                st.warning(
                    "InChIKey-only input: NPClassifier requires SMILES and will be skipped. "
                    "ClassyFire will still run."
                )
            with st.spinner("Querying ClassyFire and NPClassifier..."):
                result = run_async(_classify_one(parsed))
            if not result.get("classification_available"):
                st.error("No classification available from either service.")
            else:
                st.success("Done.")
                st.json(result)

with batch_tab:
    uploaded = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        try:
            df = load_table(uploaded.getvalue(), uploaded.name)
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
        else:
            st.write(f"Loaded **{len(df)}** rows · columns: {list(df.columns)}")
            default_col = pick_input_column(df)
            column = st.selectbox(
                "Input column",
                options=list(df.columns),
                index=list(df.columns).index(default_col) if default_col in df.columns else 0,
            )
            if st.button("Classify all", type="primary"):
                parsed_list = parse_table(df, column)
                ok_list = [p for p in parsed_list if p.ok]
                with st.spinner(f"Classifying {len(ok_list)} molecules..."):
                    results = run_async(_classify_many(ok_list))
                # Stitch results back to a DataFrame.
                rows = []
                result_iter = iter(results)
                for p in parsed_list:
                    if p.ok:
                        r = next(result_iter)
                        rows.append({"input": p.raw, "smiles": p.smiles, "inchikey": p.inchikey, **r})
                    else:
                        rows.append({"input": p.raw, "smiles": None, "inchikey": None, "error": p.error})
                out_df = pd.DataFrame(rows)
                st.dataframe(out_df, use_container_width=True)
                st.download_button(
                    "Download results (CSV)",
                    data=out_df.to_csv(index=False).encode(),
                    file_name="classification_results.csv",
                    mime="text/csv",
                )
