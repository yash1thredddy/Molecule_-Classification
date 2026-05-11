"""SMILES → base64 PNG data-URI for the result table's ImageColumn.

PNG-as-data-URI lets Streamlit's st.dataframe ImageColumn render inline images
without serving files. SVG path is for the single-molecule preview fallback
when the OpenChemLib browser CDN is unreachable.
"""

from __future__ import annotations

import base64
import logging
from io import BytesIO

from rdkit import Chem
from rdkit.Chem.Draw import MolToImage, rdMolDraw2D

logger = logging.getLogger(__name__)

IMAGE_WIDTH = 200
IMAGE_HEIGHT = 140


def smiles_to_data_uri_uncached(smiles: str | None) -> str | None:
    """Render SMILES → 200x140 PNG → base64 data URI. Returns None on any failure
    (invalid SMILES, empty input, RDKit error)."""
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        img = MolToImage(mol, size=(IMAGE_WIDTH, IMAGE_HEIGHT), kekulize=True)
        buf = BytesIO()
        img.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
    except Exception as exc:
        logger.warning("image_render_failed smiles=%r err=%s", smiles[:40], exc)
        return None


def smiles_to_data_uri_factory():
    """Factory returning the Streamlit-cached version. Lazy import so tests
    don't require Streamlit context.

    IMPORTANT — for the cache to work across reruns, call this factory ONCE at
    module-level in app.py, NOT inside a function that re-executes on every rerun.
    @st.cache_data keys by function object identity, so calling the factory per
    rerun creates a fresh empty cache each time.
    """
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def smiles_to_data_uri(smiles: str | None) -> str | None:
        return smiles_to_data_uri_uncached(smiles)

    return smiles_to_data_uri


def smiles_to_svg(
    smiles: str | None, width: int = 600, height: int = 500
) -> str | None:
    """Server-side SVG render. Used as fallback when the OpenChemLib CDN is
    unreachable in the browser."""
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.drawOptions().clearBackground = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception as exc:
        logger.warning("svg_render_failed smiles=%r err=%s", smiles[:40], exc)
        return None
