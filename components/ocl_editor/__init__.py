"""Bidirectional OpenChemLib molecule editor as a Streamlit custom component.

The frontend (frontend/index.html) owns:
  - the OCL CanvasEditor canvas
  - the SMILES/InChI/InChIKey text input
  - the Classify button

All sync between the canvas and the text input happens in JavaScript inside
the iframe — no Streamlit reruns are triggered during editing. The component
calls Streamlit.setComponentValue exactly once per Classify click, returning
`{"raw": <text>, "commit_id": <Date.now()>}`. Python tracks the last seen
commit_id per session to distinguish a fresh classify event from a rerun on
stale state.
"""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_FRONTEND = Path(__file__).parent / "frontend"

_component = components.declare_component(
    "ocl_editor",
    path=str(_FRONTEND),
)


def st_ocl_editor(
    *,
    initial_smiles: str = "",
    placeholder: str = "e.g. CC(=O)Oc1ccccc1C(=O)O",
    is_classifying: bool = False,
    key: str | None = None,
) -> dict | None:
    """Render the OCL editor + SMILES input + Classify button.

    Args:
        initial_smiles: SMILES to pre-populate the canvas and text input.
            Re-applied only when the value changes across reruns, so it does
            not clobber in-progress user edits.
        placeholder: Text-input placeholder.
        is_classifying: When True, disables the Classify button and shows
            "Classifying…" — mirrors Streamlit's `disabled` semantics for
            the existing inline button.
        key: Streamlit component key.

    Returns:
        None on first render, then `{"raw": str, "commit_id": int}` after every
        Classify click. commit_id is `Date.now()` from the browser; the caller
        should compare against the prior commit_id to detect new clicks.
    """
    return _component(
        initial_smiles=initial_smiles,
        placeholder=placeholder,
        is_classifying=is_classifying,
        key=key,
        default=None,
    )


__all__ = ["st_ocl_editor"]
