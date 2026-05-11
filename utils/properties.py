"""RDKit-derived molecular property descriptors.

Pure compute layer — no UI, no I/O. Single entry point: `compute_properties`
returns a dict of chemist-meaningful descriptors (MW, LogP, TPSA, H-bond
donors/acceptors, rotatable bonds, formula). Returns an empty dict on any
failure so callers can render conditionally without try/except boilerplate.
"""

from __future__ import annotations

import logging

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

logger = logging.getLogger(__name__)


def compute_properties(smiles: str | None) -> dict[str, str]:
    """SMILES → ordered dict of display-ready property strings.

    Keys (insertion order is display order): Formula, MW, LogP, TPSA, HBD,
    HBA, RotBonds. Numeric values are pre-formatted to chemist-friendly
    precision so the UI layer can drop them straight into chips.

    Returns {} on invalid input — callers should treat that as "no panel."
    """
    if not smiles:
        return {}
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception as exc:
        logger.warning("properties_parse_failed smiles=%r err=%s", smiles[:40], exc)
        return {}
    if mol is None:
        return {}

    # RDKit registers these descriptors dynamically at import time so basedpyright
    # can't see them statically — the attributes are real, just stub-invisible.
    try:
        return {
            "Formula": rdMolDescriptors.CalcMolFormula(mol),
            "MW": f"{Descriptors.MolWt(mol):.2f}",  # pyright: ignore[reportAttributeAccessIssue]
            "LogP": f"{Descriptors.MolLogP(mol):.2f}",  # pyright: ignore[reportAttributeAccessIssue]
            "TPSA": f"{Descriptors.TPSA(mol):.1f}",  # pyright: ignore[reportAttributeAccessIssue]
            "HBD": str(Lipinski.NumHDonors(mol)),  # pyright: ignore[reportAttributeAccessIssue]
            "HBA": str(Lipinski.NumHAcceptors(mol)),  # pyright: ignore[reportAttributeAccessIssue]
            "RotBonds": str(Lipinski.NumRotatableBonds(mol)),  # pyright: ignore[reportAttributeAccessIssue]
        }
    except Exception as exc:
        logger.warning("properties_compute_failed smiles=%r err=%s", smiles[:40], exc)
        return {}


def compute_structure_stats(smiles: str | None) -> dict[str, str]:
    """Atom + bond counts plus formula/MW for the expand-structure dialog.

    Separate from `compute_properties` because the dialog wants a small
    structural-stats subset (formula/MW/atoms/bonds), not the drug-likeness panel.
    Returns {} on invalid input.
    """
    if not smiles:
        return {}
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception as exc:
        logger.warning("stats_parse_failed smiles=%r err=%s", smiles[:40], exc)
        return {}
    if mol is None:
        return {}
    try:
        return {
            "Formula": rdMolDescriptors.CalcMolFormula(mol),
            "MW": f"{Descriptors.MolWt(mol):.2f}",  # pyright: ignore[reportAttributeAccessIssue]
            "Atoms": str(mol.GetNumAtoms()),
            "Bonds": str(mol.GetNumBonds()),
            "Isomeric_SMILES": Chem.MolToSmiles(mol, isomericSmiles=True),
        }
    except Exception as exc:
        logger.warning("stats_compute_failed smiles=%r err=%s", smiles[:40], exc)
        return {}


PROPERTY_UNITS: dict[str, str] = {
    "MW": "g/mol",
    "TPSA": "Å²",
}

PROPERTY_LABELS: dict[str, str] = {
    "Formula": "Formula",
    "MW": "Mol. weight",
    "LogP": "LogP",
    "TPSA": "TPSA",
    "HBD": "H-bond donors",
    "HBA": "H-bond acceptors",
    "RotBonds": "Rotatable bonds",
}

# Subset shown in the batch result table by default; the rest hide behind a
# "Show all properties" toggle. Keeps the table scannable while the export
# carries every property.
PROPERTY_VISIBLE_DEFAULT: tuple[str, ...] = ("MW", "LogP", "TPSA")
