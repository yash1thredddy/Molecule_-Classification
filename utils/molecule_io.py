"""
Molecule input parsing: SMILES / InChI / InChIKey → (smiles, inchikey).

Notes on input types:
- SMILES: RDKit can compute InChIKey directly.
- InChI: RDKit can convert to SMILES and InChIKey.
- InChIKey: a 27-char hash. Cannot be reversed locally — SMILES will be empty
  unless we look it up via PubChem/UniChem (not yet wired here). NPClassifier
  needs SMILES, so InChIKey-only inputs run ClassyFire only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from typing import Literal

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

# Silence RDKit warnings for invalid parses (we surface our own errors).
RDLogger.DisableLog("rdApp.*")

InputType = Literal["smiles", "inchi", "inchikey", "unknown"]

INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


@dataclass
class ParsedMolecule:
    raw: str
    input_type: InputType
    smiles: str | None
    inchikey: str | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and (self.smiles is not None or self.inchikey is not None)


def detect_input_type(value: str) -> InputType:
    """Heuristic detection. InChIKey is exact-format; InChI starts with 'InChI='; else SMILES."""
    v = value.strip()
    if not v:
        return "unknown"
    if INCHIKEY_RE.match(v):
        return "inchikey"
    if v.lower().startswith("inchi="):
        return "inchi"
    return "smiles"


def parse_molecule(value: str) -> ParsedMolecule:
    """Parse any of SMILES/InChI/InChIKey and return normalized (smiles, inchikey)."""
    raw = (value or "").strip()
    if not raw:
        return ParsedMolecule(raw=raw, input_type="unknown", smiles=None, inchikey=None, error="empty input")

    kind = detect_input_type(raw)

    if kind == "inchikey":
        return ParsedMolecule(raw=raw, input_type="inchikey", smiles=None, inchikey=raw)

    if kind == "inchi":
        mol = Chem.MolFromInchi(raw)
        if mol is None:
            return ParsedMolecule(raw=raw, input_type="inchi", smiles=None, inchikey=None, error="invalid InChI")
        smiles = Chem.MolToSmiles(mol)
        inchikey = Chem.MolToInchiKey(mol) or None
        return ParsedMolecule(raw=raw, input_type="inchi", smiles=smiles, inchikey=inchikey)

    # SMILES
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return ParsedMolecule(raw=raw, input_type="smiles", smiles=None, inchikey=None, error="invalid SMILES")
    smiles = Chem.MolToSmiles(mol)
    inchikey = Chem.MolToInchiKey(mol) or None
    return ParsedMolecule(raw=raw, input_type="smiles", smiles=smiles, inchikey=inchikey)


# --------------------------------------------------------------------------- #
# Tabular input (CSV / XLSX)
# --------------------------------------------------------------------------- #


_CANDIDATE_COLS = ("smiles", "inchi", "inchikey", "structure", "molecule", "compound")


def load_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load CSV or XLSX into a DataFrame based on filename extension."""
    name = filename.lower()
    if name.endswith(".csv"):
        return pd.read_csv(BytesIO(file_bytes))
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(file_bytes))
    raise ValueError(f"Unsupported file type: {filename}")


def pick_input_column(df: pd.DataFrame) -> str | None:
    """Find the most likely input column by name; fall back to first column if obvious."""
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in _CANDIDATE_COLS:
        if cand in lower_map:
            return lower_map[cand]
    return df.columns[0] if len(df.columns) == 1 else None


def parse_table(df: pd.DataFrame, column: str) -> list[ParsedMolecule]:
    """Parse every row of the given column into ParsedMolecule entries."""
    return [parse_molecule(str(v) if pd.notna(v) else "") for v in df[column].tolist()]
