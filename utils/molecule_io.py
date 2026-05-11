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

import asyncio
import concurrent.futures
import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from collections.abc import Callable
from typing import Literal, TypeVar

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

# Silence RDKit warnings for invalid parses (we surface our own errors).
RDLogger.DisableLog("rdApp.*")  # pyright: ignore[reportAttributeAccessIssue]

InputType = Literal["smiles", "inchi", "inchikey", "unknown"]

_T = TypeVar("_T")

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
        return self.error is None and (
            self.smiles is not None or self.inchikey is not None
        )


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
        return ParsedMolecule(
            raw=raw,
            input_type="unknown",
            smiles=None,
            inchikey=None,
            error="empty input",
        )

    kind = detect_input_type(raw)

    if kind == "inchikey":
        return ParsedMolecule(raw=raw, input_type="inchikey", smiles=None, inchikey=raw)

    if kind == "inchi":
        mol = Chem.MolFromInchi(raw)
        if mol is None:
            return ParsedMolecule(
                raw=raw,
                input_type="inchi",
                smiles=None,
                inchikey=None,
                error="invalid InChI",
            )
        smiles = Chem.MolToSmiles(mol)
        inchikey = Chem.MolToInchiKey(mol) or None
        return ParsedMolecule(
            raw=raw, input_type="inchi", smiles=smiles, inchikey=inchikey
        )

    # SMILES
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return ParsedMolecule(
            raw=raw,
            input_type="smiles",
            smiles=None,
            inchikey=None,
            error="invalid SMILES",
        )
    smiles = Chem.MolToSmiles(mol)
    inchikey = Chem.MolToInchiKey(mol) or None
    return ParsedMolecule(
        raw=raw, input_type="smiles", smiles=smiles, inchikey=inchikey
    )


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
    return str(df.columns[0]) if len(df.columns) == 1 else None


def parse_table(df: pd.DataFrame, column: str) -> list[ParsedMolecule]:
    """Parse every row of the given column into ParsedMolecule entries."""
    return [parse_molecule(str(v) if pd.notna(v) else "") for v in df[column].tolist()]


# --------------------------------------------------------------------------- #
# Task 2.1 — Unicode-safe header normalizer
# --------------------------------------------------------------------------- #

# NBSP, zero-width space, ZWNJ, ZWJ, BOM, regular space (so multi-word headers compress)
_ZERO_WIDTH = str.maketrans("", "", "\xa0​‌‍﻿ \t_-.")


def _normalize_header(col: str) -> str:
    """Lowercase, strip surrounding whitespace, and remove NBSP / zero-width /
    BOM / space / tab / underscore / hyphen / period so all of "Compound Name",
    "compound_name", "compound-name", and "Inchi.Key" collapse to the same
    canonical form before being matched against the variant sets."""
    return col.strip().translate(_ZERO_WIDTH).lower()


# --------------------------------------------------------------------------- #
# Task 2.2 — ColumnMapping dataclass + detect_column_mappings
# --------------------------------------------------------------------------- #

# Variants are matched against the normalized header (lowercase, spaces /
# underscores / hyphens / periods stripped). So `compound_name`, `Compound Name`,
# and `compound.name` all reduce to `compoundname` before matching.
_NAME_VARIANTS = {
    # generic
    "name",
    "compoundname",
    "compound",
    "molecule",
    "moleculename",
    "molname",
    "mol",
    "title",
    "label",
    "item",
    # identifiers commonly used as the row label
    "id",
    "identifier",
    "compoundid",
    "molid",
    "moleculeid",
    "rowid",
    # IUPAC / preferred / common names
    "iupacname",
    "iupac",
    "preferredname",
    "prefname",
    "commonname",
    "tradename",
    "displayname",
    # database-export columns
    "cid",
    "pubchemcid",
    "chemblid",
    "drugbankid",
    "casnumber",
    "cas",
    # drug naming
    "drug",
    "drugname",
    # synonyms
    "synonym",
    "synonyms",
    "syn",
    "alias",
}
_SMILES_VARIANTS = {
    "smiles",
    "smile",  # common typo / singular
    "smi",
    "smilescode",
    "smilesstring",
    "smilesnotation",
    "canonicalsmiles",
    "canonsmiles",
    "canonsmi",
    "canonical",
    "isomericsmiles",
    "isomeric",
    "structure",
    "molsmiles",
    "molecularsmiles",
}
_INCHI_VARIANTS = {
    "inchi",
    "standardinchi",
    "inchistring",
    "fullinchi",
    "inchimain",
    "standardizedinchi",
    "molinchi",
}
_INCHIKEY_VARIANTS = {
    "inchikey",
    "standardinchikey",
    "inchikeystandard",
    "standardizedinchikey",
    "molinchikey",
    # Deliberately do NOT match bare "key" — too generic and would false-match
    # unrelated primary-key columns. All variants must include "inchi".
}


@dataclass
class ColumnMapping:
    name_col: str | None = None
    smiles_col: str | None = None
    inchi_col: str | None = None
    inchikey_col: str | None = None

    def signature(self) -> tuple[str | None, str | None, str | None, str | None]:
        """Hashable representation for cache keys."""
        return (self.name_col, self.smiles_col, self.inchi_col, self.inchikey_col)


def detect_column_mappings(df: pd.DataFrame) -> ColumnMapping:
    """Auto-detect mapping from a DataFrame's headers. Returns ColumnMapping with
    None for any field whose variants don't appear."""
    m = ColumnMapping()
    for col in df.columns:
        normalized = _normalize_header(str(col))
        if m.name_col is None and normalized in _NAME_VARIANTS:
            m.name_col = col
        elif m.smiles_col is None and normalized in _SMILES_VARIANTS:
            m.smiles_col = col
        elif m.inchi_col is None and normalized in _INCHI_VARIANTS:
            m.inchi_col = col
        elif m.inchikey_col is None and normalized in _INCHIKEY_VARIANTS:
            m.inchikey_col = col
    return m


# --------------------------------------------------------------------------- #
# Task 2.3 — RDKit-in-executor wrapper
# --------------------------------------------------------------------------- #

RDKIT_TIMEOUT_SEC = 15
RDKIT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="rdkit"
)


class RDKitTimeout(Exception):
    """Raised when an RDKit call exceeds RDKIT_TIMEOUT_SEC."""


async def _rdkit_call(fn: Callable[..., _T], *args: object) -> _T:
    """Run a sync RDKit call in the bounded thread pool with a hard timeout.
    Prevents pathological structures from blocking the event loop."""
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(RDKIT_EXECUTOR, fn, *args),
            timeout=RDKIT_TIMEOUT_SEC,
        )
    except asyncio.TimeoutError as exc:
        raise RDKitTimeout(f"RDKit call exceeded {RDKIT_TIMEOUT_SEC}s") from exc


# --------------------------------------------------------------------------- #
# Task 2.4 — ParsedRow dataclass + parse_row_with_mapping (sync)
# --------------------------------------------------------------------------- #


@dataclass
class ParsedRow:
    smiles: str | None = None
    inchikey: str | None = None
    source: Literal["smiles", "inchi", "inchikey", "none"] = "none"
    parse_error: str | None = None
    name: str | None = None


def _is_blank(value) -> bool:
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in ("", "nan", "n/a", "na", "none", "null")


def parse_row_with_mapping(row: pd.Series, mapping: ColumnMapping) -> ParsedRow:
    """Per-row precedence: SMILES > InChI > InChIKey. Falls through within a row
    when the higher-precedence cell fails to parse (messy CSVs)."""
    name = None
    if mapping.name_col and not _is_blank(row.get(mapping.name_col)):
        name = str(row[mapping.name_col]).strip()

    if mapping.smiles_col and not _is_blank(row.get(mapping.smiles_col)):
        raw = str(row[mapping.smiles_col]).strip()
        mol = Chem.MolFromSmiles(raw)
        if mol is not None:
            return ParsedRow(
                smiles=Chem.MolToSmiles(mol),
                inchikey=Chem.MolToInchiKey(mol),
                source="smiles",
                name=name,
            )

    if mapping.inchi_col and not _is_blank(row.get(mapping.inchi_col)):
        raw = str(row[mapping.inchi_col]).strip()
        mol = Chem.MolFromInchi(raw)
        if mol is not None:
            return ParsedRow(
                smiles=Chem.MolToSmiles(mol),
                inchikey=Chem.MolToInchiKey(mol),
                source="inchi",
                name=name,
            )

    if mapping.inchikey_col and not _is_blank(row.get(mapping.inchikey_col)):
        key = str(row[mapping.inchikey_col]).strip().upper()
        if INCHIKEY_RE.match(key):
            return ParsedRow(smiles=None, inchikey=key, source="inchikey", name=name)

    return ParsedRow(source="none", parse_error="no usable structure", name=name)


# --------------------------------------------------------------------------- #
# Task 2.5 — parse_row_with_mapping_async
# --------------------------------------------------------------------------- #


async def parse_row_with_mapping_async(
    row: pd.Series, mapping: ColumnMapping
) -> ParsedRow:
    """Async variant — wraps each RDKit call in `_rdkit_call` so a pathological
    structure cannot block the event loop. Use in batch flows; the single-molecule
    flow uses the sync version directly."""
    name = None
    if mapping.name_col and not _is_blank(row.get(mapping.name_col)):
        name = str(row[mapping.name_col]).strip()

    if mapping.smiles_col and not _is_blank(row.get(mapping.smiles_col)):
        raw = str(row[mapping.smiles_col]).strip()
        try:
            mol = await _rdkit_call(Chem.MolFromSmiles, raw)
            if mol is not None:
                smi = await _rdkit_call(Chem.MolToSmiles, mol)
                ik = await _rdkit_call(Chem.MolToInchiKey, mol)
                return ParsedRow(smiles=smi, inchikey=ik, source="smiles", name=name)
        except RDKitTimeout:
            return ParsedRow(source="none", parse_error="rdkit_timeout", name=name)

    if mapping.inchi_col and not _is_blank(row.get(mapping.inchi_col)):
        raw = str(row[mapping.inchi_col]).strip()
        try:
            mol = await _rdkit_call(Chem.MolFromInchi, raw)
            if mol is not None:
                smi = await _rdkit_call(Chem.MolToSmiles, mol)
                ik = await _rdkit_call(Chem.MolToInchiKey, mol)
                return ParsedRow(smiles=smi, inchikey=ik, source="inchi", name=name)
        except RDKitTimeout:
            return ParsedRow(source="none", parse_error="rdkit_timeout", name=name)

    if mapping.inchikey_col and not _is_blank(row.get(mapping.inchikey_col)):
        key = str(row[mapping.inchikey_col]).strip().upper()
        if INCHIKEY_RE.match(key):
            return ParsedRow(smiles=None, inchikey=key, source="inchikey", name=name)

    return ParsedRow(source="none", parse_error="no usable structure", name=name)


# --------------------------------------------------------------------------- #
# Task 2.6 — parse_table_with_mapping
# --------------------------------------------------------------------------- #


async def parse_table_with_mapping(
    df: pd.DataFrame, mapping: ColumnMapping
) -> list[ParsedRow]:
    """Parse every row in `df` using `mapping`. Concurrent across the row dimension —
    each row's RDKit work runs in `RDKIT_EXECUTOR`. Single-row failures are tolerated:
    any unexpected exception becomes a ParsedRow with parse_error set, so the rest
    of the batch survives."""
    coros = [parse_row_with_mapping_async(row, mapping) for _, row in df.iterrows()]
    results = await asyncio.gather(*coros, return_exceptions=True)
    out: list[ParsedRow] = []
    for r in results:
        if isinstance(r, BaseException):
            out.append(
                ParsedRow(
                    source="none", parse_error=f"unexpected: {type(r).__name__}: {r}"
                )
            )
        else:
            out.append(r)
    return out


# --------------------------------------------------------------------------- #
# Task 2.7 — file_signature
# --------------------------------------------------------------------------- #


def file_signature(file_bytes: bytes) -> str:
    """SHA-1 of first 64 KB. Cheap on big XLSX, collision-safe for distinct content.

    SHA-1 is used as a cache key, not a security boundary — collision resistance
    against accidental input variation is the only requirement.
    """
    return hashlib.sha1(file_bytes[:65536]).hexdigest()
