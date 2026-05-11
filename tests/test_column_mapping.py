import pandas as pd

from utils.molecule_io import ColumnMapping, detect_column_mappings


def test_detect_three_columns_from_typical_csv_headers():
    df = pd.DataFrame(columns=["Compound Name", "SMILES", "InChI", "InChIKey"])
    m = detect_column_mappings(df)
    assert m.name_col == "Compound Name"
    assert m.smiles_col == "SMILES"
    assert m.inchi_col == "InChI"
    assert m.inchikey_col == "InChIKey"


def test_detect_handles_unicode_garbage():
    df = pd.DataFrame(columns=["﻿smiles", "InChI​"])
    m = detect_column_mappings(df)
    assert m.smiles_col == "﻿smiles"
    assert m.inchi_col == "InChI​"


def test_detect_returns_none_for_unknown_headers():
    df = pd.DataFrame(columns=["foo", "bar"])
    m = detect_column_mappings(df)
    assert m.smiles_col is None
    assert m.inchi_col is None
    assert m.inchikey_col is None
    assert m.name_col is None
