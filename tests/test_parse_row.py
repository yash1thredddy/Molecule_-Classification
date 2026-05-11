import pandas as pd

from utils.molecule_io import ColumnMapping, parse_row_with_mapping


def _row(d):
    return pd.Series(d)


def test_smiles_wins_over_inchi_and_inchikey():
    m = ColumnMapping(smiles_col="smi", inchi_col="ic", inchikey_col="ik")
    r = _row({"smi": "CCO", "ic": "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "ik": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"})
    pr = parse_row_with_mapping(r, m)
    assert pr.source == "smiles"
    assert pr.smiles is not None
    assert pr.inchikey is not None


def test_falls_back_to_inchi_when_smiles_invalid():
    m = ColumnMapping(smiles_col="smi", inchi_col="ic", inchikey_col=None)
    r = _row({"smi": "not_a_smiles_$$", "ic": "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"})
    pr = parse_row_with_mapping(r, m)
    assert pr.source == "inchi"


def test_falls_back_to_inchikey_when_others_missing():
    m = ColumnMapping(smiles_col="smi", inchi_col=None, inchikey_col="ik")
    r = _row({"smi": "", "ik": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"})
    pr = parse_row_with_mapping(r, m)
    assert pr.source == "inchikey"
    assert pr.smiles is None
    assert pr.inchikey == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"


def test_no_usable_structure_returns_error():
    m = ColumnMapping(smiles_col="smi", inchi_col="ic", inchikey_col="ik")
    r = _row({"smi": "", "ic": "", "ik": "garbage"})
    pr = parse_row_with_mapping(r, m)
    assert pr.source == "none"
    assert pr.parse_error is not None
