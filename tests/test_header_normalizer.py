from utils.molecule_io import _normalize_header


def test_normalize_strips_zero_width_and_lowercases():
    assert _normalize_header("SMILES") == "smiles"
    assert _normalize_header(" InChIKey ​") == "inchikey"
    assert _normalize_header("﻿Name") == "name"
    assert _normalize_header("Compound Name") == "compoundname"


def test_normalize_strips_zwnj_zwj_and_tab():
    # ZWNJ (U+200C), ZWJ (U+200D), and literal tab character should all be stripped.
    assert _normalize_header("SMI‌LES") == "smiles"
    assert _normalize_header("In‍ChI") == "inchi"
    assert _normalize_header("SMILES\t") == "smiles"
    assert _normalize_header("\tSMILES") == "smiles"
