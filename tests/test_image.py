from utils.image import smiles_to_data_uri_uncached, smiles_to_svg


def test_returns_data_uri_for_valid_smiles():
    uri = smiles_to_data_uri_uncached("CCO")
    assert uri is not None
    assert uri.startswith("data:image/png;base64,")
    assert len(uri) > 100


def test_returns_none_for_invalid_smiles():
    assert smiles_to_data_uri_uncached("not_a_smiles_$$") is None


def test_returns_none_for_empty():
    assert smiles_to_data_uri_uncached("") is None
    assert smiles_to_data_uri_uncached(None) is None


def test_smiles_to_svg_returns_svg_string():
    svg = smiles_to_svg("CCO", width=400, height=300)
    assert svg is not None
    assert svg.startswith("<?xml") or svg.startswith("<svg")
    assert "</svg>" in svg


def test_smiles_to_svg_returns_none_for_invalid():
    assert smiles_to_svg("not_a_smiles_$$") is None
