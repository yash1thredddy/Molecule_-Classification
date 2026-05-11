import httpx
import pytest
import respx

from utils.pubchem import (
    PUBCHEM_BASE,
    _extract_smiles_from_props,
    resolve_one,
)


@pytest.fixture(autouse=True)
def reset_pubchem_use_batch():
    """Reset the module-level _PUBCHEM_USE_BATCH flag before/after each test."""
    import utils.pubchem as p
    saved = p._PUBCHEM_USE_BATCH
    p._PUBCHEM_USE_BATCH = True
    yield
    p._PUBCHEM_USE_BATCH = saved


def test_field_fallback_picks_isomeric_first():
    props = {"InChIKey": "K", "IsomericSMILES": "iso", "SMILES": "raw", "CanonicalSMILES": "canon"}
    assert _extract_smiles_from_props(props) == "iso"


def test_field_fallback_falls_to_smiles():
    props = {"InChIKey": "K", "SMILES": "raw"}
    assert _extract_smiles_from_props(props) == "raw"


def test_field_fallback_returns_none_when_all_missing():
    assert _extract_smiles_from_props({"InChIKey": "K"}) is None


@pytest.mark.asyncio
@respx.mock
async def test_resolve_one_returns_smiles_on_200():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    respx.get(
        f"{PUBCHEM_BASE}/{key}/property/IsomericSMILES,SMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey/JSON"
    ).mock(
        return_value=httpx.Response(200, json={
            "PropertyTable": {
                "Properties": [{"InChIKey": key, "IsomericSMILES": "CC(=O)Oc1ccccc1C(=O)O"}]
            }
        })
    )
    async with httpx.AsyncClient() as client:
        smi = await resolve_one(client, key)
    assert smi == "CC(=O)Oc1ccccc1C(=O)O"


@pytest.mark.asyncio
@respx.mock
async def test_resolve_one_returns_none_on_404():
    key = "AAAAAAAAAAAAAA-AAAAAAAAAA-A"
    respx.get(
        f"{PUBCHEM_BASE}/{key}/property/IsomericSMILES,SMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey/JSON"
    ).mock(return_value=httpx.Response(404))
    async with httpx.AsyncClient() as client:
        smi = await resolve_one(client, key)
    assert smi is None


from utils.pubchem import resolve_batch


@pytest.mark.asyncio
@respx.mock
async def test_resolve_batch_uses_post_and_returns_dict_keyed_by_inchikey():
    keys = ["BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "RZVAJINKPMORJF-UHFFFAOYSA-N"]
    respx.post(
        f"{PUBCHEM_BASE}/property/IsomericSMILES,SMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey/JSON"
    ).mock(
        return_value=httpx.Response(200, json={
            "PropertyTable": {"Properties": [
                {"InChIKey": keys[1], "IsomericSMILES": "smi-2"},   # response order shuffled on purpose
                {"InChIKey": keys[0], "IsomericSMILES": "smi-1"},
            ]}
        })
    )
    async with httpx.AsyncClient() as client:
        out = await resolve_batch(client, keys)
    assert out[keys[0]] == "smi-1"
    assert out[keys[1]] == "smi-2"


@pytest.mark.asyncio
@respx.mock
async def test_resolve_batch_chunks_large_input():
    from utils.pubchem import PUBCHEM_BATCH_SIZE
    keys = [f"AAAAAAAAAAAAA{i:02d}-AAAAAAAAAA-A" for i in range(PUBCHEM_BATCH_SIZE + 5)]
    route = respx.post(
        f"{PUBCHEM_BASE}/property/IsomericSMILES,SMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey/JSON"
    ).mock(
        return_value=httpx.Response(200, json={"PropertyTable": {"Properties": []}})
    )
    async with httpx.AsyncClient() as client:
        await resolve_batch(client, keys)
    assert route.call_count == 2  # 50 + 5


@pytest.mark.asyncio
@respx.mock
async def test_verify_batch_endpoint_flips_flag_on_failure(monkeypatch):
    import utils.pubchem as p
    monkeypatch.setattr(p, "_PUBCHEM_USE_BATCH", True)
    respx.post(
        f"{p.PUBCHEM_BASE}/property/IsomericSMILES,SMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey/JSON"
    ).mock(return_value=httpx.Response(500))
    async with httpx.AsyncClient() as client:
        ok = await p.verify_batch_endpoint(client)
    assert ok is False
    assert p._PUBCHEM_USE_BATCH is False
