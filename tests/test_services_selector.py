import httpx
import pytest
import respx

from classifier.chemical_classifier import (
    _CLASSYFIRE_FIEHN,
    _NPCLASSIFIER_URL,
    create_classifier_client,
    get_complete_classification,
)


@pytest.mark.asyncio
@respx.mock
async def test_services_classyfire_only_skips_np():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    cf = respx.get(_CLASSYFIRE_FIEHN.format(key=key)).mock(
        return_value=httpx.Response(200, json={"kingdom": {"name": "Organic compounds"}})
    )
    np = respx.get(_NPCLASSIFIER_URL).mock(return_value=httpx.Response(200, json={}))
    async with create_classifier_client() as client:
        result = await get_complete_classification(
            client, smiles="CCO", inchikey=key, services="classyfire"
        )
    assert cf.called
    assert not np.called
    assert result.get("Kingdom") == "Organic compounds"


@pytest.mark.asyncio
@respx.mock
async def test_services_npclassifier_only_skips_cf():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    cf = respx.get(_CLASSYFIRE_FIEHN.format(key=key)).mock(
        return_value=httpx.Response(200, json={})
    )
    np = respx.get(_NPCLASSIFIER_URL).mock(
        return_value=httpx.Response(200, json={"pathway_results": [{"name": "Polyketides"}]})
    )
    async with create_classifier_client() as client:
        result = await get_complete_classification(
            client, smiles="CCO", inchikey=key, services="npclassifier"
        )
    assert not cf.called
    assert np.called
