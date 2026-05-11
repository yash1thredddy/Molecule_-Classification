import httpx
import pytest
import respx

from classifier.chemical_classifier import (
    _CLASSYFIRE_FIEHN,
    _CLASSYFIRE_GNPS,
    _CLASSYFIRE_WISHART,
    create_classifier_client,
    get_classyfire_classification,
)


@pytest.mark.asyncio
@respx.mock
async def test_classyfire_retries_on_429():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    route = respx.get(_CLASSYFIRE_FIEHN.format(key=key)).mock(
        side_effect=[
            httpx.Response(429, json={}),
            httpx.Response(429, json={}),
            httpx.Response(200, json={"kingdom": {"name": "Organic compounds"}}),
        ]
    )
    async with create_classifier_client() as client:
        result = await get_classyfire_classification(client, key)
    assert route.call_count >= 3
    assert result is not None


@pytest.mark.asyncio
@respx.mock
async def test_classyfire_uses_fiehn_first_when_all_endpoints_up():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    fiehn = respx.get(_CLASSYFIRE_FIEHN.format(key=key)).mock(
        return_value=httpx.Response(200, json={"kingdom": {"name": "Organic compounds"}})
    )
    gnps = respx.get(_CLASSYFIRE_GNPS.format(key=key)).mock(
        return_value=httpx.Response(200, json={})
    )
    wishart = respx.get(_CLASSYFIRE_WISHART.format(key=key)).mock(
        return_value=httpx.Response(200, json={})
    )
    async with create_classifier_client() as client:
        result = await get_classyfire_classification(client, key)
    assert fiehn.called
    assert not gnps.called
    assert not wishart.called
    assert result["kingdom"]["name"] == "Organic compounds"


@pytest.mark.asyncio
@respx.mock
async def test_classyfire_falls_through_fiehn_to_gnps():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    respx.get(_CLASSYFIRE_FIEHN.format(key=key)).mock(return_value=httpx.Response(404))
    gnps = respx.get(_CLASSYFIRE_GNPS.format(key=key)).mock(
        return_value=httpx.Response(200, json={"kingdom": {"name": "Organic compounds"}})
    )
    async with create_classifier_client() as client:
        result = await get_classyfire_classification(client, key)
    assert gnps.called
    assert result["kingdom"]["name"] == "Organic compounds"


@pytest.mark.asyncio
@respx.mock
async def test_classyfire_falls_through_to_wishartlab_when_first_two_fail():
    key = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    respx.get(_CLASSYFIRE_FIEHN.format(key=key)).mock(return_value=httpx.Response(503))
    respx.get(_CLASSYFIRE_GNPS.format(key=key)).mock(return_value=httpx.Response(503))
    wishart = respx.get(_CLASSYFIRE_WISHART.format(key=key)).mock(
        return_value=httpx.Response(200, json={"kingdom": {"name": "Organic compounds"}})
    )
    async with create_classifier_client() as client:
        result = await get_classyfire_classification(client, key)
    assert wishart.called
    assert result["kingdom"]["name"] == "Organic compounds"
