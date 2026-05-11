import httpx
import pytest
import respx

from classifier.chemical_classifier import (
    _CLASSYFIRE_FIEHN,
    _NPCLASSIFIER_URL,
    classify_many,
    create_classifier_client,
)


@pytest.mark.asyncio
@respx.mock
async def test_classify_many_streams_progress():
    keys = [
        "AAAAAAAAAAAAAA-AAAAAAAAAA-A",
        "BBBBBBBBBBBBBB-BBBBBBBBBB-B",
        "CCCCCCCCCCCCCC-CCCCCCCCCC-C",
    ]
    for k in keys:
        respx.get(_CLASSYFIRE_FIEHN.format(key=k)).mock(
            return_value=httpx.Response(200, json={"kingdom": {"name": "Organic compounds"}})
        )
    respx.get(_NPCLASSIFIER_URL).mock(return_value=httpx.Response(200, json={}))
    progress = []
    async with create_classifier_client() as client:
        results = await classify_many(
            client,
            [("CCO", k) for k in keys],
            services="both",
            on_progress=lambda d, t: progress.append((d, t)),
        )
    assert len(results) == 3
    assert progress[-1] == (3, 3)
    # results preserve input order
    assert all("Kingdom" in r for r in results)
