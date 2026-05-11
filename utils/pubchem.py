"""
Async PubChem InChIKey → SMILES resolver.

Lives in `utils/` (not `classifier/`) because resolution is *input normalization*,
not classification. Its failures land in the same "couldn't get a usable structure"
surface as RDKit parse failures.

Field-fallback chain is reordered for stereo-aware NPClassifier:
    IsomericSMILES → SMILES → CanonicalSMILES → ConnectivitySMILES.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey"
PUBCHEM_BATCH_SIZE = 50
PUBCHEM_CONCURRENCY = 3
PUBCHEM_PROPERTIES = "IsomericSMILES,SMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey"
_FIELD_FALLBACK = ("IsomericSMILES", "SMILES", "CanonicalSMILES", "ConnectivitySMILES")

# Module-global flag — flipped to False if `verify_batch_endpoint` fails at first use;
# subsequent calls route through per-key GETs.
_PUBCHEM_USE_BATCH = True


def _extract_smiles_from_props(props: dict) -> str | None:
    """Walk the field-fallback chain. Strip whitespace; treat empty as missing."""
    for field in _FIELD_FALLBACK:
        v = props.get(field)
        if v and str(v).strip():
            return str(v).strip()
    return None


async def resolve_one(client: httpx.AsyncClient, inchikey: str) -> str | None:
    """Resolve a single InChIKey to SMILES via per-key GET. Returns None on 404
    or any failure."""
    key = inchikey.strip().upper()
    url = f"{PUBCHEM_BASE}/{key}/property/{PUBCHEM_PROPERTIES}/JSON"
    try:
        resp = await client.get(url, timeout=15.0)
    except httpx.RequestError as exc:
        logger.warning("pubchem_get_failed key=%s err=%s", key, exc)
        return None
    if resp.status_code == 404:
        return None
    if resp.status_code != 200:
        logger.warning("pubchem_get_status key=%s status=%s", key, resp.status_code)
        return None
    try:
        props_list = resp.json().get("PropertyTable", {}).get("Properties", [])
    except ValueError:
        return None
    if not props_list:
        return None
    return _extract_smiles_from_props(props_list[0])


def _chunked(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


async def _resolve_chunk_post(
    client: httpx.AsyncClient, chunk: list[str]
) -> dict[str, str | None]:
    """POST one chunk. Returns dict keyed by uppercase InChIKey. Missing keys map to None."""
    url = f"{PUBCHEM_BASE}/property/{PUBCHEM_PROPERTIES}/JSON"
    body = {"inchikey": ",".join(chunk)}
    try:
        resp = await client.post(url, data=body, timeout=30.0)
    except httpx.RequestError as exc:
        logger.warning("pubchem_post_failed err=%s n=%s", exc, len(chunk))
        return {k.upper(): None for k in chunk}
    if resp.status_code != 200:
        logger.warning(
            "pubchem_post_status status=%s n=%s", resp.status_code, len(chunk)
        )
        return {k.upper(): None for k in chunk}
    try:
        props_list = resp.json().get("PropertyTable", {}).get("Properties", [])
    except ValueError:
        return {k.upper(): None for k in chunk}
    by_key: dict[str, str | None] = {k.upper(): None for k in chunk}
    for props in props_list:
        ik = props.get("InChIKey")
        if not ik:
            continue
        by_key[str(ik).upper()] = _extract_smiles_from_props(props)
    return by_key


async def resolve_batch(
    client: httpx.AsyncClient, inchikeys: list[str]
) -> dict[str, str | None]:
    """Resolve many InChIKeys. Uses POST batching when `_PUBCHEM_USE_BATCH` is True,
    falls back to per-key GET (with `PUBCHEM_CONCURRENCY` semaphore) otherwise.
    Result dict is keyed by uppercase InChIKey."""
    keys_upper = [k.strip().upper() for k in inchikeys if k]
    if not keys_upper:
        return {}

    if _PUBCHEM_USE_BATCH:
        sem = asyncio.Semaphore(PUBCHEM_CONCURRENCY)
        chunks = list(_chunked(keys_upper, PUBCHEM_BATCH_SIZE))

        async def _one_chunk(chunk: list[str]) -> dict[str, str | None]:
            async with sem:
                return await _resolve_chunk_post(client, chunk)

        chunk_results = await asyncio.gather(
            *(_one_chunk(c) for c in chunks),
            return_exceptions=True,
        )
        merged: dict[str, str | None] = {}
        for chunk, chunk_result in zip(chunks, chunk_results):
            if isinstance(chunk_result, BaseException):
                logger.warning(
                    "pubchem_chunk_unexpected_failure err=%s n=%s",
                    chunk_result,
                    len(chunk),
                )
                merged.update({k.upper(): None for k in chunk})
            else:
                merged.update(chunk_result)
        return merged

    # GET fallback
    sem = asyncio.Semaphore(PUBCHEM_CONCURRENCY)

    async def _one_key(k: str):
        async with sem:
            return k, await resolve_one(client, k)

    pairs = await asyncio.gather(
        *(_one_key(k) for k in keys_upper),
        return_exceptions=True,
    )
    result: dict[str, str | None] = {}
    for k, pair in zip(keys_upper, pairs):
        if isinstance(pair, BaseException):
            logger.warning("pubchem_get_unexpected_failure key=%s err=%s", k, pair)
            result[k] = None
        else:
            result[pair[0]] = pair[1]
    return result


async def verify_batch_endpoint(client: httpx.AsyncClient) -> bool:
    """One-shot probe with 2 known InChIKeys. Called once per Streamlit session
    before the first batch run; flips `_PUBCHEM_USE_BATCH` to False on failure."""
    global _PUBCHEM_USE_BATCH
    probe = ["BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "RZVAJINKPMORJF-UHFFFAOYSA-N"]
    result = await _resolve_chunk_post(client, probe)
    ok = any(v is not None for v in result.values())
    if not ok:
        logger.warning(
            "pubchem_batch_probe_failed — falling back to per-key GET for this session"
        )
        _PUBCHEM_USE_BATCH = False
    return ok


def cached_resolve_one_factory():
    """Returns a Streamlit-cached single-key resolver. Imported lazily so this
    module stays Streamlit-import-free for unit testing."""
    import streamlit as st

    @st.cache_data(ttl=24 * 3600, show_spinner=False)
    def cached_resolve_one(inchikey: str) -> str | None:
        """Sync wrapper for app-side single-key lookups. Spins up a one-shot client.
        For batch flows, call `resolve_batch` directly with a shared client."""

        async def _runner():
            async with httpx.AsyncClient() as client:
                return await resolve_one(client, inchikey)

        return asyncio.run(_runner())

    return cached_resolve_one
