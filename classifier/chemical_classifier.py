"""
Chemical Classification Module (Async)

Integrates ClassyFire and NPClassifier for comprehensive chemical taxonomy.

ClassyFire: General chemical taxonomy (Kingdom -> Subclass)
NPClassifier: Natural product-specific classification (Pathway -> Class)

All I/O functions are async and accept an httpx.AsyncClient as first parameter.
Circuit breaker helpers are self-contained.

Salvaged from Impulator. Metrics dependency replaced with a no-op shim so this
module is standalone.

Usage:
    from classifier import get_complete_classification, create_classifier_client

    async with create_classifier_client() as client:
        classification = await get_complete_classification(client, smiles="...", inchikey="...")
        print(classification['Class'])       # ClassyFire class
        print(classification['NP_Pathway'])  # NPClassifier pathway
"""

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from typing import Literal

import httpx
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    retry_if_result,
    stop_after_attempt,
    wait_random_exponential,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Concurrency, batching, endpoints
# --------------------------------------------------------------------------- #

HTTPX_MAX_CONNECTIONS = 12
CLASSIFIER_CONCURRENCY = 4

# ClassyFire triple-endpoint rotation (revised 2026-05-10 per Phase 0 gate 2).
# Fiehn lab primary, GNPS fallback 1, WishartLab fallback 2.
_CLASSYFIRE_FIEHN = "https://cfb.fiehnlab.ucdavis.edu/entities/{key}.json"
_CLASSYFIRE_GNPS = "https://gnps-classyfire.ucsd.edu/entities/{key}.json"
_CLASSYFIRE_WISHART = "http://classyfire.wishartlab.com/entities/{key}.json"
_NPCLASSIFIER_URL = "https://npclassifier.gnps2.org/classify"


# --------------------------------------------------------------------------- #
# Metrics shim (no-op replacement for Impulator's backend.core.metrics)
# --------------------------------------------------------------------------- #


class _NoOpMetrics:
    def increment(self, _name: str) -> None: ...
    def record_latency(self, _endpoint: str, _ms: float) -> None: ...


metrics = _NoOpMetrics()


# --------------------------------------------------------------------------- #
# Client factory
# --------------------------------------------------------------------------- #


def create_classifier_client() -> httpx.AsyncClient:
    """Create httpx client for ClassyFire/NPClassifier."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5, read=15, write=10, pool=10),
        limits=httpx.Limits(
            max_connections=HTTPX_MAX_CONNECTIONS,
            max_keepalive_connections=8,
        ),
    )


# --------------------------------------------------------------------------- #
# Self-contained circuit breaker helpers
# --------------------------------------------------------------------------- #

_circuits: dict[str, dict] = {}


def _make_circuit(threshold: int = 3, cooldown: int = 300) -> dict:
    return {
        "failures": 0,
        "open_until": 0.0,
        "threshold": threshold,
        "cooldown": cooldown,
    }


def _get_circuit(endpoint: str) -> dict:
    if endpoint not in _circuits:
        _circuits[endpoint] = _make_circuit()
    return _circuits[endpoint]


def _is_circuit_open(circuit: dict) -> bool:
    if circuit["failures"] < circuit["threshold"]:
        return False
    if time.monotonic() >= circuit["open_until"]:
        circuit["failures"] = circuit["threshold"] - 1  # Half-open
        return False
    return True


def _record_success(circuit: dict) -> None:
    circuit["failures"] = 0
    circuit["open_until"] = 0.0


def _record_failure(circuit: dict) -> None:
    circuit["failures"] += 1
    if circuit["failures"] >= circuit["threshold"]:
        circuit["open_until"] = time.monotonic() + circuit["cooldown"]


_circuits["npclassifier"] = _make_circuit(threshold=5, cooldown=300)


# --------------------------------------------------------------------------- #
# Retry decorator
# --------------------------------------------------------------------------- #

_RATE_LIMITED = object()  # sentinel returned by request handlers on 429/503


def _classifier_retry(max_attempts: int = 5):
    """Tenacity wrapper with full-jitter backoff for shared-infra friendliness."""
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_random_exponential(multiplier=1, max=30),
        retry=(
            retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError))
            | retry_if_result(lambda r: r is _RATE_LIMITED)
        ),
        reraise=True,
    )


# --------------------------------------------------------------------------- #
# Async I/O functions
# --------------------------------------------------------------------------- #


@_classifier_retry()
async def _classyfire_request(
    client: httpx.AsyncClient, url: str
) -> dict | object | None:
    """Single-endpoint request. Returns dict on 200, _RATE_LIMITED sentinel on 429/503,
    None on 404, raises on other 5xx (handled by tenacity)."""
    t0 = time.perf_counter()
    resp = await client.get(url)
    metrics.record_latency("classyfire", (time.perf_counter() - t0) * 1000)
    if resp.status_code in (429, 503):
        return _RATE_LIMITED
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


async def get_classyfire_classification(
    client: httpx.AsyncClient,
    inchikey: str,
) -> dict | None:
    """Triple-endpoint rotation with per-endpoint circuit breakers.
    Order: Fiehn lab → GNPS (self-signed TLS, verify=False) → WishartLab."""
    endpoints = (
        (_CLASSYFIRE_FIEHN, "classyfire_fiehn", False),
        (_CLASSYFIRE_GNPS, "classyfire_gnps", True),  # needs verify=False
        (_CLASSYFIRE_WISHART, "classyfire_wishart", False),
    )
    for url_template, label, needs_insecure in endpoints:
        circuit = _get_circuit(label)
        if _is_circuit_open(circuit):
            logger.warning("circuit_open endpoint=%s", label)
            continue
        url = url_template.format(key=inchikey)
        try:
            if needs_insecure:
                async with httpx.AsyncClient(
                    verify=False,
                    timeout=client.timeout,
                    limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
                ) as insecure_client:
                    data = await _classyfire_request(insecure_client, url)
            else:
                data = await _classyfire_request(client, url)
        except (httpx.HTTPError, RetryError) as exc:
            _record_failure(circuit)
            logger.warning("classyfire_failed endpoint=%s err=%s", label, exc)
            continue
        if data is _RATE_LIMITED:
            _record_failure(circuit)
            continue
        _record_success(circuit)
        if isinstance(data, dict):
            return data
    return None


async def get_npclassifier_classification(
    client: httpx.AsyncClient,
    smiles: str,
    max_retries: int = 5,
) -> dict | None:
    """Fetch NPClassifier prediction by SMILES. Returns NP_* fields or None."""
    circuit = _get_circuit("npclassifier")
    if _is_circuit_open(circuit):
        logger.info("npclassifier_circuit_open")
        return None

    url = _NPCLASSIFIER_URL
    smiles_preview = smiles[:50] + "..." if len(smiles) > 50 else smiles

    @_classifier_retry(max_attempts=max_retries)
    async def _do_fetch() -> dict | object | None:
        _start = time.time()
        response = await client.get(url, params={"smiles": smiles}, timeout=15)
        latency_ms = (time.time() - _start) * 1000

        metrics.increment("api_calls_total")
        metrics.record_latency("npclassifier", latency_ms)

        if response.status_code in (429, 503):
            return _RATE_LIMITED

        if response.status_code == 200:
            data = response.json()
            return {
                "NP_Pathway": data.get("pathway_results", [None])[0]
                if data.get("pathway_results")
                else None,
                "NP_Superclass": data.get("superclass_results", [None])[0]
                if data.get("superclass_results")
                else None,
                "NP_Class": data.get("class_results", [None])[0]
                if data.get("class_results")
                else None,
                "NP_isglycoside": data.get("isglycoside", False),
            }

        if response.status_code >= 500:
            metrics.increment("api_calls_failed")
            raise httpx.ReadTimeout(f"NPClassifier {response.status_code}")

        logger.warning("npclassifier_client_error status=%s", response.status_code)
        return None

    try:
        result = await _do_fetch()
        if isinstance(result, dict):
            _record_success(circuit)
            return result
        return None
    except Exception as exc:
        _record_failure(circuit)
        metrics.increment("api_calls_failed")
        logger.warning("npclassifier_failed smiles=%s error=%s", smiles_preview, exc)
        return None


ServiceSel = Literal["both", "classyfire", "npclassifier"]


async def _noop_none() -> None:
    return None


async def get_complete_classification(
    client: httpx.AsyncClient,
    smiles: str,
    inchikey: str,
    services: ServiceSel = "both",
) -> dict[str, str | bool]:
    """Run selected services in parallel. Either may be skipped via `services`."""
    cf_coro = (
        get_classyfire_classification(client, inchikey)
        if services in ("both", "classyfire") and inchikey
        else _noop_none()
    )
    np_coro = (
        get_npclassifier_classification(client, smiles)
        if services in ("both", "npclassifier") and smiles
        else _noop_none()
    )
    cf_result, np_result = await asyncio.gather(
        cf_coro, np_coro, return_exceptions=True
    )

    cf_data = cf_result if isinstance(cf_result, dict) else None
    np_data = np_result if isinstance(np_result, dict) else None

    out: dict[str, str | bool] = dict(extract_classyfire_fields(cf_data))
    # get_npclassifier_classification already returns the NP_* shaped dict (or None),
    # so we merge it directly. Fill defaults for keys that may be missing.
    out.update(np_data or {})
    out.setdefault("NP_Pathway", "")
    out.setdefault("NP_Superclass", "")
    out.setdefault("NP_Class", "")
    out.setdefault("NP_isglycoside", False)
    out["Compound_Type"] = classify_compound_type(out)
    return out


# --------------------------------------------------------------------------- #
# Pure functions (sync, no I/O)
# --------------------------------------------------------------------------- #


def extract_classyfire_fields(cf_data: dict | None) -> dict[str, str]:
    """Extract 9 ClassyFire fields from API response."""
    empty = {
        "Kingdom": "",
        "Superclass": "",
        "Class": "",
        "Subclass": "",
        "Direct_Parent": "",
        "Molecular_Framework": "",
        "Description": "",
        "ChEMONT_ID_Class": "",
        "ChEMONT_ID_Subclass": "",
    }

    if cf_data is None:
        return empty

    try:

        def safe_get(d, key1, key2="name", default=""):
            val = d.get(key1) if d else None
            if val is None:
                return default
            if isinstance(val, dict):
                return val.get(key2, default) or default
            return str(val) if val else default

        return {
            "Kingdom": safe_get(cf_data, "kingdom", "name"),
            "Superclass": safe_get(cf_data, "superclass", "name"),
            "Class": safe_get(cf_data, "class", "name"),
            "Subclass": safe_get(cf_data, "subclass", "name"),
            "Direct_Parent": safe_get(cf_data, "direct_parent", "name"),
            "Molecular_Framework": cf_data.get("molecular_framework", "") or "",
            "Description": cf_data.get("description", "") or "",
            "ChEMONT_ID_Class": safe_get(cf_data, "class", "chemont_id"),
            "ChEMONT_ID_Subclass": safe_get(cf_data, "subclass", "chemont_id"),
        }
    except Exception as exc:
        logger.error("classyfire_extract_error error=%s", exc)
        return empty


def classify_compound_type(classification: dict) -> str:
    """Infer compound origin: 'Natural Product' or 'Synthetic'."""
    if classification.get("NP_Pathway"):
        return "Natural Product"

    np_keywords = [
        "alkaloid",
        "terpenoid",
        "flavonoid",
        "polyketide",
        "phenylpropanoid",
        "steroid",
        "glycoside",
        "saponin",
        "tannin",
        "coumarin",
        "quinone",
        "lignan",
    ]

    for field in ["Superclass", "Class", "Subclass", "Direct_Parent"]:
        value = (classification.get(field) or "").lower()
        if any(keyword in value for keyword in np_keywords):
            return "Natural Product"

    return "Synthetic"


def get_classification_summary(classification: dict) -> str:
    """Multi-line human-readable summary."""
    lines = ["Chemical Classification Summary", "-" * 50]

    if classification.get("Class"):
        lines.append(
            f"ClassyFire: {classification['Kingdom']} > "
            f"{classification['Superclass']} > "
            f"{classification['Class']} > "
            f"{classification['Subclass']}"
        )
    else:
        lines.append("ClassyFire: No classification available")

    if classification.get("NP_Pathway"):
        lines.append(
            f"NPClassifier: {classification['NP_Pathway']} > "
            f"{classification['NP_Superclass']} > "
            f"{classification['NP_Class']}"
        )
        if classification.get("NP_isglycoside"):
            lines.append("  - Contains glycoside moiety")

    compound_type = classify_compound_type(classification)
    lines.append(f"Compound Type: {compound_type}")

    if classification.get("Molecular_Framework"):
        lines.append(f"Molecular Framework: {classification['Molecular_Framework']}")

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Batch helper
# --------------------------------------------------------------------------- #


async def classify_many(
    client: httpx.AsyncClient,
    rows: Sequence[tuple[str, str]],  # (smiles, inchikey) pairs
    services: ServiceSel = "both",
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, str | bool]]:
    """Classify many rows with bounded concurrency and streaming progress.

    Uses asyncio.as_completed so on_progress fires as each row finishes,
    not all-at-once after gather().
    """
    sem = asyncio.Semaphore(CLASSIFIER_CONCURRENCY)

    async def _one(idx: int, smi: str, ik: str) -> tuple[int, dict[str, str | bool]]:
        async with sem:
            result = await get_complete_classification(
                client, smiles=smi, inchikey=ik, services=services
            )
            return idx, result

    tasks = [asyncio.create_task(_one(i, smi, ik)) for i, (smi, ik) in enumerate(rows)]
    results: dict[int, dict[str, str | bool]] = {}
    total = len(tasks)
    done = 0
    for coro in asyncio.as_completed(tasks):
        idx, result = await coro
        results[idx] = result
        done += 1
        if on_progress is not None:
            on_progress(done, total)
    return [results[i] for i in range(total)]


# --------------------------------------------------------------------------- #
# Circuit-breaker introspection / control (public for UI service-health panel)
# --------------------------------------------------------------------------- #


def get_circuit_snapshot() -> dict[str, dict]:
    """Return shallow copy of all circuit states. Used by the UI service-health indicator."""
    return {k: dict(v) for k, v in _circuits.items()}


def reset_all_circuits() -> int:
    """Force-reset every breaker. Returns count reset. Used by the UI 'Reset service health' button."""
    count = 0
    for circuit in _circuits.values():
        if circuit["failures"] > 0:
            _record_success(circuit)
            count += 1
    return count
