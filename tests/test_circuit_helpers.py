import pytest

import classifier.chemical_classifier as cc
from classifier.chemical_classifier import (
    _get_circuit,
    _record_failure,
    get_circuit_snapshot,
    reset_all_circuits,
)


@pytest.fixture(autouse=True)
def isolate_circuits():
    """Snapshot and restore the module-level _circuits dict around each test.

    Without this, tests that mutate _circuits (clear, add entries, push failures)
    leak state into other tests. The module pre-seeds _circuits["npclassifier"]
    with threshold=5 at import; clearing it without restoring shifts the threshold
    to _make_circuit()'s default 3 for the rest of the session.
    """
    saved = {k: dict(v) for k, v in cc._circuits.items()}
    cc._circuits.clear()
    yield
    cc._circuits.clear()
    cc._circuits.update(saved)


def test_snapshot_and_reset():
    c = _get_circuit("test_endpoint")
    _record_failure(c)
    _record_failure(c)
    snap = get_circuit_snapshot()
    assert snap["test_endpoint"]["failures"] == 2
    n = reset_all_circuits()
    assert n == 1
    assert get_circuit_snapshot()["test_endpoint"]["failures"] == 0
