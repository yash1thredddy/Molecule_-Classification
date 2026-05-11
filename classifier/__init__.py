"""Chemical classification (ClassyFire + NPClassifier) — salvaged from Impulator."""

from classifier.chemical_classifier import (
    CLASSIFIER_CONCURRENCY,
    HTTPX_MAX_CONNECTIONS,
    ServiceSel,
    classify_compound_type,
    classify_many,
    create_classifier_client,
    extract_classyfire_fields,
    get_circuit_snapshot,
    get_classification_summary,
    get_classyfire_classification,
    get_complete_classification,
    get_npclassifier_classification,
    reset_all_circuits,
)

__all__ = [
    "CLASSIFIER_CONCURRENCY",
    "HTTPX_MAX_CONNECTIONS",
    "ServiceSel",
    "classify_compound_type",
    "classify_many",
    "create_classifier_client",
    "extract_classyfire_fields",
    "get_circuit_snapshot",
    "get_classification_summary",
    "get_classyfire_classification",
    "get_complete_classification",
    "get_npclassifier_classification",
    "reset_all_circuits",
]
