# Nobs Classification

Streamlit app that classifies molecules using ClassyFire (chemical taxonomy) and
NPClassifier (natural-product pathway/superclass/class).

Accepts:
- **Single input:** SMILES, InChI, or InChIKey
- **Batch upload:** CSV / XLSX with a column of any of the above

## Status

Initial scaffolding. UI and feature scope are being defined in a follow-up
session inside this directory.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Layout

- `app.py` — Streamlit entry point.
- `classifier/` — ClassyFire + NPClassifier async client (salvaged from Impulator,
  decoupled from its metrics module).
- `utils/molecule_io.py` — SMILES / InChI / InChIKey parsing and CSV/XLSX loading.

## Notes

- **InChIKey-only inputs** cannot be reversed to SMILES locally — NPClassifier is
  skipped for those rows; ClassyFire still runs.
- ClassyFire and NPClassifier are public services with their own rate limits. The
  client uses a circuit breaker + exponential-backoff retry so a transient outage
  doesn't hang the UI.
