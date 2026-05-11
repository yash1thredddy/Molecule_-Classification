# Molecule Classification

> **Author:** Yashwanth Reddy Dasari
> **Advisor:** Dr. Guido F. Pauli — University of Illinois at Chicago

A Streamlit web application that classifies small molecules using two
public cheminformatics services: **NPClassifier** (natural-product
biosynthetic pathway / superclass / class) and **ClassyFire** (rule-based
chemical taxonomy).

Inputs accepted: **SMILES**, **InChI**, or **InChIKey** — as a single
entry, or as a batch from a CSV / XLSX upload (up to 2,000 rows).

---

## How to cite

If you use this application or its results in academic work, please cite
**both** the underlying classification services and this implementation.

### This application
> Dasari, Y. R. *Molecule Classification — a unified front-end for
> NPClassifier and ClassyFire.* University of Illinois at Chicago, 2026.
> Advised by G. F. Pauli.

### NPClassifier
> Kim, H. W.; Wang, M.; Leber, C. A.; Nothias, L.-F.; Reher, R.;
> Kang, K. B.; van der Hooft, J. J. J.; Dorrestein, P. C.;
> Gerwick, W. H.; Cottrell, G. W. "NPClassifier: A Deep Neural
> Network-Based Structural Classification Tool for Natural Products."
> *J. Nat. Prod.* **2021**, *84* (11), 2795–2807.
> https://doi.org/10.1021/acs.jnatprod.1c00399

### ClassyFire
> Djoumbou Feunang, Y.; Eisner, R.; Knox, C.; Chepelev, L.;
> Hastings, J.; Owen, G.; Fahy, E.; Steinbeck, C.; Subramanian, S.;
> Bolton, E.; Greiner, R.; Wishart, D. S. "ClassyFire: automated
> chemical classification with a comprehensive, computable taxonomy."
> *J. Cheminform.* **2016**, *8*, 61.
> https://doi.org/10.1186/s13321-016-0174-y

### PubChem (used for InChIKey → SMILES resolution)
> Kim, S.; Chen, J.; Cheng, T.; Gindulyte, A.; He, J.; He, S.; Li, Q.;
> Shoemaker, B. A.; Thiessen, P. A.; Yu, B.; Zaslavsky, L.; Zhang, J.;
> Bolton, E. E. "PubChem 2023 update." *Nucleic Acids Res.* **2023**,
> *51* (D1), D1373–D1380.
> https://doi.org/10.1093/nar/gkac956

### RDKit (used for parsing, descriptor computation, and 2D rendering)
> Landrum, G. *RDKit: Open-source cheminformatics software.*
> https://www.rdkit.org

---

## What it does

- **NPClassifier** is queried with SMILES — returns biosynthetic
  *pathway*, *superclass*, and *class*.
- **ClassyFire** is queried with InChIKey — returns a hierarchical
  chemotype (*Kingdom → Superclass → Class → Subclass*) plus the
  molecule's *Direct Parent* and *Molecular Framework*.
- Results from both services are reconciled into a single per-molecule
  classification record.
- **Batch flow** auto-detects identifier columns in an uploaded
  CSV / XLSX, runs both classifiers concurrently with rate limiting and
  retry, and exports a downloadable CSV.

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. No API keys are required —
NPClassifier, ClassyFire, and PubChem all expose unauthenticated REST
endpoints.

## Deployment (Streamlit Community Cloud)

The repository is configured for direct deployment:

| File | Purpose |
|---|---|
| `requirements.txt` | Python dependencies. |
| `packages.txt` | Debian `apt` packages required by RDKit's drawing path (X11 + fontconfig). |
| `.streamlit/config.toml` | Light-theme lock and minimal-toolbar settings. |
| `app.py` | Streamlit entry point. |

Push to a GitHub repository and point Streamlit Community Cloud at
`app.py`.

## Architecture

Three intentionally-separated layers:

| Layer | Path | Responsibility |
|---|---|---|
| UI | `app.py` | Streamlit rendering, session state, async-to-sync bridge |
| Classifier client | `classifier/` | Async `httpx` client for NPClassifier + ClassyFire with circuit breaker and exponential-backoff retry |
| Parsing & properties | `utils/molecule_io.py`, `utils/properties.py`, `utils/image.py` | RDKit-backed input parsing, descriptor computation, 2D rendering |

The `classifier/` module has no project-internal imports — it can be
lifted into other Streamlit / FastAPI / Jupyter projects without
modification.

## Constraints

- **InChIKey is a one-way hash.** NPClassifier requires SMILES, so
  InChIKey-only inputs are resolved to SMILES via PubChem at runtime.
  Rows that PubChem cannot resolve receive ClassyFire output only.
- **NPClassifier and ClassyFire are public services** with their own
  fair-use limits. The client uses a circuit breaker and exponential
  backoff so a transient outage does not hang the UI.
- **Batch cap: 2,000 rows per upload.** Larger files should be split
  and run as multiple batches.
- **Classification results are produced by third-party services** and
  are not independently verified by this application. See the
  disclaimer in the [LICENSE](LICENSE) file.

---

## License

**Copyright © 2026 Yashwanth Reddy Dasari. All Rights Reserved.**

This is **proprietary research software** developed at the University of
Illinois at Chicago. The source code is made publicly viewable on this
repository solely for the purposes of academic evaluation, peer review,
and reproducibility of published research results.

**Public visibility of the source code does NOT grant a license to use,
copy, or modify it.**

Without prior written permission from the copyright holder, you may
**not**:

- Copy, fork, redistribute, sublicense, or sell the source code (in
  whole or in part).
- Modify, adapt, port, or create derivative works.
- Re-host, re-deploy, or mirror the application as a service.
- Use this software, its source code, or its output for any commercial
  purpose.
- Use this code or its output as training data for any machine-learning
  model, including large language models.

Citing this software in academic publications is permitted and
encouraged — see the [How to cite](#how-to-cite) section above.

The full proprietary license terms — including the warranty disclaimer
and the classification-accuracy disclaimer — are in the [LICENSE](LICENSE)
file at the root of this repository.

For permission requests, please contact the author through the
Department of Pharmaceutical Sciences, University of Illinois at
Chicago.

---

## Acknowledgments

This work was developed under the academic supervision of
**Dr. Guido F. Pauli** at the University of Illinois at Chicago.

It depends on three freely-available public cheminformatics resources,
whose maintainers are gratefully acknowledged:

- **NPClassifier** — Dorrestein Lab, Gerwick Lab, and the GNPS team.
- **ClassyFire** — Wishart Lab, University of Alberta.
- **PubChem** — National Center for Biotechnology Information (NCBI),
  U.S. National Library of Medicine.

It also depends on **RDKit**, the open-source cheminformatics toolkit
maintained by Greg Landrum and contributors.
