# RAG Retrieval Engineering Lab

A reproducible, local-first engineering laboratory for **retrieval-augmented generation (RAG)**. The repository documents experiments with document preparation, retrieval quality, ranking, access-control simulations, evidence selection, and end-to-end answer generation.

> **Scope:** Educational and portfolio project using synthetic corporate-style documents. Not a production-ready authorization or factuality system.

## Architecture

```text
Synthetic documents + metadata
        |
        v
Document preparation / chunking
        |
        v
multilingual-e5-small embeddings (384 dimensions)
        |
        v
FAISS exact vector search (ACL/version filtered scope)
        |
        v
Multilingual Cross-Encoder reranking
        |
        v
Context selection + Parent-Child expansion
        |
        v
Qwen 2.5 3B via local Ollama (optional)
        |
        v
Answer / abstention + source references + timing metrics
```

The FAISS persistence demonstration stores vectors and an index locally. Authorized retrieval uses scoped sub-indexes in this laboratory; the ACL and user identity are **simulated**, not connected to a real identity provider.

## What is included

| Area | Experiments / implementation |
| --- | --- |
| Preparation | Paragraph, sentence, recursive and semantic chunking; content hashing; incremental sync; metadata and version filters |
| Retrieval | Dense E5 embeddings, BM25, hybrid search, reciprocal rank fusion (RRF), Top-K analysis |
| Ranking & context | Multilingual Cross-Encoder, Parent-Child expansion, context policies (`top1`, `top3`, `adaptive`) |
| Embedding analysis | Model comparison, similarity normalization, PCA, Matryoshka dimensionality |
| Application | FAISS persistence, optional Ollama generation, citations and abstention experiments |
| Evaluation | Synthetic benchmarks, regression tests, retrieval metrics, answer audits and timing diagnostics |

Detailed notes in Portuguese are available in the `README_*.md` files. See `PROJECT_OVERVIEW.md` and `README_FECHAMENTO_RAG.md` for the project summary and closing methodology.

## Requirements

- Python 3.12 (used in the development environment)
- Windows PowerShell or another Python-compatible shell
- Local disk space for Hugging Face models; internet access for their initial download
- **Optional:** [Ollama](https://ollama.com/download) for end-to-end generation with `qwen2.5:3b`

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For local generation, install Ollama separately and download the model:

```powershell
ollama pull qwen2.5:3b
ollama list
```

The Python project uses `sentence-transformers`, NumPy, pytest, `rank-bm25`, and `faiss-cpu`. Ollama is not a Python package requirement.

## Quick start

All commands below run from the repository root.

### Run the test suite

```powershell
python -m pytest -q
```

The complete local suite passed **90 tests** on November 27, 2026. This is a development test count, not a production reliability measure.

### Build / validate the FAISS experiment

```powershell
python -m src.faiss_index_experiment --rebuild
python -m src.faiss_index_experiment
```

### Inspect retrieved evidence without a generative model

```powershell
python -m src.rag_end_to_end --demo-question Q01
python -m src.rag_end_to_end --demo-question Q32
```

### Generate an answer with Ollama

```powershell
python -m src.rag_end_to_end --demo-question Q01 --generator ollama
python -m src.rag_end_to_end --demo-question Q32 --generator ollama
```

Compare context-selection policies:

```powershell
python -m src.rag_end_to_end --demo-question Q01 --generator ollama --context-policy top3
```

### End-to-end evaluation

```powershell
python -m src.evaluate_rag_end_to_end --generator extractive
python -m src.evaluate_rag_end_to_end --generator ollama --policies top1 top3 adaptive
```

Evaluation outputs are written under `experiments/`; rerunning an experiment may overwrite its CSVs.

## Selected findings

On the **synthetic V3 benchmark**, using the 384-dimensional E5 Small model for vector retrieval without reranking:

| Metric | Result |
| --- | ---: |
| Hit@1 | 0.767 |
| AllEvidence@3 | 0.867 |
| AllEvidence@10 | 1.000 |
| MRR@10 | 0.863 |

The FAISS `IndexFlatIP` implementation reproduced the NumPy Top-10 rankings across **34/34 queries**, while retaining the same retrieval metrics. This is a correctness observation on a very small index, **not** a speed advantage claim.

In a later **12-question synthetic end-to-end evaluation** (8 answerable, 4 unanswerable), all three context policies delivered the expected evidence for 8/8 answerable questions. The generation pipeline initially accepted only 2/8 (`top1`), 4/8 (`top3`), and 2/8 (`adaptive`) answerable questions because citation validation rejected many answers. All 4/4 unanswerable questions were rejected under each policy in the recorded run. A subsequent manual review found the raw answers aligned with the supplied contexts, showing the distinction between **answer quality** and **output/citation validation**. These results should not be extrapolated beyond this limited synthetic benchmark.

See the evaluation CSVs, `README_AVALIACAO_FINAL.md`, and the closing documentation for experimental methods and caveats.

## Repository layout

```text
data/          Synthetic corpora, access/version policies and benchmark questions
src/           Chunking, retrieval, evaluation, FAISS and RAG implementation
tests/         Automated tests
experiments/   Experimental CSV outputs
README_*.md    Per-experiment technical notes (Portuguese)
```

## Known limitations

- The documents and benchmark questions are **synthetic** and share a development history. This is not an independent production dataset.
- Access-control policies, identity and version scoping are **simulated**. The code is not a substitute for authenticated server-side authorization.
- Cross-Encoder scores measure relevance, not proof of sufficient evidence; thresholds tested on very small samples are exploratory.
- Citation validity and text matching do not establish full factual correctness or entailment. Automatic citation insertion is restricted and must not be interpreted as full verification.
- `top1` may omit information required for multi-document questions; larger contexts may introduce distracting material.
- Local generation speed depends on hardware, model loading, and prompt length.
- Persisted indices and model binaries are generated/downloaded locally and are excluded from version control.

## Reproducibility note

Results were collected on a local Windows development environment using Python 3.12 and Ollama with `qwen2.5:3b`. Metrics are illustrative and may vary with model versions, platform and evaluation settings. See `requirements.txt` for Python dependencies.

## Status

**Laboratory scope completed (November 2026).** Follow-up work toward production would include identity-provider integration, scalable authorized indexing, independent labeled datasets, stronger evidence verification, and deployment observability.
