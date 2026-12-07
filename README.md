# RAG Reliability Lab

[![CI](https://github.com/kelly-fleming/rag-reliability-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kelly-fleming/rag-reliability-lab/actions/workflows/ci.yml)

Release: **0.2.0 - 2026-12-07**.
See [release notes](CHANGELOG.md).

RAG Reliability Lab is a local, retrieval-only lab for experimenting with BM25
and independent relevance judgments. It ranks documents; it does not generate
answers or measure answer grounding. No LLM, embeddings, cloud resources, or
credentials are required to use the installed application.

Implemented source includes strict fixture loading, shared ASCII tokenization,
BM25 ranking, Precision@K/Recall@K/MRR@K evaluation, a CLI, a local FastAPI API,
and algorithm-specific JSON reports. Optional local semantic retrieval uses a
pinned CPU embedding model, explicit preparation, offline inference, and opt-in
document-vector caching. Semantic CLI/API evaluation reports capture model and
runtime provenance in schema 2; default BM25 retains schema 1.

Local Docker verification covers the test suite, lint, formatting, package
builds, BM25 CLI/API behavior, and real-model semantic retrieval/evaluation with
cache and interface parity. No real-world benchmark quality or throughput
claim is made.

## Docker quickstart

From the repository root, with Docker Desktop running:

```bash
docker compose up --build -d --wait
docker compose exec api rag-lab retrieve --query "backup retention" --k 5
docker compose exec api rag-lab evaluate --k 5
docker compose --profile tools build test
docker compose run --rm test
docker compose run --rm test ruff check .
docker compose run --rm test ruff format --check .
python tests/docker_smoke.py
docker compose down
```

The API documentation is at `http://127.0.0.1:8000/docs`. Compose publishes only
to host loopback; Uvicorn listens on all interfaces inside its container so Docker
can forward requests. The runtime uses an unprivileged user and a read-only
filesystem, with the fictional fixtures included in the image. Rebuild after
source changes. Dependencies install during image build, with no install at
startup. CLI report export needs an explicitly writable destination, for example
an operator-mounted reports directory with permissions for UID 10001.

### Optional semantic Docker workflow

The `semantic` profile adds the CPU dependencies without enlarging the default
BM25 image. One explicit setup command prepares or validates the pinned model
and starts the API only after preparation succeeds:

```bash
docker compose --profile semantic up --build -d --wait semantic-api
docker compose exec semantic-api rag-lab retrieve --algorithm semantic --model-dir /models/minilm --query "backup retention" --k 5
docker compose exec semantic-api rag-lab evaluate --algorithm semantic --model-dir /models/minilm --cache-dir /cache/vectors --k 5
python tests/docker_semantic_smoke.py
```

Open `http://127.0.0.1:8001/docs` and select `"algorithm":"semantic"` in a
retrieve/evaluate request. BM25 remains the default on both servers. Only the
preparation service enables downloads; HTTP requests stay offline. The semantic
API runs with offline settings, read-only model storage, an explicit writable document-vector cache,
a read-only root filesystem, and an unprivileged user. OpenMP, MKL and OpenBLAS
thread counts are set to two for this local demonstration. The `semantic-models`
and `semantic-cache` named volumes survive container replacement and ordinary
`docker compose --profile semantic down`; no model weights enter the image.
The optional ML packages require substantially more disk than the base image.

## Quickstart

Use Python 3.12 and uv. Run commands from this repository's root: fixtures default
to `./data`, not an installed package resource. Dependency installation requires
access to the package distributions; application retrieval/evaluation is local.

The resolver-generated `uv.lock` is included. For changed package/dependency
metadata, first follow the lock generation/review procedure in
[validation](docs/VALIDATION.md). Install the locked base dependencies:

```bash
uv python install 3.12
uv sync --locked
uv run --locked rag-lab retrieve --query "backup retention" --k 5
uv run --locked rag-lab evaluate --k 5
```

Retrieval prints a JSON array of document IDs, titles, ranks, and finite scores.
No-match queries return `[]`. Evaluation prints the schema-1 report containing
each query's gold IDs, ranked results, metrics, macro averages, and BM25 defaults.
Both commands accept `--data-dir PATH` and k in 1..20. No files are written by
default. To explicitly export a local evaluation artifact:

```bash
uv run --locked rag-lab evaluate --k 5 --output reports/evaluation.json
```

Existing output is refused unless `--overwrite` is supplied; fixture destinations
are protected. Configured model/cache resources are also protected, even with
`--overwrite`. JSON goes to stdout and progress/errors to stderr. Exit codes are
0 for success, 1 for operation failure and 2 for usage errors.

## Optional CPU dependencies

The optional `semantic` extra supplies the local CPU embedding adapter:

```bash
uv sync --locked --extra semantic
```

The uv configuration selects PyTorch's CPU wheel index for this extra. The base
installation and Docker quickstart use BM25 without these optional packages.
Model weights are separate from the larger optional PyTorch, NumPy, and Sentence
Transformers dependency footprint. No measured download-size or RAM budget is
promised. Install dependencies before offline use; encoding uses local files and
does not download models. The adapter fixes CPU/float32 inference, batches of 8,
normalized 384-dimensional vectors, and a 256-wordpiece sequence limit. See the
[Sentence Transformers API](https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html)
for the underlying library interface.

## Prepare and use the local semantic model

After installing the semantic extra, explicitly download the fixed
[all-MiniLM-L6-v2 model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`:

```bash
uv run --locked --extra semantic rag-lab prepare-model --model-dir .rag-models/minilm
```

Preparation is the model download operation. It writes selected configuration,
tokenizer and safetensors files plus `rag-lab-model.json` with file hashes, using
staging before publishing the directory. Repeating preparation validates an
existing directory; it does not repair or replace a damaged one. To prepare
again, choose a fresh directory. Query/evaluation never prepare or download
weights, silently switch models, or fall back to BM25.

After dependency installation and preparation, run locally with offline settings:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --locked --extra semantic rag-lab retrieve --algorithm semantic --model-dir .rag-models/minilm --query "backup retention" --k 5
uv run --locked --extra semantic rag-lab evaluate --algorithm semantic --model-dir .rag-models/minilm --data-dir data --k 5 --output reports/semantic.json
```

In PowerShell use `$env:HF_HUB_OFFLINE = "1"` and
`$env:TRANSFORMERS_OFFLINE = "1"` instead of `export`. Semantic requests require
`--model-dir`; `--model-dir` and `--cache-dir` are rejected on BM25. Document text
is exactly title, two newlines and body; tags are excluded. Text beyond the
256-wordpiece sequence limit is truncated, so later evidence can be lost.
Only positive cosine matches are returned, with document-ID ordering for ties.

Caching is opt-in: append `--cache-dir .rag-cache` to a semantic command to cache
document vectors. A warm cache avoids document encoding, but still needs valid
model files, installed semantic dependencies and query encoding. Query vectors
are never cached. Cache identity includes ordered document IDs/exact text,
model/settings, adapter and runtime versions; changed inputs produce a new entry.
Malformed readable entries are recomputed; read/write permission failures abort.
Keep cache and model directories separate from fixtures and each other, without
symbolic links or junctions. Stop callers before deleting `.rag-cache` to reclaim
space; it is recreated on the next opted-in call. Model/cache directories and
generated reports are ignored artifacts and must stay out of commits.

To compare the algorithms, use two independent commands with identical data/k:

```bash
uv run --locked rag-lab evaluate --algorithm bm25 --data-dir data --k 5 --output reports/bm25.json
uv run --locked --extra semantic rag-lab evaluate --algorithm semantic --model-dir .rag-models/minilm --data-dir data --k 5 --output reports/semantic-comparison.json
```

Compare macro metrics and per-query rankings after reviewing relevance labels;
raw BM25 and cosine scores have different scales. Schema 1 contains BM25
parameters; schema 2 adds the ordered corpus fingerprint and actual embedding
provenance, including `provider_kind` to identify test fixtures. Reports omit
paths, timestamps, query vectors and cache-hit state. Real-model floating-point
results may differ across runtimes/hardware; no cross-machine byte identity or
real-world quality is implied. See [metrics](docs/METRICS.md).

## Local API

```bash
uv run --locked uvicorn rag_reliability_lab.api:app --host 127.0.0.1 --port 8000
```

Keep the server bound to loopback. Open `http://127.0.0.1:8000/docs` to try
`POST /retrieve` with `{"query":"backup retention","k":5}` and `POST /evaluate`
with `{"k":5}`. `GET /health` reports process liveness without loading data.
The API uses the same core services as the CLI; see [API details](docs/API.md)
for strict payload rules, safe errors, and server-controlled dataset paths.

For semantic API requests on the host Python environment, prepare the model and
set `RAG_LAB_MODEL_DIR=.rag-models/minilm` before launching Uvicorn. Optionally set
`RAG_LAB_CACHE_DIR=.rag-cache`. Send `"algorithm":"semantic"` in either POST
payload. Configuration is captured at startup; health and BM25 do not load a
model. Requests cannot choose paths, model revisions, downloads or cache controls.
The Docker quickstart remains the lightweight BM25 demonstration.

## Data and interpretation

The dataset contains fourteen wholly fictional cloud operations documents and
twelve independently authored questions, including multi-document gold sets and
intentional distractors. No live customer data, provider accounts, or secrets
are included. Gold judgments require operator review before publishing scores.

Read the [dataset and relevance rationales](docs/DATASET.md),
[metric definitions and limitations](docs/METRICS.md), and
[architecture](docs/ARCHITECTURE.md).
Retrieval relevance does not establish factual correctness, safe operational
guidance, or the quality of a generated answer. BM25 and cosine scores are ranking signals,
not probabilities or confidence estimates.

## Validation

After installation, run:

```bash
uv run --locked python -c "import rag_reliability_lab"
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

The local v0.2.0 checks include Docker CLI/API verification. Follow the
[validation guide](docs/VALIDATION.md) to reproduce the checks. For dataset
comparisons, run evaluation and review the gold labels; report observed results
with the evaluated version and configuration.
The validation guide includes lock generation/review, clean base/extra installs,
package builds, container restart checks and an optional real-model offline
procedure. This local lab provides no production-readiness assurance.
