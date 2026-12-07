# Local HTTP API

The API exposes retrieval and evaluation over fictional local fixtures. It does
not generate answers, require credentials, or create cloud resources. Install
dependencies using the included lockfile and launch it on the loopback interface:

```bash
uv run --locked uvicorn rag_reliability_lab.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for generated input documentation. Do not bind
this development API to a public interface. No permissive CORS policy is added.

- `GET /health` returns `{"status":"ok"}` without reading fixtures. This is
  process liveness; it does not certify dataset readiness.
- `POST /retrieve` accepts `{"query":"backup retention","k":5}` and returns the
  same array of document_id/title/rank/score objects as CLI retrieval. No-match
  queries return `[]`; full document bodies are omitted.
- `POST /evaluate` accepts `{"k":5}` and returns the same algorithm-specific
  JSON text as CLI evaluation, documented in `reporting.py`. `{}` uses k=5.

Both POST routes require a JSON object. k defaults to 5 and must be an integer
from 1 through 20; booleans, strings, and floats are rejected. Queries must be
nonblank strings with at most 500 supplied characters before whitespace stripping.
Both routes accept `"algorithm":"bm25"` (the default) or `"algorithm":"semantic"`.
Other values and non-string algorithm values are rejected. BM25 evaluation uses
schema 1; semantic evaluation uses schema 2 with captured embedding provenance.
Extra fields are rejected. The data directory is server configuration only:
`create_app(data_dir=Path(...))` selects it, otherwise `./data` is anchored to the
server's working directory when the app is created. Payloads cannot select paths,
model IDs/revisions, download instructions, or cache controls.

To enable semantic requests in the normal Uvicorn app, install the optional
semantic dependencies and explicitly prepare the pinned local model as described
in the [README](../README.md). Set `RAG_LAB_MODEL_DIR` to that prepared directory
before starting the server. Optionally set `RAG_LAB_CACHE_DIR` to a separate
document-vector cache directory; without it, no vector cache is used or written.
Both variables are read once during app construction; relative paths are anchored
to the server's working directory then. An empty path or cache without a model
directory is a configuration error. Restart the server to change these settings.
The existing container default remains the lightweight BM25 path.
The optional semantic Docker workflow in the README serves the same endpoints
at `http://127.0.0.1:8001`, with its model mounted read-only and document vectors
in a separate writable volume. Compose completes the separate model preparation service before starting the API.

For example, in Bash after installing dependencies and preparing the model:

```bash
export RAG_LAB_MODEL_DIR=.rag-models/minilm
export RAG_LAB_CACHE_DIR=.rag-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --locked --extra semantic uvicorn rag_reliability_lab.api:app --host 127.0.0.1 --port 8000
```

In PowerShell set `$env:RAG_LAB_MODEL_DIR = ".rag-models/minilm"` and optionally
`$env:RAG_LAB_CACHE_DIR = ".rag-cache"`, with the offline variables described in
the README. Omit the cache variable to disable caching. In `/docs`, try
`{"query":"backup retention","k":5,"algorithm":"semantic"}` or
`{"k":5,"algorithm":"semantic"}`. No algorithm field means BM25 even when
semantic is enabled. A prepared directory and optional dependencies are required
for semantic; health does not check either. There is no fallback on failure.

Python callers may supply
`create_app(data_dir=Path(...), semantic_configuration=RetrievalConfiguration(algorithm="semantic", model_dir=Path(...), cache_dir=Path(...)))`,
using `RetrievalConfiguration` from `rag_reliability_lab.runtime`; this explicit
configuration takes precedence over environment settings. `provider_factory` is
an explicit Python injection seam for local providers and test fixtures, never
a request field. Models load only when semantic requests need them. Each
evaluation reuses one provider/index across its queries; health and BM25 requests
do no model or optional-dependency work. API requests never prepare or download
weights. Configured caching stores document vectors, never query vectors, and
protects fixture/model directories from cache writes.

Invalid payloads/core input failures return 422; unavailable or invalid fixtures
return 503; disabled or unavailable semantic retrieval also returns 503.
Serialization and unexpected internal failures return 500. Error bodies omit internal paths,
input contents, and tracebacks. There are no data write endpoints or export route.
Fixture reads and evaluation occur only on explicit requests, not on import.

Local v0.2.0 checks cover CLI/API parity, health and documentation routes,
strict request validation, safe errors, and repeatable evaluation contracts,
including real-model semantic ranking and metric parity in Docker.
