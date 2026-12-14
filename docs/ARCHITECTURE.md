# Architecture

RAG Reliability Lab is a local, retrieval-only Python application. Default BM25
uses the standard library for scoring. Semantic and hybrid retrieval use a
prepared local CPU model. All modes rank the same local fixtures.

## Source and data boundaries

- `src/rag_reliability_lab/` contains the application package.
- `data/` holds fictional JSON fixtures, separate from application code.
- `tests/` holds independent regression cases and deterministic fixture providers.
- `docs/` describes behavior, dataset assumptions and evaluation semantics.

`dataset.load_documents` serves retrieval without requiring gold fixtures;
`dataset.load_dataset` loads documents and queries for evaluation. Strict parsing
returns immutable values with owned tuples. The default directory is `./data`
relative to the working directory, not a package resource. Data loads explicitly.

## Preparation and retrieval

`runtime.RetrievalConfiguration` and `build_retriever` provide the shared selection
boundary. `retrieval.prepare_retriever` constructs one owned index for repeated
queries. `retrieve` validates a single query before preparation. All algorithms
return body-free document ID/title/rank/score dictionaries, up to k positive hits,
with document-ID ordering for exact ties. There is no automatic fallback.

BM25 tokenizes titles and bodies with shared ASCII tokenization and scores in
memory without model, cache, filesystem or network work. Semantic retrieval uses
`sentence_transformer_adapter.SentenceTransformerProvider` for the fixed MiniLM
model, CPU/float32, batch size 8, normalized 384-dimensional vectors and a
256-wordpiece sequence limit. It embeds title + two newlines + body, excluding
tags. Long inputs are truncated. The stdlib semantic index validates vectors and
ranks by cosine similarity. Optional ML imports/model loading occur only when
semantic or hybrid operation needs them. Package import, health and BM25
remain lightweight.

Hybrid prepares a BM25 index and a semantic index against one ordered corpus
snapshot. The retriever requests the first 20 positive hits from each index,
uses reciprocal rank to score their union, and shapes the top k results through
the same result contract. Evaluation reuses both indexes across all queries.
The semantic component retains the same model and cache identity.

`model_preparation.prepare_model` is the explicit pinned download workflow. It
stages selected safetensors/tokenizer/config files and publishes a directory with
`rag-lab-model.json`. Runtime validates inventory and hashes offline before
provider construction; it cannot prepare, download or repair weights. Settings
reject arbitrary models, revisions, backends, prompts and remote-code execution.

## Cache, evaluation and reporting

`vector_cache.DocumentVectorCache` is used only for an explicit cache directory.
It stores document vectors and identity metadata, never query vectors. Identity
covers ordered IDs, exact embedding text, fixed settings and actual provider,
adapter/runtime provenance. Warm entries skip document encoding; queries still
encode. Readable invalid entries are misses; permission/write failures are errors.
Writes use a temporary sibling and replacement. Location checks reject links and
overlap with protected fixtures or the model directory. Removing a cache while
callers are stopped reclaims its entries; the next opted-in operation rebuilds it.

`evaluation.evaluate` validates the full batch before resources, builds one index
and reuses it for all ordered queries. Pure metrics compare ranked IDs against
independent gold labels and macro-average all queries, including no-hit rows.
Expected failures abort without a partial report. Evaluation captures owned
metadata from the actual index; reporting does not inspect ambient runtimes.

`reporting.serialize_report` preserves the query and metric fields across
schemas 1 (BM25), 2 (semantic), and 3 (hybrid). Semantic reports record cosine
parameters, corpus fingerprint, and embedding provenance. Hybrid reports record
fusion and component parameters alongside the corpus and model metadata. Test
providers identify themselves as `test-fixture`. All schemas use sorted JSON
keys, finite unrounded numbers, and a final newline. Real-model floats may vary
across runtimes and hardware.
See [metric definitions](METRICS.md) for interpretation and schema details.

## Interfaces and side effects

CLI and FastAPI use the same services. CLI status codes are 0 success, 1 operation
failure and 2 usage error, with JSON stdout separate from progress/errors.
CLI output routing stays at the command boundary; providers and model preparation
do not replace process-wide streams, so concurrent HTTP calls preserve logging.
Both HTTP operations share one safe error mapping, with unexpected failure
categories logged without exception text or request data.
`evaluate --output` writes a report; `--overwrite` cannot authorize replacing
fixtures or configured model/cache resources. Semantic cache writes and explicit
model preparation are separate opted-in effects.

`api.create_app` captures server-owned data/model/cache configuration once without
reading fixtures or loading models. Health is liveness only. Request bodies may
select algorithms but cannot supply paths, preparation, model IDs or cache
controls. Models are reused within a batch, without a persistent cross-request
singleton. Safe payload/resource/internal errors map to 422/503/500; see
[API.md](API.md) for configuration and loopback hosting.

Dependencies flow from adapters toward core services. Core code does not import
CLI/HTTP adapters, mutate fixtures, require credentials or provision cloud
resources. Importing `rag_reliability_lab` exposes version metadata only, without
loading data/models, writing files, contacting a network or starting a server.
Regression import cases disable bytecode writes to isolate application effects.
