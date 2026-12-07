# Changelog

## 0.2.0 - 2026-12-07

### Added

- Optional local semantic retrieval using the pinned MiniLM CPU adapter, explicit
  model preparation, offline inference and opt-in document-vector caching.
- Shared algorithm selection for CLI and server-configured API retrieval and
  evaluation, with schema-2 semantic reports recording captured model/runtime
  provenance. Default BM25 and schema-1 reporting remain available.
- Deterministic fake-provider regression coverage and offline CI test settings.
- Host and optional Docker CPU semantic demonstration procedures, separate BM25/semantic comparison
  commands, cache lifecycle and server-owned API model/cache configuration.
- Reproducible local Docker checks for the base application and real CPU model, including
  uncached/cold/warm report parity and shared CLI/API behavior.
- One-command semantic Docker setup gated on successful model preparation,
  shared API error handling, and stream-safe local embedding operations.

### Limitations

- Retrieval only: no answer generation or answer-grounding evaluation. Cosine
  scores rank documents and are not calibrated confidence values.
- Synthetic fixtures and authored labels do not establish real-world quality,
  security or production readiness. Real-model floats may vary across runtimes
  and hardware; input truncation and optional ML dependencies add tradeoffs.
- Model preparation is explicit network work; runtime requests use local files.
  The default Docker demonstration remains BM25 and the API is for loopback use.

## 0.1.0 - 2026-10-28

### Added

- Fourteen wholly fictional cloud operations documents and twelve independently
  authored relevance queries, including multi-document gold judgments.
- Strict UTF-8 fixture loading and immutable core values.
- Shared ASCII tokenization and deterministic BM25 with positive matches and
  document-ID tie ordering.
- Precision@K, Recall@K, and MRR@K with gold-only relevance and macro averages
  across all queries, including no-hit cases.
- Local retrieval/evaluation CLI, explicit optional JSON report export, and a
  loopback FastAPI API using the same core services.
- Deterministic schema-1 JSON evaluation reports with finite numeric output.
- Verified unit, negative-input, reproducibility, and interface-parity tests,
  with locked dependencies and passing lint and formatting checks.
- Dataset rationales, metric definitions, architecture, contribution guidance,
  and private security-reporting guidance.
- Resolver-generated dependency lockfile and Docker build, test, and local API
  services; local suite and runtime verification completed on 2026-10-28.

### Limitations

- Retrieval only: no LLM answer generation, embeddings, live cloud integrations,
  or cloud resources are provisioned by the application.
- Small synthetic corpus with authored binary relevance labels. No real-world
  quality or security assurance is implied.
- ASCII token extraction is deliberately limited and is not multilingual word
  segmentation. BM25 scores are ranking signals, not calibrated confidence.
- No quality claims or benchmark metric values may
  be made without executed tests/evaluation and relevance review.
- The API is experimental and intended for loopback use, not production hosting.

