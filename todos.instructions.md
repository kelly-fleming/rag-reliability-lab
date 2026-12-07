# RAG Reliability Lab v0.2.0 — local semantic retrieval task instructions

Status: PLANNED. These are instructions for incremental implementation on branch `v0.2.0`, not claims that features or tests already exist.
Source: October 28 release roadmap, adapted to the current v0.1.0 repository. Implement one numbered task at a time. Keep a single blank line between task blocks; don't edit unrelated files or weaken existing safety assertions.
Constraints: Python 3.12+, uv/uv.lock, FastAPI, pytest and Ruff. No required external API, cloud service, network access, user credentials, model download, production hosting, or benchmark claim. Preserve existing BM25 results and v0.1 JSON formats by default. CI must continue to pass without an embedding model or network access beyond dependency installation.
Working agreement: coding agents may author code/tests/docs and mark a task IMPLEMENTED_UNVERIFIED, never claim execution unless actual tool results prove it. Only the operator approves scope, runs independent verification, merges, creates tags/releases, and changes security settings.

TASK 001 | Freeze v0.2.0 contracts
Status: IN_PROGRESS
Depends on: None
Files: docs/V0.2.0_PLAN.md; docs/ARCHITECTURE.md
Implementation: Document the v0.2.0 semantic retriever architecture and exact API boundary. Define embedding provider protocol encode(texts)->vectors, stable model identity including local revision, vector dimension and content hash, deterministic fake provider for tests, cosine ranking semantics, explicit optional local model adapter, and unchanged BM25 default. Distinguish semantic retrieval from grounding, hybrid search, or answer generation.
Tests: Update/add static link and safety tests only if needed; do not require a real model download in CI.
Acceptance: The new path and how to run it offline are unambiguous, and all v0.1 functionality remains supported.

TASK 002 | Build embedding provider contracts and fakes
Status: IMPLEMENTED_UNVERIFIED (branch CI passed; final human review pending)
Depends on: 001
Files: src/rag_reliability_lab/embeddings.py; tests/test_embeddings.py
Implementation: Add typed embedding provider interface; deterministic small fake adapter for tests; validate iterable inputs, nonempty finite numeric vectors, stable dimension, rejection of booleans/NaN/Inf and empty/invalid model identity. No side effects during imports. Errors must not leak input text or local paths.
Tests: Positive vectors, dimension mismatch, malformed input, nonfinite vectors, deterministic repeatability, no network assumptions.
Acceptance: All tests run without a model or remote service.

TASK 003 | Pure cosine vector index
Status: IMPLEMENTED_UNVERIFIED (branch CI passed; final human review pending)
Depends on: 002
Files: src/rag_reliability_lab/semantic.py; tests/test_semantic.py
Implementation: Add cosine similarity with safe nonzero norm checks and deterministic document-ID tie breaking. Exclude or explicitly document zero similarities consistently; do not fabricate positive semantic matches. Reject duplicate corpus IDs, mismatched dimensions, zero vectors, nonfinite scores, and invalid input lengths. Keep the existing BM25 implementation unchanged.
Tests: Hand-derived known small vectors, ties, zero norms, mixed dimensions, invalid scores, order stability and corpus immutability.
Acceptance: Pure local retrieval produces finite ranked results and documented deterministic behavior.

TASK 004 | Content-addressed vector cache
Status: TODO
Depends on: 002,003
Files: src/rag_reliability_lab/vector_cache.py; tests/test_vector_cache.py; .gitignore
Implementation: Implement optional local JSON cache with schema version, deterministic keys covering exact text/title, corpus IDs and order, provider name/revision/dimensions, and encoder settings. Verify cache metadata and every vector before reusing. Use atomic writes with restrictive permissions where feasible, refuse unsafe file destinations and symlinks, never use pickle, never embed secrets or personally identifying metadata.
Tests: Cache hit and miss with call counters, content changes, model revisions, corruption, truncated files, dimension mismatch, symlink avoidance, no silent stale reuse.
Acceptance: A corrupted or stale cache is safely rejected/rebuilt or fails explicitly; no undeclared network activity.

TASK 005 | Optional local embedding-model adapter
Status: TODO
Depends on: 002
Files: src/rag_reliability_lab/local_model.py; pyproject.toml; uv.lock; docs/V0.2.0_PLAN.md
Implementation: Support an explicitly opt-in local model installed or provided by the user, with local-files-only resolution and visible provenance (model name, revision/file hash, dimension). Make any third-party model library optional; never auto-download weights, call hosted inference, or require large model artifacts in CI. Prefer an adapter that accepts an already constructed local encoder without import-time downloads. Coordinate dependency/lockfile changes with the real uv resolver.
Tests: Fake injected encoder, absent optional package, missing local model, invalid model output; no actual model weights in tests.
Acceptance: The standard installation and CI still run model-free; local model usage has clear deliberate setup steps.

TASK 006 | Shared retriever strategy boundary
Status: IN_PROGRESS (standalone semantic_retrieve implemented; shared strategy integration pending)
Depends on: 003,004,005
Files: src/rag_reliability_lab/retrieval.py; tests/test_retrieval.py; tests/test_semantic_integration.py
Implementation: Add an explicitly selected semantic retrieval strategy through an injected provider/index, preserving original retrieve(corpus, query, k) BM25 default and RetrievalResult fields. Reuse existing 500-character input and k=1..20 limits. Do not return raw document bodies or vectors in result objects.
Tests: Existing BM25 output stays byte/semantics compatible, fake semantic ranking, invalid strategy/encoder failures, nohit rules, parity across repeated calls.
Acceptance: BM25 callers are unchanged; semantic retrieval works without a real downloaded model.

TASK 007 | Batch comparison on unchanged gold labels
Status: TODO
Depends on: 006
Files: src/rag_reliability_lab/evaluation.py; src/rag_reliability_lab/reporting.py; tests/test_evaluation.py; tests/test_semantic_evaluation.py
Implementation: Evaluate semantic retrieval against the same existing 12 authored gold queries, reusing Precision@K, Recall@K and MRR@K. Include strategy/model provenance in a v0.2 report or optional extension, while retaining v0.1 BM25 JSON/report compatibility. Never change relevance judgments to favor a retriever.
Tests: Exact per-query metrics on small fake vectors, zero-hit inclusion in macro means, metadata checks, reproducible report bytes, no invented metrics.
Acceptance: BM25 and semantic results can be generated separately on identical fixed input.

TASK 008 | CLI opt-in semantic operations
Status: TODO
Depends on: 006,007
Files: src/rag_reliability_lab/cli.py; tests/test_cli_semantic.py
Implementation: Add clearly opt-in semantic strategy for retrieve/evaluate; require a controlled local model directory or explicitly supported fake/test provider. Keep defaults and existing CLI options, safe output paths, and stable exit codes unchanged. Do not silently download weights or fall back to fake embeddings in user-facing quality measurements.
Tests: Usage errors, invalid model path, local-only selection, JSON result schema, compatibility of existing CLI tests.
Acceptance: README-ready commands demonstrate real opt-in semantic retrieval without cloud dependencies.

TASK 009 | FastAPI semantic parity without arbitrary file access
Status: TODO
Depends on: 006,007
Files: src/rag_reliability_lab/api.py; tests/test_api_semantic.py
Implementation: Use injected server-controlled retriever/model settings, not a caller-supplied filesystem path or model URL. Keep bind-to-loopback security guidance and unchanged BM25 routes/contracts. Ensure safe errors hide filesystem paths, report data and input vectors. Avoid loading model weights on import.
Tests: Local fake provider, CLI/API output parity, strict request validation and rejected hostile paths, no model availability, no network activity.
Acceptance: API defaults to safe existing behavior and optionally supports configured local semantic retrieval.

TASK 010 | Documentation, provenance and threat model
Status: TODO
Depends on: 001-009
Files: README.md; docs/ARCHITECTURE.md; docs/METRICS.md; docs/VALIDATION.md; docs/API.md; docs/DATASET.md; SECURITY.md; CHANGELOG.md
Implementation: Document precise local model installation/selection, cache behavior, provenance, offline CI fake provider, and side-by-side evaluation commands. Show a small truthful example using actual output only after verification; no fabricated metric values or claims about factual grounding, LLM quality, multilingual support or security.
Tests: Existing documentation link checks plus explicit semantic limitation assertions.
Acceptance: A new user can reproduce both BM25 and semantic evaluations without secret credentials; limitations remain prominent.

TASK 011 | Hardening and regression checks
Status: TODO
Depends on: 002-010
Files: tests/test_semantic_security.py; tests/test_workflow_contract.py; .github/workflows/ci.yml
Implementation: Extend independent security/negative fixtures for cache poisoning, malformed embeddings and untrusted paths. Require model-free tests in CI using deterministic fakes; no paid services, cloud secrets or silent success markers. Retain all current Ruff and pytest gates.
Tests: Malformed metadata and vectors fail closed; cross-strategy regressions preserve BM25; no network calls from tests.
Acceptance: Full test suite is green from a clean checkout without model weights.

TASK 012 | Versioned release metadata
Status: TODO
Depends on: 010,011
Files: pyproject.toml; uv.lock; CHANGELOG.md; README.md
Implementation: Prepare version 0.2.0 and truthful release notes only after feature implementation. Generate any changed uv.lock through the actual uv resolver; do not fabricate lockfile contents, CI evidence, dates, or benchmark results.
Tests: Version, README, changelog and package metadata consistency; locked sync tests.
Acceptance: The release branch contains code+documentation consistent with v0.2.0 and is ready for operator verification, not tagged.

TASK 013 | HUMAN ONLY — verification and publication
Status: HUMAN_ONLY
Depends on: 001-012 IMPLEMENTED_UNVERIFIED
Files: docs/VALIDATION.md; GitHub PR/release UI
Operator actions: Verify diff/history for secrets; run uv lock --check, uv sync --locked, Ruff lint/format, pytest, BM25 CLI/evaluation, semantic fake/provider tests, optional local-model and cache smoke; review deterministic outputs and gold labels. Push, open PR, verify checks green on exact PR head, squash merge, verify main CI green. Only then create v0.2.0 tag and publish release notes from the tested main commit, leaving v0.1.0 immutable.
Pass conditions: No failing tests, fake output never presented as quality evidence, no model downloads/network in CI, BM25 behavior preserved, published claims match verified behavior.
Failure handling: Return concrete failing logs to coding agent as a new repair task; never bypass or weaken failures to publish.
