# Validation

Local v0.2.0 verification passed all 698 tests in both the locked base and
semantic environments, plus Ruff lint, formatting, and source and wheel builds.
The Docker smoke checks verified BM25 and real MiniLM CPU CLI/API parity,
including model preparation and matching uncached, cold-cache, and warm-cache
semantic reports. Both Docker API services evaluated all 12 queries after
restart.

CI does not exercise the real model or establish real-world benchmark quality.
The procedures below reproduce the checks without requiring Azure resources or
paid APIs.

## Reproduce local checks

Use Python 3.12 and uv from the repository root. The procedures below separate
installation, model preparation and offline application use. Dependency and tool
installation can access package servers; offline inference is a separate boundary.

For package/dependency changes, generate a genuine lock and review it before
locked installs. Review the local package version, optional semantic dependency
closure, CPU torch index/artifacts and any unexpected package/source changes:

```bash
uv python install 3.12
uv lock --check
# If dependency metadata changes, regenerate and review the lock:
uv lock
git diff -- pyproject.toml uv.lock
```

Keep `pyproject.toml` and resolver-generated `uv.lock` together; do not hand-edit
resolver output. For a clean base environment, use `.venv` (the
`--clear` flag replaces that environment; stop processes using it first):

```bash
uv venv --clear --python 3.12 .venv
uv sync --locked
uv run --locked python -c "import rag_reliability_lab"
uv run --locked ruff check .
uv run --locked ruff format --check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q
uv build
```

For a clean CPU-extra installation, recreate `.venv` after the base checks:

```bash
uv venv --clear --python 3.12 .venv
uv sync --locked --extra semantic
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --extra semantic pytest -q
```

These blocks use Bash environment syntax. In PowerShell set
`$env:HF_HUB_OFFLINE = "1"`, `$env:TRANSFORMERS_OFFLINE = "1"` before the test
command instead of inline assignments. Clear the offline variables before model
preparation. The example environment `.venv/` is ignored;
keep all virtual environments, reports, weights and caches out of source control.

Normal CI installs locked base/dev dependencies, then sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` only for its test step. Semantic regression cases use
explicit deterministic fake providers, tiny padded vectors, temporary model files
and simulated optional libraries. Their socket/DNS denial fixture rejects network
attempts, including attempts caught by domain-error wrappers. No real weights or
semantic extra are required for this coverage. Fixture results are labeled
`test-fixture`; they demonstrate contracts and arithmetic, not model quality.
Fix failures without weakening assertions or suppressing checks.

## Optional real-model offline procedure

In an environment installed with `--extra semantic`, prepare the pinned model
while model download access is available. This command is explicit network work:

```bash
uv run --locked --extra semantic rag-lab prepare-model --model-dir .rag-models/minilm
```

Then set offline variables and run retrieval/evaluation. Keep exactly the same
fixture directory and k for independent algorithm comparisons:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --locked --extra semantic rag-lab retrieve --algorithm semantic --model-dir .rag-models/minilm --query "backup retention" --k 5
uv run --locked --extra semantic rag-lab evaluate --algorithm bm25 --data-dir data --k 5 --output reports/bm25.json
uv run --locked --extra semantic rag-lab evaluate --algorithm semantic --model-dir .rag-models/minilm --data-dir data --k 5 --cache-dir .rag-cache --output reports/semantic.json
uv run --locked --extra semantic rag-lab evaluate --algorithm semantic --model-dir .rag-models/minilm --data-dir data --k 5 --cache-dir .rag-cache --output reports/semantic-warm.json
```

Inspect schema 2, real `provider_kind`, model revision, runtime provenance and
corpus fingerprint. Compare cold/warm rankings and metrics; the warm cache skips
document encoding but still encodes queries and validates model resources. Do
not infer speed, memory use or model quality from the fixture tests. Record actual
environment/hardware and observations if measuring them; real-model byte equality
across machines is not guaranteed. Reports contain no hardware measurements.

Launch the host API with `RAG_LAB_MODEL_DIR` and optional `RAG_LAB_CACHE_DIR` as in
[API.md](API.md), then use `"algorithm":"semantic"` in requests. Compare CLI/API
results with identical fixtures/k. Health does not prove semantic availability.
Models never download during API requests. Omit cache configuration to exercise
uncached behavior; stop callers before removing cache entries.

## Lightweight Docker procedure

The default Docker image remains the BM25 demonstration. These commands build/install tools and
packages, and are distinct from runtime retrieval network behavior:

```bash
docker compose up --build -d --wait
docker compose --profile tools build test
docker compose run --rm test
docker compose run --rm test ruff check .
docker compose run --rm test ruff format --check .
python tests/docker_smoke.py
docker compose restart api
docker compose up -d --wait
python tests/docker_smoke.py
docker compose down
```

The smoke source compares CLI/API retrieval/evaluation at k=1,5,20, repeatability,
strict inputs, documentation endpoints and unchanged fixtures. Check health after
restart. Compose publishes only to loopback; the container's internal all-interface
listener permits Docker forwarding. Follow the [Docker quickstart](../README.md#docker-quickstart)
for the unprivileged/read-only runtime and explicit report mount requirements.

## Real-model Docker procedure

The opt-in profile packages the locked CPU dependencies, with no weights baked
into the image. Preparation uses network access and a writable model volume;
Compose waits for successful preparation before starting the API, which mounts
that volume read-only and enables offline settings. The explicit
cache volume and bounded CPU thread counts suit a local demonstration:

```bash
docker compose --profile semantic up --build -d --wait semantic-api
python tests/docker_semantic_smoke.py
docker compose restart semantic-api
docker compose --profile semantic up -d --wait semantic-api
python tests/docker_semantic_smoke.py
```

The real-model smoke script creates and cleans its own temporary cache, so its
cold-cache check never reuses or clears the API cache. It checks uncached/cold/warm
evaluation, provenance,
CLI/API ranking and metric parity at k=1,5,20, strict inputs, unchanged fixtures,
and continued default BM25 behavior. It compares real scores with a numerical
tolerance rather than promising cross-process floating-point byte identity.
The script uses the host's stdlib Python; inference runs inside Docker.
The semantic API documentation is at `http://127.0.0.1:8001/docs`.
Stopping containers with `docker compose --profile semantic down` preserves
the model and cache volumes for another run.

## Historical evidence and interpretation

For v0.1.0, verification completed on 2026-10-28: all 326 tests, lint, formatting,
package builds and Docker API/CLI smoke checks passed. Docker startup, restart,
health recovery and retrieval without runtime network access were verified.
CLI/API verification covered parity, repeatability, no-match queries, strict
limits, safe errors and unchanged fixtures. That evidence describes v0.1.0.

Corpus and relevance rationales were reviewed for coherence. For comparisons,
review label suitability and report observed output with its version and
configuration. The synthetic dataset does not represent real operational
performance. Checks and arithmetic do not establish independently validated
real-world benchmark quality, production readiness or production security.
