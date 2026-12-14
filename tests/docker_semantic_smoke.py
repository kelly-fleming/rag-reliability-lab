"""Real-model semantic and hybrid checks against the optional Docker service."""

import hashlib
import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def cli(*arguments):
    return subprocess.check_output(
        ["docker", "compose", "exec", "-T", "semantic-api", "rag-lab", *arguments],
        timeout=120,
    )


def request(path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        "http://127.0.0.1:8001" + path,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=120) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def same_hits(left, right):
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        assert {key: value for key, value in first.items() if key != "score"} == {
            key: value for key, value in second.items() if key != "score"
        }
        assert math.isclose(first["score"], second["score"], abs_tol=1e-6)


def same_reports(left, right):
    assert {key: value for key, value in left.items() if key != "per_query"} == {
        key: value for key, value in right.items() if key != "per_query"
    }
    assert len(left["per_query"]) == len(right["per_query"])
    for first, second in zip(left["per_query"], right["per_query"], strict=True):
        assert {key: value for key, value in first.items() if key != "results"} == {
            key: value for key, value in second.items() if key != "results"
        }
        same_hits(first["results"], second["results"])


@contextmanager
def temporary_cache():
    """Own a fresh cold-cache fixture without clearing the API's persisted cache."""
    command = ["docker", "compose", "exec", "-T", "semantic-api", "python", "-c"]
    directory = (
        subprocess.check_output(
            [
                *command,
                "import tempfile; print(tempfile.mkdtemp(prefix='rag-smoke-', dir='/cache'))",
            ],
            timeout=30,
        )
        .decode()
        .strip()
    )
    try:
        yield directory
    finally:
        subprocess.run(
            [
                *command,
                "import sys, shutil; from pathlib import Path; "
                "p=Path(sys.argv[1]); "
                "assert p.parent == Path('/cache') and p.name.startswith('rag-smoke-'); "
                "shutil.rmtree(p)",
                directory,
            ],
            check=True,
            timeout=30,
        )


def verify(cache_dir, algorithm):
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path("data").glob("*.json")
    }
    assert request("/health") == (200, b'{"status":"ok"}')
    assert request("/docs")[0] == 200
    options = ("--algorithm", algorithm, "--model-dir", "/models/minilm")
    # Run uncached and then with a cold/warm explicit document cache.
    uncached = json.loads(cli("evaluate", *options, "--k", "5"))
    cached_options = (*options, "--cache-dir", cache_dir)
    cold = json.loads(cli("evaluate", *cached_options, "--k", "5"))
    warm = json.loads(cli("evaluate", *cached_options, "--k", "5"))
    same_reports(uncached, cold)
    same_reports(cold, warm)
    assert cold["schema_version"] == ("2" if algorithm == "semantic" else "3")
    assert cold["algorithm"] == algorithm
    if algorithm == "hybrid":
        assert cold["algorithm_parameters"] == {
            "fusion": "rrf",
            "candidate_depth": 20,
            "rank_constant": 60,
            "tie_breaker": "document_id",
        }
        assert set(cold["component_parameters"]) == {"bm25", "semantic"}
    assert cold["embedding_provenance"]["provider_kind"] == "sentence-transformers"
    assert cold["doc_count"] == 14 and cold["query_count"] == 12
    for k in (1, 5, 20):
        status, body = request("/evaluate", {"algorithm": algorithm, "k": k})
        assert status == 200, body
        report = json.loads(body)
        same_reports(
            report, json.loads(cli("evaluate", *cached_options, "--k", str(k)))
        )
        for query in ("backup retention", "!!!"):
            status, body = request(
                "/retrieve", {"algorithm": algorithm, "query": query, "k": k}
            )
            assert status == 200, body
            same_hits(
                json.loads(body),
                json.loads(
                    cli("retrieve", *cached_options, "--query", query, "--k", str(k))
                ),
            )
    # A configured semantic server still defaults to BM25, and cannot accept paths.
    status, body = request("/evaluate", {"k": 5})
    assert status == 200 and json.loads(body)["schema_version"] == "1"
    assert request("/evaluate", {"algorithm": algorithm, "model_dir": "/other"}) == (
        422,
        b'{"detail":"Invalid request payload."}',
    )
    assert before == {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before
    }
    print(
        f"Real-model {algorithm} Docker retrieval/evaluation, cache parity, "
        "CLI/API parity, provenance, and strict inputs: passed"
    )


def main():
    for algorithm in ("semantic", "hybrid"):
        with temporary_cache() as cache_dir:
            verify(cache_dir, algorithm)


if __name__ == "__main__":
    main()
