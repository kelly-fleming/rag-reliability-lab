# Retrieval metrics

The implementation compares ordered retrieved document IDs with independently
authored gold document IDs. It never infers relevance from shared words, BM25
scores, or predictions. The gold set must be nonempty and unique. Retrieved IDs
must also be unique, including beyond the cutoff; invalid duplicates are rejected
rather than silently changing denominators. k must be a positive integer,
excluding booleans; the application retrieval/evaluation interfaces limit k to 20.

Let G be the gold set, R the ranked list, and H the count of unique members of G
among the first k entries of R. Rank positions start at 1.

| Metric | Definition | Short or no-hit rankings |
| --- | --- | --- |
| Precision@K | H / k | Denominator remains k even when fewer results exist. No hits gives 0.0. |
| Recall@K | H / size(G) | Gold documents not returned remain in the denominator. No hits gives 0.0. |
| RR@K | 1 / first relevant rank within the first k results | Returns 0.0 if no relevant document is found within the cutoff. |

For a hand-worked illustration, let G={a,b}, R=[x,a], and k=3. Precision is
1/3, recall is 1/2, and reciprocal rank is 1/2. These are arithmetic examples,
not observed scores for the repository dataset. A relevant document at rank 4
does not count when k=3. Retrieval does not pad missing results with zero-score
documents.

## Batch aggregation

Macro Precision@K and macro Recall@K are arithmetic means of the corresponding
per-query values over **all** evaluation queries. MRR@K is the arithmetic mean
of RR@K over those same queries. Zero-hit queries contribute zeros and remain in
every mean. Each query has equal weight, including queries with larger gold sets;
these are not pooled hit-count ratios or averages over successful queries only.
An empty evaluation set is rejected. Retrieval errors abort evaluation rather
than silently becoming artificial no-hit rows.

Reports retain raw finite floats and contain no timestamps or inferred relevance
labels. BM25 uses k1=1.5 and b=0.75, positive smoothed IDF, equally weighted title
and body terms, unique query terms, and document-ID ordering for exact ties.
ASCII tokens are extracted with `[a-z0-9]+` after Python lowercasing; this is not
multilingual segmentation. Scores are not calibrated confidence values.

## Limits of interpretation

Default BM25 evaluation reports use schema 1. Semantic evaluation reports use
schema 2 with the same metric and query fields, cosine parameters, the canonical
ordered corpus fingerprint, and `embedding_provenance` captured from the evaluated
index. Provenance contains model ID/revision, dimensions, normalization, dtype,
CPU backend, sequence limit, batch size, text-recipe version, adapter and runtime
versions. Its `provider_kind` explicitly identifies test-fixture embeddings.
Reports omit timestamps, host paths, cache-hit status and query vectors.

Hybrid uses schema 3 with the same query and metric fields, corpus fingerprint,
and embedding provenance. Its `algorithm_parameters` record the `rrf` fusion
method, a `rank_constant` of 60, a per-component `candidate_depth` of 20, and
document-ID tie-breaking. `component_parameters` contains the BM25 and cosine settings.

All schemas sort object keys and end with one newline, without rounding scores.
Repeated deterministic fake-provider evaluations with identical inputs and
configuration produce identical report bytes. Real-model floating-point results
can vary across runtimes and hardware; cross-machine byte identity is not
guaranteed. Cosine scores are ranking signals, not calibrated confidence values.

The [dataset](DATASET.md) is small and wholly fictional. Its independent labels
are explicit authored judgments, not universal relevance truth. Review their
suitability for your evaluation; overlapping vocabulary can produce plausible
distractors.
Binary relevance metrics do not measure answer accuracy, grounding, completeness,
operational safety, or resistance to arbitrary prompt injection. The application
does not generate answers; optional embedding models only support ranking.

For v0.1.0, metric formulas, aggregation, and BM25 CLI/API output parity passed verification.
Report dataset metric values from actual evaluation output with the evaluated
version and configuration. Passing implementation checks and toy arithmetic
examples do not establish real-world retrieval quality. See
[validation](VALIDATION.md) to reproduce the checks.

## Comparing algorithms

Hybrid takes up to 20 positive matches from each component and adds
`1 / (60 + rank)` per appearance, with ranks starting at 1. A document absent
from a list contributes zero from that list. A document found by both components
appears once with the sum of its contributions. The union is ordered by fused
score with document ID as the tie-breaker, then truncated to k. The candidate
depth and fusion constant are fixed for this version. A component error aborts
hybrid retrieval or evaluation. See the [original RRF paper](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf).

Run BM25, semantic, and hybrid evaluations against the same fixtures and k.
Compare macro metrics and individual ranks. Each algorithm has its own score
scale. No-hit queries remain in every macro average. The independent labels are shared
across algorithms. See the [comparison procedure and results](VALIDATION.md#compare-bm25-semantic-and-hybrid).

The semantic recipe embeds title + two newlines + body, excluding tags. The
fixed model truncates at 256 wordpieces, so evidence late in a long document may
not reach the embedding. Its representation can rank differently from lexical
BM25 without establishing superior relevance. Real-model provenance uses
`sentence-transformers`; deterministic test vectors use `test-fixture` and are
not model benchmark output. Cache cold/warm state is deliberately absent from
reports and should not change their interpretation. See the
[model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for the
underlying model and the [validation procedure](VALIDATION.md) for reproducible
comparison commands.
