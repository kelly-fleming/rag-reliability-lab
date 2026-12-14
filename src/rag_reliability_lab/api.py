"""Local retrieval HTTP adapters; see docs/API.md for localhost launch details."""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_reliability_lab import __version__
from rag_reliability_lab.dataset import DatasetError, load_dataset, load_documents
from rag_reliability_lab.embeddings import EmbeddingError, EmbeddingProvider
from rag_reliability_lab.evaluation import EvaluationError, evaluate
from rag_reliability_lab.reporting import ReportingError, serialize_report
from rag_reliability_lab.retrieval import Algorithm, RetrievalError, retrieve
from rag_reliability_lab.runtime import RetrievalConfiguration

Limit = Annotated[int, Field(strict=True, ge=1, le=20)]
logger = logging.getLogger(__name__)


@contextmanager
def _operation_errors(algorithm: str, operation: str) -> Iterator[None]:
    """Keep both routes' error envelopes consistent without exposing inputs."""
    try:
        yield
    except HTTPException:
        raise
    except DatasetError:
        raise HTTPException(
            status_code=503, detail="Dataset is unavailable or invalid."
        ) from None
    except ReportingError:
        raise HTTPException(
            status_code=500, detail="Cannot serialize evaluation report."
        ) from None
    except (EvaluationError, RetrievalError, EmbeddingError):
        if algorithm != "bm25":
            raise HTTPException(
                status_code=503,
                detail=f"{algorithm.capitalize()} retrieval is unavailable.",
            ) from None
        raise HTTPException(
            status_code=422, detail=f"Cannot {operation} with the supplied inputs."
        ) from None
    except Exception as error:
        # Log the failure category, never exception text containing user data.
        logger.error("Unexpected %s failure (%s)", operation, type(error).__name__)
        raise HTTPException(status_code=500, detail="Internal server error.") from None


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, Field(strict=True, min_length=1, max_length=500)]
    k: Limit = 5
    algorithm: Algorithm = "bm25"

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query must not be blank.")
        return value


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: Limit = 5
    algorithm: Algorithm = "bm25"


def create_app(
    data_dir: Path | None = None,
    *,
    semantic_configuration: RetrievalConfiguration | None = None,
    provider_factory: Callable[[Path], EmbeddingProvider] | None = None,
) -> FastAPI:
    """Construct without reading fixtures; resolve server configuration once.

    Bind the ASGI server to 127.0.0.1 as documented. Request bodies cannot choose
    paths. Health is process liveness, not an assertion of valid fixture data.
    Without an explicit semantic configuration, RAG_LAB_MODEL_DIR and optional
    RAG_LAB_CACHE_DIR are captured here. Construction never loads model resources.
    """
    directory = (Path("data") if data_dir is None else Path(data_dir)).absolute()
    if semantic_configuration is None:
        model_dir = os.environ.get("RAG_LAB_MODEL_DIR")
        cache_dir = os.environ.get("RAG_LAB_CACHE_DIR")
        if model_dir is not None or cache_dir is not None:
            semantic_configuration = RetrievalConfiguration(
                algorithm="semantic",
                model_dir=model_dir,
                cache_dir=cache_dir,
            )
    if semantic_configuration is not None:
        if (
            not isinstance(semantic_configuration, RetrievalConfiguration)
            or semantic_configuration.algorithm != "semantic"
        ):
            raise ValueError(
                "API semantic configuration must select semantic retrieval."
            )
        semantic_configuration = RetrievalConfiguration(
            algorithm="semantic",
            model_dir=Path(semantic_configuration.model_dir).absolute(),
            cache_dir=(
                Path(semantic_configuration.cache_dir).absolute()
                if semantic_configuration.cache_dir is not None
                else None
            ),
        )

    def selection(algorithm: str) -> dict:
        if algorithm == "bm25":
            return {}
        if semantic_configuration is None:
            raise HTTPException(
                status_code=503,
                detail=f"{algorithm.capitalize()} retrieval is unavailable.",
            )
        return {
            "configuration": replace(semantic_configuration, algorithm=algorithm),
            "provider_factory": provider_factory,
            "fixture_dirs": (directory,),
        }

    application = FastAPI(
        title="RAG Reliability Lab",
        version=__version__,
        description="Local retrieval-only experiments over fictional cloud operations data.",
        debug=False,
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Default validation details include supplied inputs; keep errors safe.
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request payload."}
        )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/retrieve")
    def retrieve_endpoint(payload: RetrieveRequest) -> JSONResponse:
        with _operation_errors(payload.algorithm, "retrieve"):
            options = selection(payload.algorithm)
            documents = load_documents(directory)
            results = retrieve(documents, payload.query, k=payload.k, **options)
            return JSONResponse(content=results)

    @application.post("/evaluate")
    def evaluate_endpoint(payload: EvaluateRequest) -> Response:
        """Return the same algorithm-specific JSON report as CLI evaluation."""
        with _operation_errors(payload.algorithm, "evaluate"):
            options = selection(payload.algorithm)
            documents, queries = load_dataset(directory)
            report = serialize_report(
                evaluate(documents, queries, k=payload.k, **options)
            )
            return Response(content=report, media_type="application/json")

    return application


app = create_app()
