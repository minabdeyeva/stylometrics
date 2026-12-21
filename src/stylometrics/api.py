"""Minimal FastAPI service exposing the Stylometrics pipeline.

Endpoints: GET /ping, POST /analyze, GET /rules.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .__version__ import __version__
from .logging_utils import configure_logging
from .pipeline import StylometricsPipeline

configure_logging()
logger = logging.getLogger("stylometrics.api")
MAX_TEXT_CHARS = int(os.getenv("STYLOMETRICS_MAX_TEXT_CHARS", "200000"))

app = FastAPI(title="Stylometrics API", version=__version__)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., description="Input text (UTF-8)")
    limit: int | None = Field(default=None, ge=1, le=100_000, description="First N sentences")


@lru_cache(maxsize=1)
def _pipeline() -> StylometricsPipeline:
    logger.info("initialising Stylometrics pipeline")
    return StylometricsPipeline()


def get_pipeline() -> StylometricsPipeline:
    """FastAPI dependency; tests can override it."""
    return _pipeline()


@app.get("/ping")
def ping() -> dict[str, str]:
    return {"status": "ok", "service": "stylometrics", "version": __version__}


@app.post("/analyze")
def analyze(
    request: AnalyzeRequest,
    pipeline: Annotated[StylometricsPipeline, Depends(get_pipeline)],
) -> dict:
    text = request.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=413, detail=f"text is too long (max {MAX_TEXT_CHARS} characters)"
        )
    try:
        result = pipeline.analyze_text(text, source_name="api", limit=request.limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, FileNotFoundError, OSError) as exc:
        logger.exception("analysis backend unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="analysis backend is unavailable") from exc
    except Exception as exc:
        logger.exception("unexpected analysis failure: %s", exc)
        raise HTTPException(status_code=500, detail="internal analysis error") from exc
    logger.info(
        "analyze request: chars=%d sentences=%d matches=%d",
        len(text),
        len(result.document),
        len(result.report.matches),
    )
    return result.report.to_dict(include_flat=True)


@app.get("/rules")
def rules(pipeline: Annotated[StylometricsPipeline, Depends(get_pipeline)]) -> dict:
    return {
        "rules": pipeline.stylomizer.describe_rules(),
        "thresholds": pipeline.stylomizer.config.thresholds,
    }


__all__ = ["app", "AnalyzeRequest", "get_pipeline"]
