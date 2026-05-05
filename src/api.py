"""FastAPI application: /health, /predict, /predict/batch.

The module-level singleton in src/predict.py is warmed during lifespan
startup, so the model is in memory before the first request arrives.
All subsequent requests are fast (no model reload per request).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import get_predictor


# ---------------------------------------------------------------------------
# Request / response schemas
# Concept: Pydantic models do two things at once:
#   1. Validate incoming JSON — bad data gets a 422 response automatically,
#      before your handler even runs.
#   2. Drive OpenAPI docs — FastAPI reads these classes to generate the
#      interactive /docs page, including example values.
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        examples=["Operating profit rose 12% year-on-year."],
    )


class ScoresOut(BaseModel):
    negative: float
    neutral: float
    positive: float


class PredictResponse(BaseModel):
    label: str       # 'negative' | 'neutral' | 'positive'
    label_id: int    # 0 | 1 | 2
    confidence: float  # max softmax probability
    scores: ScoresOut  # full per-class probabilities


class BatchRequest(BaseModel):
    # min_length / max_length on a list field constrain the *list length*,
    # not the strings inside it (that's Pydantic v2 behaviour).
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=32,
        examples=[["Profit fell.", "Revenue rose 10%."]],
    )


class BatchResponse(BaseModel):
    predictions: list[PredictResponse]


# ---------------------------------------------------------------------------
# Lifespan
# Concept: FastAPI's lifespan replaces the deprecated @app.on_event("startup").
# Everything before `yield` runs once when the server starts; everything after
# yield runs on shutdown. We load the model here so:
#   - The first HTTP request doesn't pay the ~5s model-load cost.
#   - On EC2, this cost is paid once at container start, not per request.
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()  # warms the module-level singleton in src/predict.py
    yield
    # No teardown needed: tensors are freed when the process exits.


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FinSentinel",
    description="3-class financial sentiment classifier — negative / neutral / positive.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness probe used by EC2 load-balancer health checks."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest) -> dict:
    """Classify the sentiment of a single financial text."""
    return get_predictor().predict(request.text)


@app.post("/predict/batch", response_model=BatchResponse, tags=["inference"])
def predict_batch(request: BatchRequest) -> dict:
    """Classify the sentiment of up to 32 texts in one call.

    Batching is more efficient than calling /predict 32 times: the tokenizer
    pads all texts to the same length and the model processes them in one
    forward pass rather than 32 separate ones.
    """
    preds = get_predictor().predict_batch(request.texts)
    return {"predictions": preds}
