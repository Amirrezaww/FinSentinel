"""Tests for the inference wrapper.

Skipped on a fresh clone (no trained model yet). Run after Phase 3 training
finishes and the model has been pulled back to models/finbert-finsentinel/.
"""

import pytest

from src import config

MODEL_MISSING = not config.FINBERT_MODEL_DIR.exists()
SKIP_REASON = (
    f"FinBERT model not found at {config.FINBERT_MODEL_DIR}. "
    "Train via notebook 03 (Colab) and copy weights back, "
    "or run `python -m src.train` locally."
)


@pytest.mark.skipif(MODEL_MISSING, reason=SKIP_REASON)
def test_predictor_loads():
    from src.predict import SentimentPredictor

    p = SentimentPredictor()
    out = p.predict("Operating profit fell 5%.")

    assert out["label"] in {"negative", "neutral", "positive"}
    assert 0 <= out["label_id"] <= 2
    assert 0.0 <= out["confidence"] <= 1.0
    assert set(out["scores"].keys()) == {"negative", "neutral", "positive"}
    assert abs(sum(out["scores"].values()) - 1.0) < 1e-4


@pytest.mark.skipif(MODEL_MISSING, reason=SKIP_REASON)
@pytest.mark.parametrize("text,expected", [
    ("The company reported record profits and raised full-year guidance.", "positive"),
    ("Net loss widened to EUR 12 mn from EUR 4 mn last year.", "negative"),
    ("The board will meet on Friday to discuss the matter.", "neutral"),
])
def test_predictor_sane_outputs(text, expected):
    from src.predict import SentimentPredictor

    pred = SentimentPredictor().predict(text)
    assert pred["label"] == expected, (
        f"Expected {expected} for: {text!r}\nGot: {pred}"
    )
