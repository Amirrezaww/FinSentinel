"""Inference wrapper around the fine-tuned FinBERT model.

Phase 4 imports `SentimentPredictor` directly. Lazy-loads the model at
`__init__`, then keeps it on the chosen device for fast subsequent
predictions. The module-level `get_predictor()` singleton is what the
FastAPI app calls so cold-start cost is paid exactly once per process.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config


class SentimentPredictor:
    """Run sentiment inference with the fine-tuned FinBERT."""

    def __init__(self, model_dir: Path | str = config.FINBERT_MODEL_DIR, device: str | None = None):
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}. "
                "Train the model first (notebook 03 or `python -m src.train`)."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

        # Sanity-check label ordering matches our canonical map. Catches the
        # FinBERT label-order footgun if anyone retrains with
        # `ignore_mismatched_sizes=False` and ends up with HF's default ordering.
        loaded = {int(k): v for k, v in self.model.config.id2label.items()}
        if loaded != config.ID2LABEL:
            raise RuntimeError(
                f"Model id2label mismatch: model has {loaded}, "
                f"project expects {config.ID2LABEL}. Re-train with "
                "`ignore_mismatched_sizes=True` and explicit id2label/label2id."
            )

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        """Predict a single sentence.

        Returns:
            {
                "label": str,           # 'negative' | 'neutral' | 'positive'
                "label_id": int,
                "confidence": float,    # max softmax probability
                "scores": {str: float}, # full per-class probability dict
            }
        """
        results = self.predict_batch([text])
        return results[0]

    @torch.no_grad()
    def predict_batch(self, texts: list[str]) -> list[dict]:
        enc = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=config.MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**enc).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        pred_ids = probs.argmax(axis=-1)

        out = []
        for i, pid in enumerate(pred_ids):
            scores = {config.ID2LABEL[j]: float(probs[i, j]) for j in range(config.NUM_LABELS)}
            out.append({
                "label": config.ID2LABEL[int(pid)],
                "label_id": int(pid),
                "confidence": float(probs[i, pid]),
                "scores": scores,
            })
        return out


# Module-level singleton — Phase 4 API will reuse this across requests
_predictor: SentimentPredictor | None = None


def get_predictor() -> SentimentPredictor:
    """Lazy-init singleton accessor for the API."""
    global _predictor
    if _predictor is None:
        _predictor = SentimentPredictor()
    return _predictor
