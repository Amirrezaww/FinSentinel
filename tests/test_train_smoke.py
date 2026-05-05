"""Smoke test for the training pipeline.

Verifies the full wire-up without a real training run: data load → tokenize →
WeightedTrainer init → 1 step → model.config save. With `smoke_test=True` the
training is reduced to 16 samples per split and `max_steps=1`, which finishes
in well under 60 s on CPU.

Note: this test downloads ProsusAI/finbert (~440 MB) the first time it runs.
The download is cached by HuggingFace under ~/.cache/huggingface/hub/.
"""

from src.train import train


def test_train_smoke(tmp_path):
    out_dir = tmp_path / "smoke"
    metrics = train(smoke_test=True, output_dir=out_dir, epochs=1)

    assert (out_dir / "config.json").exists(), "config.json should be saved on smoke test"
    assert "weighted_f1" in metrics
    assert "macro_f1" in metrics
    assert 0.0 <= metrics["weighted_f1"] <= 1.0
