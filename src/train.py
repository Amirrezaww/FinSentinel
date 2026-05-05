"""FinBERT fine-tuning script.

Importable as a module (used by tests/notebook) and runnable as a script:
    python -m src.train

Phase 3 anchor — refactored from notebooks/03_finetuning.ipynb. Notebook
is for learning; this module is the clean version the API will use.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src import config
from src.data import build_hf_datasets, compute_class_weights, load_splits


# ---------------------------------------------------------------------------
# WeightedTrainer
# ---------------------------------------------------------------------------
class WeightedTrainer(Trainer):
    """HF Trainer with class-weighted CrossEntropy for imbalanced labels.

    Concept: HuggingFace's stock Trainer calls `nn.CrossEntropyLoss()` with no
    `weight=` argument inside the model's forward pass, which gives equal
    weight to every sample. With ~62% neutral samples, that biases the model
    toward predicting neutral. Subclassing and overriding `compute_loss`
    is the cleanest way to inject class weights — the API itself has no
    public knob for this.
    """

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None:
            self._class_weights = class_weights.to(self.args.device)
        else:
            self._class_weights = None

    # NOTE: signature must accept `num_items_in_batch` (added in transformers
    # 4.43+). We don't use it (no manual loss-scaling tricks here), but we
    # must accept it or the base Trainer call site raises TypeError at runtime.
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self._class_weights)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def build_compute_metrics():
    """Return a `compute_metrics(eval_pred)` callable for the HF Trainer.

    Reports weighted F1 (the project metric — CLAUDE.md §7) and macro F1
    (early-warning for collapse to majority class).
    """

    def _compute(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "weighted_f1": f1_score(labels, preds, average="weighted"),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    return _compute


# ---------------------------------------------------------------------------
# Training entrypoint
# ---------------------------------------------------------------------------
def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(
    output_dir: Path = config.FINBERT_MODEL_DIR,
    epochs: int = config.NUM_TRAIN_EPOCHS,
    lr: float = config.LEARNING_RATE,
    batch_size: int = config.PER_DEVICE_TRAIN_BATCH_SIZE,
    seed: int = config.SEED,
    smoke_test: bool = False,
) -> dict:
    """Fine-tune FinBERT and return a metrics dict.

    Args:
        output_dir: where to save the trained model + tokenizer.
        epochs, lr, batch_size, seed: standard knobs.
        smoke_test: if True, truncate splits to 16 rows and force max_steps=1
            for a fast (<60s on CPU) wiring check. Used by tests/test_train_smoke.

    Returns:
        Dict with at minimum: weighted_f1, macro_f1, epochs_run, seed.
    """
    _set_all_seeds(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_NAME)

    # ignore_mismatched_sizes: FinBERT's pretrained head has a different
    # label ordering than our canonical map; re-init the head so OUR
    # ID2LABEL is authoritative end-to-end.
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    ds = build_hf_datasets(tokenizer)
    train_df, _, _ = load_splits()
    class_weights = compute_class_weights(train_df["label"].values)

    if smoke_test:
        ds["train"] = ds["train"].select(range(min(16, len(ds["train"]))))
        ds["val"] = ds["val"].select(range(min(16, len(ds["val"]))))
        ds["test"] = ds["test"].select(range(min(16, len(ds["test"]))))

    use_fp16 = torch.cuda.is_available() and not smoke_test
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=1 if smoke_test else epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
        learning_rate=lr,
        warmup_ratio=config.WARMUP_RATIO,
        weight_decay=config.WEIGHT_DECAY,
        eval_strategy="no" if smoke_test else "epoch",
        save_strategy="no" if smoke_test else "epoch",
        load_best_model_at_end=not smoke_test,
        metric_for_best_model="weighted_f1",
        greater_is_better=True,
        fp16=use_fp16,
        seed=seed,
        report_to="none",
        max_steps=1 if smoke_test else -1,
        logging_steps=10,
        save_total_limit=2,
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        tokenizer=tokenizer,
        compute_metrics=build_compute_metrics(),
        class_weights=class_weights,
    )

    trainer.train()

    # Final eval on test
    test_metrics = trainer.evaluate(eval_dataset=ds["test"], metric_key_prefix="test")
    val_metrics = trainer.evaluate(eval_dataset=ds["val"], metric_key_prefix="val")

    metrics = {
        "weighted_f1": float(test_metrics.get("test_weighted_f1", 0.0)),
        "macro_f1": float(test_metrics.get("test_macro_f1", 0.0)),
        "val_weighted_f1": float(val_metrics.get("val_weighted_f1", 0.0)),
        "val_macro_f1": float(val_metrics.get("val_macro_f1", 0.0)),
        "epochs_run": int(trainer.state.epoch or 0),
        "seed": seed,
    }

    # Save model + tokenizer (skip on smoke to keep tests fast)
    if not smoke_test:
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
    else:
        # Smoke test still writes config.json so the test can verify the
        # save_pretrained path was reachable.
        model.config.save_pretrained(output_dir)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune FinBERT on Financial PhraseBank.")
    parser.add_argument("--output-dir", type=Path, default=config.FINBERT_MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=config.NUM_TRAIN_EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=config.PER_DEVICE_TRAIN_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run a 1-step smoke test on tiny subsets (CPU-friendly).")
    args = parser.parse_args()

    metrics = train(
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )

    print("\n=== Final metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
