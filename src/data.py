"""Data loading + tokenization helpers.

Kept torch-light: only `compute_class_weights` returns a torch tensor.
`load_splits` and `build_hf_datasets` work without a GPU and are safe to
import from the CPU-only API in Phase 4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.utils.class_weight import compute_class_weight

from src import config


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the train / val / test CSVs produced by Phase 1.

    Returns:
        (train_df, val_df, test_df) — each with columns text, label, label_name, ...
    """
    train = pd.read_csv(config.TRAIN_CSV)
    val = pd.read_csv(config.VAL_CSV)
    test = pd.read_csv(config.TEST_CSV)
    return train, val, test


def _to_hf_dataset(df: pd.DataFrame) -> Dataset:
    """Wrap a DataFrame as a HuggingFace Dataset with only the columns we need."""
    return Dataset.from_pandas(
        df[["text", "label"]].reset_index(drop=True),
        preserve_index=False,
    )


def build_hf_datasets(tokenizer, max_length: int = config.MAX_LENGTH) -> DatasetDict:
    """Tokenize all three splits and return them as a DatasetDict.

    Concept: `.map(..., batched=True)` calls the tokenizer once per batch
    instead of once per row — much faster for large datasets. We then
    `set_format("torch", ...)` so the Trainer receives torch tensors directly.
    """
    train_df, val_df, test_df = load_splits()

    raw = DatasetDict({
        "train": _to_hf_dataset(train_df),
        "val": _to_hf_dataset(val_df),
        "test": _to_hf_dataset(test_df),
    })

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = raw.map(tokenize, batched=True, remove_columns=["text"])
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    return tokenized


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Class weights for imbalanced 3-class CrossEntropy.

    Mirrors sklearn's `class_weight='balanced'` recipe used in the Phase 2
    baseline: weight_c = n_samples / (n_classes * n_samples_c). The rare
    'negative' class (~13%) ends up weighted ~5× more than 'neutral' (~62%).
    """
    classes = np.array(sorted(config.ID2LABEL.keys()))
    weights = compute_class_weight("balanced", classes=classes, y=np.asarray(labels))
    return torch.tensor(weights, dtype=torch.float)
