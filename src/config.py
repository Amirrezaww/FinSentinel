"""Project-wide constants: paths, hyperparameters, and label mappings.

Single source of truth — every other module imports from here. Keeps
notebooks and `src/` in lockstep and makes path/hyperparam changes a
one-file diff.
"""

from pathlib import Path

# --- Paths ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"

BASELINE_MODEL_PATH = MODELS_DIR / "baseline_tfidf_logreg.joblib"
FINBERT_MODEL_DIR = MODELS_DIR / "finbert-finsentinel"
METRICS_JSON = RESULTS_DIR / "metrics_finbert.json"

# --- Model ------------------------------------------------------------------
BASE_MODEL_NAME = "ProsusAI/finbert"
NUM_LABELS = 3
MAX_LENGTH = 128  # EDA: max sentence ~81 words; 128 tokens covers all post-WordPiece

# --- Labels -----------------------------------------------------------------
# Concept: this ordering is OUR canonical ordering. FinBERT's pretrained head
# ships with a different ordering, which is why src/train.py loads the model
# with `ignore_mismatched_sizes=True` to re-init the head against this map.
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
CLASSES = [ID2LABEL[i] for i in range(NUM_LABELS)]

# --- Hyperparameters (Phase 3) ---------------------------------------------
SEED = 42
LEARNING_RATE = 2e-5
NUM_TRAIN_EPOCHS = 4
PER_DEVICE_TRAIN_BATCH_SIZE = 16
PER_DEVICE_EVAL_BATCH_SIZE = 32
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
