# FinSentinel — Financial Sentiment Classifier

> **Project memory for Claude Code.** This file is loaded at the start of every session.
> It tells Claude Code what this project is, how it's built, and how to work with me.

---

## 0. How I want to work with Claude Code

**I am building this project to learn, not just to ship.** Please follow these rules:

1. **Explain before you do.** Before writing or changing code, briefly tell me *what* you're about to do and *why*. One or two sentences is fine. Do not just dump code.
2. **Teach while coding.** When you use a concept I might not know (e.g. `stratify` in train_test_split, `class_weight` in loss functions, `padding` in tokenization), add a short inline comment or a "Concept:" note explaining what it does and why it matters.
3. **Pause at decision points.** When there are multiple reasonable approaches (e.g. oversampling vs class weighting, freezing vs unfreezing BERT layers), show me the options briefly before choosing one.
4. **Challenge me if I'm wrong.** If I suggest something suboptimal, say so and explain. Don't be sycophantic.
5. **Never hide tradeoffs.** If a choice saves time but costs accuracy (or vice versa), tell me.
6. **No silent magic.** If you install a library, add a dependency, or change a config, announce it.

---

## 1. Project Overview

**FinSentinel** is a 3-class sentiment classifier for financial news and earnings statements, built to learn and demonstrate the full modern NLP workflow: data → baseline → transformer fine-tuning → production deployment.

**Goal (technical):** Beat a strong TF-IDF baseline by fine-tuning FinBERT on the Financial PhraseBank dataset, then serve it via a REST API deployed on AWS.

**Goal (career):** Add production-grade NLP, PyTorch, HuggingFace Transformers, Docker, and AWS deployment experience to my CV.

**Dataset:** Financial PhraseBank (`sentences_allagree` subset, ~2,264 samples, 3 classes: negative / neutral / positive). Loaded from the `FinanceMTEB/financial_phrasebank` HuggingFace mirror (the original `takala/financial_phrasebank` broke in `datasets` v4.0 due to dropped loading script support).

---

## 2. Tech Stack & Why

| Tool | Purpose | Why this one |
|---|---|---|
| **Python 3.10+** | Language | Industry standard for ML |
| **PyTorch** | Deep learning framework | More flexible and Pythonic than TF; dominant in research and increasingly in production |
| **HuggingFace Transformers** | Pre-trained models + Trainer API | The de facto standard for NLP; gives us FinBERT, tokenizers, and training loops for free |
| **HuggingFace Datasets** | Data loading | Unified API; memory-mapped; works seamlessly with Transformers |
| **scikit-learn** | Baseline model + metrics | The classic for TF-IDF + Logistic Regression baseline |
| **FastAPI** | REST API | Async, auto-generates OpenAPI docs, Pythonic |
| **Docker** | Containerisation | Required for AWS Lambda container images; makes deployment reproducible |
| **AWS Lambda (or EC2)** | Cloud hosting | Free-tier friendly; serverless Lambda shows modern cloud thinking |
| **pytest** | Testing | Standard, minimal boilerplate |

---

## 3. Project Structure

```
FinSentinel/
├── CLAUDE.md                  ← you are here
├── README.md                  ← public-facing project description
├── requirements.txt           ← pinned dependencies
├── .venv/                     ← local virtual environment (gitignored)
├── data/
│   ├── train.csv              ← produced by notebook 01
│   ├── val.csv
│   └── test.csv
├── notebooks/
│   ├── 01_eda.ipynb           ← DONE — exploratory data analysis
│   ├── 02_baseline.ipynb      ← TF-IDF + LogReg baseline
│   └── 03_finetuning.ipynb    ← FinBERT fine-tuning
├── src/
│   ├── __init__.py
│   ├── config.py              ← model names, hyperparams, paths
│   ├── data.py                ← dataset loading + tokenization helpers
│   ├── train.py               ← training script (refactored from notebook 03)
│   ├── predict.py             ← inference helper used by API
│   └── api.py                 ← FastAPI app
├── tests/
│   └── test_predict.py
├── models/                    ← saved model weights (gitignored or tracked with DVC)
├── results/
│   └── metrics_comparison.png
├── Dockerfile                 ← for AWS Lambda container deployment
└── .dockerignore
```

**Convention:** notebooks are for exploration and learning. Once code is working, it moves to `src/` as clean, reusable modules. The API must never import from notebooks.

---

## 4. Phases — What Each Teaches

### Phase 1 — EDA ✅ DONE

**File:** `notebooks/01_eda.ipynb`

**What it does:** loads the dataset, checks quality, analyses class balance + sentence length + vocabulary, creates a stratified train/val/test split.

**What I'm learning here:**
- Why we always do EDA before modelling (informs every downstream choice)
- Why **weighted F1** is the right metric for this task (class imbalance + all classes matter)
- Why **stratified splitting** is non-negotiable with imbalanced data
- How **TF-IDF distinctiveness** differs from raw frequency (discriminative vs common words)

---

### Phase 2 — Baseline Model (next)

**File:** `notebooks/02_baseline.ipynb`

**What we'll build:** a TF-IDF + Logistic Regression pipeline, evaluated on val + test sets.

**What I want to learn:**
- **Why baselines matter.** A fine-tuned transformer that only beats TF-IDF by 1% is not worth the compute. Baselines make us honest.
- **TF-IDF intuition.** Term Frequency × Inverse Document Frequency — words that are frequent *in this document* but rare *across all documents* are most informative.
- **`class_weight='balanced'` in scikit-learn.** How it rescales loss per class to counter imbalance, and why this is preferable to SMOTE for text.
- **Confusion matrix reading.** Especially the neutral/positive confusion, which is the hardest boundary in financial text.
- **Macro vs weighted vs micro F1** — when each is appropriate.

**Target:** weighted F1 ≈ 0.72–0.76 on the test set.

**Key decisions to explain:**
- `ngram_range=(1, 2)` — why bigrams help here (bigrams like "operating profit" carry more signal than "profit" alone).
- `min_df=2, max_df=0.95` — discarding rare and near-universal terms.
- `C` regularisation strength — how this trades bias for variance.

---

### Phase 3 — FinBERT Fine-Tuning (core learning phase)

**File:** `notebooks/03_finetuning.ipynb`, refactored to `src/train.py`

**What we'll build:** fine-tune `ProsusAI/finbert` on our training set using the HuggingFace `Trainer` API.

**What I want to learn — this is the big one:**
- **What a transformer actually is.** Attention, embeddings, [CLS] tokens — at least at the conceptual level sufficient to use them correctly.
- **Why FinBERT over bert-base.** Domain-adaptive pre-training: FinBERT was pre-trained on Reuters financial news + Financial PhraseBank, so it already knows finance vocabulary before we fine-tune.
- **Tokenization.** What `AutoTokenizer` actually does: subword splitting (WordPiece), special tokens ([CLS], [SEP]), attention masks, padding. Why `max_length=128` is enough for us (from EDA).
- **Fine-tuning vs feature extraction.** Why we train all layers (fine-tuning) rather than freezing BERT and training only the classifier head (feature extraction).
- **Learning rate scheduling.** Why fine-tuning uses a much smaller lr (2e-5) than training from scratch (1e-3), and why we use linear warmup.
- **The `Trainer` API.** What it abstracts away (gradient accumulation, mixed precision, checkpointing, evaluation loops) and what we still need to configure.
- **Weighted cross-entropy loss.** How to pass `class_weight` into a HuggingFace Trainer (requires a custom `Trainer` subclass — good learning moment).
- **Overfitting detection.** Reading training vs validation loss curves; why `load_best_model_at_end=True` matters.

**Target:** weighted F1 ≈ 0.88–0.92 on the test set. Should clearly beat the baseline.

**Key decisions to explain:**
- `learning_rate=2e-5` — why this specific value is the industry default for BERT fine-tuning.
- `num_train_epochs=4` — why more epochs usually hurts for BERT fine-tuning (catastrophic forgetting).
- `per_device_train_batch_size=16` — how batch size interacts with learning rate and available VRAM.
- `warmup_ratio=0.1` — the theory behind LR warmup.
- Random seed — for reproducibility.

**Hardware note:** training on CPU is feasible (~30–60 min) for this dataset size. Google Colab free GPU will be much faster (~5 min) — recommended.

---

### Phase 4 — API + Docker + AWS

**Files:** `src/api.py`, `Dockerfile`, deployment configs.

**What we'll build:**
1. A FastAPI app with `/predict` and `/health` endpoints.
2. A Docker image containing the model weights and inference code.
3. Deployment to **AWS Lambda** (container image) via **Amazon ECR**, with **API Gateway** fronting it.

**What I want to learn:**
- **Pydantic models.** Request/response schemas for type safety and automatic OpenAPI docs.
- **Why Docker for ML deployment.** Reproducibility, dependency isolation, matching local and cloud environments.
- **Multi-stage Dockerfiles.** Smaller final images by separating build and runtime.
- **AWS Lambda container images.** The 10GB image size limit and cold-start tradeoffs.
- **ECR.** Amazon's container registry; why Lambda pulls from ECR.
- **API Gateway.** Maps HTTP routes to Lambda invocations.
- **AWS free tier limits.** 1M Lambda requests/month, 400,000 GB-seconds compute, so this portfolio project can run essentially free.
- **IAM basics.** Execution roles, principle of least privilege.

**Key decisions to explain:**
- Lambda vs EC2 for inference — cost, cold start, simplicity tradeoffs.
- Loading model at module level vs per-request — why the first matters for cold starts.
- Serialisation format (JSON) and why we return confidence scores, not just the class label.

---

### Phase 5 — Documentation & Portfolio Polish

**Files:** `README.md`, architecture diagram, results plots.

**What we'll build:** a README that recruiters will read, with a clear problem statement, architecture diagram, results comparison table, and working demo link.

**What I want to learn:**
- How to write a README that makes a hiring manager want to clone the repo.
- How to present results honestly (no cherry-picking metrics).
- How to produce a clean, readable architecture diagram.

---

## 5. Commands

```bash
# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Install deps
pip install -r requirements.txt

# Run notebooks
jupyter lab

# Run the API locally
uvicorn src.api:app --reload --port 8000

# Run tests
pytest -v

# Build Docker image locally
docker build -t finsentinel:latest .

# Test Docker image locally
docker run -p 9000:8080 finsentinel:latest
```

---

## 6. Coding Conventions

- **Python style:** PEP 8, with line length 100.
- **Type hints:** required in `src/` modules, optional in notebooks.
- **Docstrings:** Google style for all functions in `src/`.
- **Imports:** standard library → third-party → local, separated by blank lines.
- **Random seeds:** always set `random_state=42` / `seed=42` for reproducibility.
- **Paths:** use `pathlib.Path`, never string concatenation.
- **No hardcoded paths:** everything goes in `src/config.py`.
- **Secrets:** never committed. Use `.env` + `python-dotenv`. `.env` is gitignored.

---

## 7. Things to Avoid

- **Do NOT** suggest installing PyTorch with CUDA unless I confirm I have a GPU. I'm likely on CPU locally.
- **Do NOT** use `pickle` to save models. Use `model.save_pretrained()` (HuggingFace) or `joblib` (sklearn).
- **Do NOT** write throwaway scripts in project root. Everything goes in the proper directory.
- **Do NOT** skip the EDA findings from `notebooks/01_eda.ipynb`. The decisions there (max_length=128, weighted F1, class weights) carry through every phase.
- **Do NOT** reach for `accuracy_score` — always weighted F1 here.
- **Do NOT** commit model weights or data to git. Use `.gitignore`.

---

## 8. Current Status

- [x] Phase 1 — EDA complete, splits saved to `data/`
- [x] Phase 2 — Baseline complete (weighted F1 = 0.8657)
- [x] Phase 3 — FinBERT fine-tuning complete (weighted F1 = 0.9740)
- [x] Phase 4 — FastAPI + Docker complete (AWS Lambda deployment documented; ECR push pending)
- [x] Phase 5 — README + portfolio polish complete

---

## 9. My Background (so you calibrate explanations correctly)

- **Comfortable with:** Python, pandas, scikit-learn, XGBoost, basic SQL, FastAPI, Streamlit, SHAP, RAG pipelines (Weaviate, Llama 3.2), Docker basics.
- **New to:** PyTorch, TensorFlow, HuggingFace Transformers fine-tuning, computer vision, AWS/GCP, production MLOps.
- **Formal background:** MSc Data Science (Middlesex University), BSc Electrical Engineering.

When explaining: assume I understand classical ML well, but treat deep learning frameworks and cloud services as new territory. Go deeper on PyTorch/Transformers internals and AWS concepts than on ML fundamentals.
