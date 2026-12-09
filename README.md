# FinSentinel — Financial Sentiment Classifier

> End-to-end NLP pipeline: TF-IDF baseline → FinBERT fine-tuning → FastAPI → Docker → AWS EC2

**Live API:** [http://18.132.157.150:8000/docs](http://18.132.157.150:8000/docs) (interactive Swagger UI, hosted on AWS EC2, eu-west-2)

```bash
curl -X POST http://18.132.157.150:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn."}'
```

> The instance is stopped when not in use to save cost. If the link doesn't respond, it may be offline or still loading the model (allow ~2 minutes after a start).

![Python](https://img.shields.io/badge/python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-orange)
![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Docker](https://img.shields.io/badge/Docker-ready-blue)

---

## Problem

Financial text is hard to classify off-the-shelf. The word *"profit"* is positive in isolation but negative in *"profit warning"*. Domain vocabulary — *"write-down"*, *"headwinds"*, *"beat consensus"* — is sparse in general-purpose corpora. Standard NLP models trained on Wikipedia or Reddit struggle here.

**FinSentinel** benchmarks a classical TF-IDF baseline against a fine-tuned FinBERT transformer on the Financial PhraseBank dataset, then wraps the best model in a production-ready REST API and Docker container.

**Dataset:** [Financial PhraseBank](https://huggingface.co/datasets/FinanceMTEB/financial_phrasebank) — `sentences_allagree` subset. 2,264 sentences from Reuters financial news, labelled by financial domain experts. Three classes: `negative` / `neutral` / `positive`.

---

## Results

| Model | Test Weighted F1 | Test Macro F1 | F1 (Negative) | F1 (Neutral) | F1 (Positive) |
|-------|:---:|:---:|:---:|:---:|:---:|
| TF-IDF + Logistic Regression | 0.8657 | 0.8269 | 0.80 | 0.93 | 0.76 |
| **FinBERT (fine-tuned)** | **0.9740** | **0.9653** | **0.96** | **0.99** | **0.95** |
| **Improvement** | **+10.8 pp** | **+13.8 pp** | **+15.8 pp** | **+5.7 pp** | **+19.1 pp** |

The baseline achieves a respectable 86.6% — a strong reminder that baselines matter before reaching for a transformer. FinBERT's +10.8 pp lift is driven by its understanding of financial context: the baseline's dominant error (positive→neutral confusion) is largely eliminated.

> Metric: **weighted F1** — correct for this task because classes are imbalanced (~13% negative, ~62% neutral, ~25% positive) and all three classes have real-world significance.

![Baseline vs FinBERT comparison](results/baseline_vs_finbert.png)

---

## Architecture

```mermaid
flowchart TD
    A[Financial PhraseBank\n2,264 sentences] --> B[EDA + Stratified Split\nnb: 01_eda.ipynb]
    B --> C[train.csv\n884 samples]
    B --> D[val.csv\n189 samples]
    B --> E[test.csv\n190 samples]

    C --> F[Phase 2: Baseline\nTF-IDF + LogReg\nweighted F1 = 0.866]
    C --> G[Phase 3: FinBERT Fine-Tuning\nProsusAI/finbert\nWeightedTrainer + 4 epochs\nweighted F1 = 0.974]

    G --> H[models/finbert-finsentinel/\nsafetensors weights]
    F --> I[models/baseline_tfidf_logreg.joblib]

    H --> J[src/predict.py\nSentimentPredictor]
    J --> K[src/api.py\nFastAPI\n/health /predict /predict/batch]
    K --> L[Dockerfile\npython:3.10-slim\nself-contained image]
    L --> M[Amazon ECR\nContainer Registry]
    M --> N[AWS EC2 t3.small\nDocker container\nport 8000]
```

---

## Project Structure

```
FinSentinel/
├── data/
│   ├── train.csv          (884 samples — stratified)
│   ├── val.csv            (189 samples)
│   └── test.csv           (190 samples)
├── notebooks/
│   ├── 01_eda.ipynb       EDA, class balance, length analysis, stratified splits
│   ├── 02_baseline.ipynb  TF-IDF + LogReg pipeline, C-tuning, confusion matrix
│   └── 03_finetuning.ipynb FinBERT fine-tuning, training curves, error analysis
├── src/
│   ├── config.py          Paths, hyperparameters, label mappings — single source of truth
│   ├── data.py            Dataset loading and HuggingFace Dataset construction
│   ├── train.py           WeightedTrainer subclass + training entrypoint
│   ├── predict.py         SentimentPredictor class + module-level singleton
│   └── api.py             FastAPI app
├── models/
│   ├── finbert-finsentinel/   Fine-tuned weights (safetensors)
│   └── baseline_tfidf_logreg.joblib
├── results/
│   ├── metrics_finbert.json   Final test scores
│   ├── baseline_vs_finbert.png
│   └── *.png                  Training curves, confusion matrices, EDA plots
├── tests/
│   ├── test_api.py
│   ├── test_predict.py
│   └── test_train_smoke.py
├── Dockerfile
└── requirements.txt
```

---

## Quick Start

**Prerequisites:** Python 3.10+, ~4 GB disk (for model weights)

```bash
# 1. Clone and create virtual environment
git clone https://github.com/Amirrezaww/finsentinel.git
cd finsentinel
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate        # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the API (requires fine-tuned model in models/finbert-finsentinel/)
uvicorn src.api:app --reload --port 8000

# 4. Run tests
pytest -v
```

---

## API Usage

### Single prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Operating profit rose 12% year-on-year, beating analyst consensus."}'
```

```json
{
  "label": "positive",
  "label_id": 2,
  "confidence": 0.9821,
  "scores": {
    "negative": 0.0041,
    "neutral": 0.0138,
    "positive": 0.9821
  }
}
```

### Batch prediction (up to 32 texts)

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": [
    "The company issued a profit warning ahead of Q3 results.",
    "Revenue remained flat at 420 million euros.",
    "Net sales increased by 18% to a record high."
  ]}'
```

Interactive API docs available at `http://localhost:8000/docs` (auto-generated by FastAPI).

---

## Training

The fine-tuned model is included in `models/`. To retrain from scratch:

```bash
python -m src.train
```

**Key hyperparameters** (all in `src/config.py`):

| Parameter | Value | Why |
|-----------|-------|-----|
| `BASE_MODEL_NAME` | `ProsusAI/finbert` | Pre-trained on Reuters financial news; domain vocabulary already known |
| `LEARNING_RATE` | `2e-5` | Industry standard for BERT fine-tuning; higher rates cause catastrophic forgetting |
| `NUM_TRAIN_EPOCHS` | `4` | More epochs hurt BERT fine-tuning; validation loss plateaus and model starts memorising |
| `PER_DEVICE_TRAIN_BATCH_SIZE` | `16` | Fits comfortably in CPU RAM; scales to GPU |
| `WARMUP_RATIO` | `0.1` | Linear LR warmup over first 10% of steps; stabilises early training |
| `MAX_LENGTH` | `128` | From EDA: 99th percentile sentence length is 128 tokens post-WordPiece |

**Class imbalance handling:** A custom `WeightedTrainer` subclass overrides `compute_loss()` to inject class-weighted CrossEntropy. Weights are computed via `sklearn.utils.class_weight.compute_class_weight('balanced')` — `negative` (~13% of data) gets ~2.56× weight, `neutral` (~62%) gets ~0.54×.

**Hardware:** ~61 minutes on CPU. ~5 minutes on a free Colab T4 GPU.

---

## Deployment

The model is packaged as a self-contained Docker image, deployable to AWS Lambda via ECR.

### Build and test locally

```bash
# Build
docker build -t finsentinel:latest .

# Run locally (maps container port 8000 to host)
docker run -p 8000:8000 finsentinel:latest

# Test health endpoint
curl http://localhost:8000/health
```

### Deploy to AWS EC2 (container image)

```bash
# 1. Authenticate Docker to ECR
aws ecr get-login-password --region eu-west-2 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.eu-west-2.amazonaws.com

# 2. Create ECR repository (one-time)
aws ecr create-repository --repository-name finsentinel --region eu-west-2

# 3. Tag and push
docker tag finsentinel:latest <account-id>.dkr.ecr.eu-west-2.amazonaws.com/finsentinel:latest
docker push <account-id>.dkr.ecr.eu-west-2.amazonaws.com/finsentinel:latest

# 4. Launch EC2 t3.small (2 GB RAM — required for FinBERT) with 20 GB root volume
aws ec2 run-instances \
  --image-id ami-0e294ce625e6437e2 \
  --instance-type t3.small \
  --key-name <your-key> \
  --security-group-ids <sg-id> \
  --region eu-west-2 \
  --block-device-mappings "DeviceName=/dev/xvda,Ebs={VolumeSize=20}"

# 5. On the instance: install Docker, pull image, run
sudo dnf install -y docker && sudo systemctl start docker
aws ecr get-login-password --region eu-west-2 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.eu-west-2.amazonaws.com
docker pull <account-id>.dkr.ecr.eu-west-2.amazonaws.com/finsentinel:latest
docker run -d -p 8000:8000 --restart unless-stopped <account-id>.dkr.ecr.eu-west-2.amazonaws.com/finsentinel:latest
```

> **Cost:** t3.small costs ~$0.023/hr. Stop the instance when not in use — `--restart unless-stopped` restarts the container automatically on next boot.

---

## Tech Stack

| Layer | Technology | Reason |
|-------|-----------|--------|
| Model | `ProsusAI/finbert` | Domain-adaptive BERT; pre-trained on Reuters + Financial PhraseBank |
| Training | HuggingFace Trainer API | Handles gradient accumulation, mixed precision, checkpointing |
| Baseline | scikit-learn TF-IDF + LogReg | Reproducible benchmark; fast to iterate |
| Inference | PyTorch + softmax | Zero overhead; returns full probability distribution |
| API | FastAPI + Pydantic | Async, type-safe, auto-generates OpenAPI docs |
| Serialisation | `safetensors` (model), `joblib` (sklearn) | Safe; no arbitrary code execution on load |
| Container | Docker on `python:3.10-slim` | Reproducible; ready for ECR/Lambda |
| Cloud | AWS EC2 (t3.small) + ECR | Always-warm; no cold starts; ~$0.023/hr |
| Testing | pytest + HTTPX TestClient | Validation tests always run; inference tests skip if model absent |

---

## What I Built and Learned

This project was built as a deliberate end-to-end learning exercise, covering the full modern NLP stack:

- **Why baselines first.** A model that beats TF-IDF by 1% is not worth the compute. Establishing a strong baseline made the transformer's value clear.
- **Stratified splitting with imbalanced classes.** Naive random splits can put all negative examples in one partition. `train_test_split(stratify=y)` guarantees class proportions are preserved.
- **Subword tokenisation.** WordPiece splits unknown finance terms like `write-down` into known subwords, giving FinBERT coverage the baseline vocabulary can't match.
- **Custom Trainer for class weighting.** HuggingFace Trainer doesn't accept `class_weight` directly; overriding `compute_loss()` to inject weighted CrossEntropy is the correct pattern.
- **`ignore_mismatched_sizes=True` in `from_pretrained`.** Critical when re-initialising the classification head with a different label ordering — without it, you silently load the wrong label mapping.
- **`load_best_model_at_end=True`.** Training loss will always decrease; validation F1 is the real signal. Always restore the best checkpoint, not the last.
- **Docker layer caching for ML images.** Copying `requirements.txt` before source code ensures pip install is cached when only `.py` files change — saves minutes on every rebuild.
- **Module-level singleton for inference.** Loading the model once at startup vs once per request is the difference between a usable API and an unusable one.

---

## Reproducing the Experiment

All experiments use `seed=42`, locked data splits (`data/`), and pinned dependencies (`requirements.txt`). The full pipeline is reproducible:

```bash
# Step 1 — EDA and splits (produces data/train.csv, val.csv, test.csv)
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb

# Step 2 — Baseline
jupyter nbconvert --to notebook --execute notebooks/02_baseline.ipynb

# Step 3 — Fine-tuning (CPU: ~60 min; Colab T4: ~5 min)
jupyter nbconvert --to notebook --execute notebooks/03_finetuning.ipynb

# Or run training directly
python -m src.train
```

---

## License

MIT
