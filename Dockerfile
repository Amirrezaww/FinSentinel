# Base image: python:3.10-slim omits the full Debian toolchain (~700 MB saved).
# This is fine because PyTorch ships as a pre-compiled wheel — no gcc needed.
#
# Note on multi-stage builds: multi-stage (separate build + runtime stages)
# pays off for compiled languages (Go, Rust, Java) where you leave the compiler
# behind. For Python, slim already does most of the work; a second stage would
# just copy the same site-packages across for minimal gain.
FROM python:3.10-slim

WORKDIR /app

# ── Layer-cache trick ────────────────────────────────────────────────────────
# Copy requirements.txt BEFORE the rest of the source code.
# Concept: Docker builds layer by layer and caches each one. When you rebuild
# after changing a .py file, Docker reuses every layer up to the first changed
# COPY — so if requirements.txt hasn't changed, the expensive `pip install`
# layer is served from cache instead of re-downloading ~2 GB of wheels.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code and model weights ──────────────────────────────────────
# Baking the weights into the image makes it fully self-contained: `docker run`
# on any EC2 instance works without a separate model download step.
# Trade-off: the image is ~2.5 GB. Acceptable for a portfolio project; large-
# scale production systems often load weights from S3 at startup instead to
# keep images small and update weights without rebuilding.
COPY src/ ./src/
COPY models/finbert-finsentinel/ ./models/finbert-finsentinel/

# ── Security: non-root user ──────────────────────────────────────────────────
# Concept: containers run as root by default. If an attacker exploits a
# vulnerability in the app (e.g. a path traversal bug) they land as root inside
# the container, which makes container escape easier. Running as an unprivileged
# user limits the blast radius.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Document the port the app listens on.
# EXPOSE is metadata only — it doesn't publish the port. The actual mapping
# happens at `docker run -p 8000:8000` or via EC2 security group rules.
EXPOSE 8000

# ── Entrypoint ───────────────────────────────────────────────────────────────
# --host 0.0.0.0: bind to all network interfaces, not just loopback.
# Concept: 127.0.0.1 only accepts connections from inside the container.
# 0.0.0.0 accepts from any interface, which is what lets the EC2 host reach
# the container through the published port mapping.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
