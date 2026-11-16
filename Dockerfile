# E-Invoice backend.
#
# Two stages so the ~1.5 GB of build tooling PaddlePaddle drags in never
# reaches the runtime image, and so a code change does not reinstall the
# dependencies: requirements.txt is copied on its own first, and that layer is
# reused until it changes.
#
# Python 3.13 is not a preference — PaddlePaddle publishes no wheels for 3.14,
# so the OCR stack cannot install there at all (see README, "Python version").

# ── Build ──────────────────────────────────────────────────────────────────
FROM python:3.13-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Build-only toolchain for packages without a matching wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements*.txt ./
ARG INSTALL_OBSERVABILITY=true
ARG INSTALL_VISUAL_RETRIEVAL=false
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_OBSERVABILITY" = "true" ]; then /opt/venv/bin/pip install --no-cache-dir -r requirements-observability.txt; fi \
    && if [ "$INSTALL_VISUAL_RETRIEVAL" = "true" ]; then /opt/venv/bin/pip install --no-cache-dir -r requirements-retrieval.txt; fi \
    && /opt/venv/bin/pip check

# ── Runtime ────────────────────────────────────────────────────────────────
FROM python:3.13-slim AS runtime

# OpenCV needs libGL and libglib even in headless use; PaddleOCR pulls OpenCV in.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Never run the API as root: a container escape should not start as uid 0.
RUN useradd --create-home --uid 10001 einvoice

COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY --chown=einvoice:einvoice alembic.ini ./
COPY --chown=einvoice:einvoice alembic ./alembic
COPY --chown=einvoice:einvoice app ./app
COPY --chown=einvoice:einvoice eval ./eval

# Uploads and PaddleOCR's downloaded weights are the only writable paths.
# Mount a volume over /app/uploads in production — a container filesystem is
# not storage, and a second replica cannot see what this one wrote.
RUN mkdir -p /app/uploads /home/einvoice/.paddlex \
    && chown -R einvoice:einvoice /app/uploads /home/einvoice

USER einvoice

EXPOSE 8000

# Readiness, not liveness: this reports unhealthy when the database is gone,
# which is what should take an instance out of a load balancer.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/ready || exit 1

# Migrations run at start rather than in the image build, because the database
# only exists at runtime. `upgrade head` is a no-op when already current.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
