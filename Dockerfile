# syntax=docker/dockerfile:1
# VELTRIX prediction API (docs/12). The image holds code only. Models are
# mounted read-only at /models as a bundle:
#   python -m veltrix.serving.bundle --out dist/model-bundle
#   docker compose up --build

# --- build stage: pip and build tools stay here ---
FROM python:3.11-slim-bookworm AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /venv
# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY requirements/serving.txt /tmp/serving.txt
RUN /venv/bin/pip install --require-hashes --only-binary :all: -r /tmp/serving.txt
COPY pyproject.toml README.md /src/
COPY src /src/src
# --no-deps: the lock file above is the complete, exact dependency list.
RUN /venv/bin/pip install --no-deps /src && /venv/bin/pip uninstall -y pip

# --- runtime stage ---
FROM python:3.11-slim-bookworm
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    VELTRIX_MODEL_BUNDLE=/models
# /logs: the prediction log (docs/13). A new named volume copies this ownership.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin veltrix \
    && install -d -o 10001 -g 10001 /logs
WORKDIR /app
COPY --from=build /venv /venv
COPY configs/serving.yaml configs/serving.yaml
USER 10001
EXPOSE 8000
# Docker does not restart an unhealthy container, so this can be the readiness
# check: "healthy" means the required models are loaded.
# The start period is generous because loading two 147 MB forests from a Windows
# bind mount takes over a minute. It is probed every 3 s, so no time is wasted.
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --start-interval=3s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=4)"]
# 0.0.0.0 inside the container. compose.yaml publishes it on localhost only.
CMD ["python", "-m", "veltrix.serving", "--host", "0.0.0.0", "--port", "8000"]
