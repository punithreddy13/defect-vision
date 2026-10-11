FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV's headless wheel still needs glib at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

# API image by default. For the camera pipeline with a trained model: --build-arg EXTRAS=torch (large).
ARG EXTRAS=postgres,redis,aws
RUN pip install ".[${EXTRAS}]"

COPY data ./data
COPY config ./config

RUN useradd --create-home --uid 1000 app && mkdir -p /app/artifacts && chown app /app/artifacts
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "defect_vision.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
