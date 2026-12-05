# Production image: pinned base tag + exactly-pinned dependencies (requirements.lock).
FROM python:3.12.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.lock

COPY src ./src
COPY data ./data
COPY tests ./tests
COPY scripts ./scripts

# Default: end-to-end demo on the bundled sample data (~20 s). Exit code 0 iff every invariant check passes.
CMD ["python", "-m", "bondengine", "demo", "--out", "/app/out"]
