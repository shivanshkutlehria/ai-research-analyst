# Hugging Face Docker Spaces — must listen on 0.0.0.0:7860
# https://huggingface.co/docs/hub/spaces-sdks-docker
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs as UID 1000 — create user + app dir before dropping root
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/app /home/user/.cache/huggingface \
    && chown -R user:user /home/user

USER user

ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:/home/user/.local/bin:$PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ANONYMIZED_TELEMETRY=False \
    CHROMA_TELEMETRY_IMPL=none \
    OMP_NUM_THREADS=1 \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY --chown=user . .
RUN uv sync --frozen --no-dev \
    && mkdir -p papers db

EXPOSE 7860

# Use the venv binary directly — `uv run` has hung on Spaces health checks
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "7860"]
