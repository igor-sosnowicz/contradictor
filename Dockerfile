FROM ghcr.io/astral-sh/uv:trixie-slim
RUN apt-get update && apt-get install -y ca-certificates curl && update-ca-certificates

ENV UV_LINK_MODE=copy
ENV UV_NO_DEV=1

WORKDIR /contradictor

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev

COPY . .

RUN --mount=type=cache,target=/root/.cache/uv \
    uv run --no-sync --no-dev spacy download en_core_web_md

RUN --mount=type=cache,target=/root/.cache/uv \
    uv run --no-sync --no-dev spacy download en_core_web_lg

RUN --mount=type=cache,target=/root/.cache/uv \
    uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('tasksource/ModernBERT-base-nli'); snapshot_download('cardiffnlp/twitter-roberta-base-sentiment-latest'); snapshot_download('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 5555
ENTRYPOINT [ "uv", "run", "--no-sync", "contradictor", "api"]
