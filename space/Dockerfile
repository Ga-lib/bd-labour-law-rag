# Demo image for Render (free web service) or a Hugging Face Docker Space. The index is built into the image, so the Space starts
# serving in seconds instead of downloading and embedding the Act on every restart.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

# Spaces run the container as user 1000; build as that user so every file is writable
# (embedded Qdrant creates a lock file next to its data at start-up).
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/app/.venv/bin:$PATH \
    MODEL_CACHE_DIR=/home/user/app/.cache/models UV_LINK_MODE=copy \
    OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=user src ./src
COPY --chown=user scripts ./scripts
COPY --chown=user data/README.md ./data/README.md
RUN uv sync --frozen --no-dev

# Download the Act (checksum-verified), parse, chunk, embed and index at build time.
RUN python scripts/download_data.py \
 && python -m rag.ingest \
 && python -m rag.index --strategy structure

# Render sets PORT; Hugging Face Spaces expect 7860. One worker keeps memory under 512 MB.
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn rag.api.app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
