# syntax=docker/dockerfile:1
# Small CPU-only image for the Gradio demo (also used as the Hugging Face Docker Space).
# No PyTorch: embeddings and OCR go through the Gemini API, answers through Groq or Gemini.
# Keys come from environment variables (Space secrets), never from the image.

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

# Hugging Face Spaces run the container as uid 1000.
RUN useradd --create-home --uid 1000 app && mkdir /app && chown app /app
USER app
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/app/.venv/bin:$PATH \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    BDQA_PRELOAD_DIR=/app/data/samples

# Dependencies first, so code changes don't reinstall them.
COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=app README.md app.py ./
COPY --chown=app src ./src
COPY --chown=app data/samples/*.pdf ./data/samples/
RUN uv sync --frozen --no-dev

EXPOSE 7860
CMD ["python", "app.py"]
