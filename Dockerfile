FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 FASTEMBED_CACHE_PATH=/opt/fastembed
WORKDIR /app

COPY pyproject.toml ./
RUN mkdir app && touch app/__init__.py && pip install ".[embeddings]" && rm -rf app

# Bake the embedding model into the image so cold starts do not download 130 MB.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY . .
RUN pip install --no-deps . && useradd -m app && chown -R app /app /opt/fastembed
USER app

EXPOSE 8000
CMD ["sh", "scripts/entrypoint.sh"]
