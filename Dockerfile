# Glow Guide API (CPU only). Models are downloaded at build time so the container starts offline.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src HF_HOME=/app/.hf GLOW_OLLAMA_URL=http://ollama:11434

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

# Pre-download the three small local models (embeddings, reranker, NLI checker)
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); \
CrossEncoder('cross-encoder/nli-deberta-v3-base')"

COPY src ./src
COPY app ./app
# data/ (processed tables + index) is mounted at runtime; build it once with `make data index`
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import httpx; httpx.get('http://localhost:8000/health', timeout=4).raise_for_status()"
CMD ["uvicorn", "glowguide.api:app", "--host", "0.0.0.0", "--port", "8000"]
