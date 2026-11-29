# Hugging Face Space (Docker, free CPU tier): Ollama + Glow Guide API + Streamlit chat in one container.
# The Space repo holds src/, app/, requirements.txt and the prebuilt data/processed + data/index.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates zstd \
 && curl -fsSL https://ollama.com/install.sh | sh \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/home/user/app/src HF_HOME=/home/user/.hf OLLAMA_MODELS=/home/user/.ollama/models \
    GLOW_LLM_MODEL=qwen2.5:3b GLOW_LLM_TIMEOUT_S=300 GLOW_API_URL=http://localhost:8000 HF_HUB_DISABLE_XET=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --user -r requirements.txt

# Bake every model into the image so the Space starts without downloading anything.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); \
CrossEncoder('cross-encoder/nli-deberta-v3-base')"
RUN (ollama serve > /tmp/ollama.log 2>&1 &) && sleep 8 && ollama pull qwen2.5:3b

COPY --chown=user . .
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["bash", "start.sh"]
