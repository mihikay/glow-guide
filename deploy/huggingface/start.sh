#!/usr/bin/env bash
# Start the local model server, the API, then the chat page on the port Hugging Face exposes (7860).
set -e
ollama serve > /tmp/ollama.log 2>&1 &
uvicorn glowguide.api:app --host 127.0.0.1 --port 8000 > /tmp/api.log 2>&1 &
for i in $(seq 1 90); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 2; done
# Warm the language model so the first visitor doesn't wait for it to load
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"qwen2.5:3b","prompt":"hi","stream":false}' > /dev/null || true
exec streamlit run app/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true
