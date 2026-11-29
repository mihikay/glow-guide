"""Minimal client for a local Ollama server. Swappable: anything with .chat(messages) -> str works."""
from __future__ import annotations

import httpx

from glowguide.config import settings


class OllamaLLM:
    def __init__(self, model: str | None = None, url: str | None = None, timeout: float | None = None):
        self.model = model or settings.llm_model
        self.url = (url or settings.ollama_url).rstrip("/")
        self.timeout = timeout or settings.llm_timeout_s
        self.last_usage: dict = {}

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 400) -> str:
        r = httpx.post(f"{self.url}/api/chat", timeout=self.timeout, json={
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 4096, "seed": 7}})
        r.raise_for_status()
        d = r.json()
        self.last_usage = {"prompt_tokens": d.get("prompt_eval_count"), "output_tokens": d.get("eval_count"),
                           "model": self.model}
        return d["message"]["content"]

    def healthy(self) -> bool:
        try:
            r = httpx.get(f"{self.url}/api/tags", timeout=3)
            return r.status_code == 200 and any(m["name"].startswith(self.model.split(":")[0])
                                                for m in r.json().get("models", []))
        except httpx.HTTPError:
            return False
