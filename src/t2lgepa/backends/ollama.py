"""Ollama through its OpenAI-compatible API: local server, or ollama.com with an API key.

Meant for the LLM that rewrites prompts inside GEPA, and for quick tries without a GPU. It cannot
load T2L adapters, so it is never used for an experiment that compares with T2L.
"""

from __future__ import annotations

from t2lgepa.backends.base import Backend, BackendError, Generation, Request
from t2lgepa.config import Sampling


class OllamaBackend(Backend):
    def version(self) -> str:
        return "ollama"

    def _one(self, request: Request, sampling: Sampling, adapter: str | None) -> Generation:
        if adapter:
            raise BackendError("Ollama cannot serve T2L adapters")
        if request.prefill:
            raise BackendError("the ollama backend does not support prefill")
        messages = [{"role": "user", "content": request.user}]
        if request.system:
            messages.insert(0, {"role": "system", "content": request.system})
        body = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
            "seed": sampling.seed,
        }
        data = self._call("POST", "/chat/completions", body).json()
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        if not text.strip():
            # Thinking models spend max_tokens on reasoning first.
            raise BackendError(
                f"{self.cfg.model} returned no text (finish_reason="
                f"{choice.get('finish_reason')}); try a larger max_tokens"
            )
        tokens = (data.get("usage") or {}).get("completion_tokens", 0)
        return Generation(text, choice.get("finish_reason") or "", tokens)
