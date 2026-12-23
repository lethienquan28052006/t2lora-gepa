"""Self-hosted vLLM: the only backend that can serve T2L adapters.

Prompts are rendered here with the official T2L chat template and sent as plain text to
/v1/completions. The server's own template would drop the prefill and may differ from the
template T2L was trained with.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import jinja2

from t2lgepa.backends.base import Backend, BackendError, Generation, Request
from t2lgepa.config import ModelConfig, Sampling


def _fail(message: str) -> None:
    raise jinja2.TemplateError(message)


def render(cfg: ModelConfig, request: Request) -> str:
    """Same result as transformers' apply_chat_template(..., add_generation_prompt=True)."""
    source = (resources.files("t2lgepa") / "chat_templates" / cfg.chat_template).read_text()
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _fail
    # The empty system message is kept on purpose: the official evaluation sends one.
    messages = [
        {"role": "system", "content": request.system},
        {"role": "user", "content": request.user},
    ]
    text = env.from_string(source).render(
        messages=messages,
        add_generation_prompt=True,
        bos_token=cfg.bos_token,
        eos_token=cfg.eos_token,
    )
    return text + request.prefill


class VLLMBackend(Backend):
    def version(self) -> str:
        return "vllm " + self._call("GET", "/version").json()["version"]

    def served_models(self) -> set[str]:
        return {m["id"] for m in self._call("GET", "/v1/models").json()["data"]}

    def load_adapter(self, name: str, path: str | Path) -> None:
        if name not in self.served_models():
            self._call(
                "POST",
                "/v1/load_lora_adapter",
                {"lora_name": name, "lora_path": str(Path(path).resolve())},
            )
        if name not in self.served_models():
            raise BackendError(f"vLLM accepted adapter {name} but does not serve it")

    def unload_adapter(self, name: str) -> None:
        self._call("POST", "/v1/unload_lora_adapter", {"lora_name": name})

    def _one(self, request: Request, sampling: Sampling, adapter: str | None) -> Generation:
        body = {
            "model": adapter or self.cfg.model,
            "prompt": render(self.cfg, request),
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
            "seed": sampling.seed,
            "repetition_penalty": 1.0,
            # The official evaluation also lets vLLM add a BOS on top of the template's own.
            "add_special_tokens": True,
        }
        data = self._call("POST", "/v1/completions", body).json()
        choice = data["choices"][0]
        return Generation(
            choice["text"], choice["finish_reason"] or "", data["usage"]["completion_tokens"]
        )
