from collections.abc import Sequence

from t2lgepa.backends.base import Backend, BackendError, Generation, Request
from t2lgepa.config import ModelConfig


def make_backend(cfg: ModelConfig, urls: Sequence[str] = ()) -> Backend:
    """`urls` are the running vLLM servers, see servers.running()."""
    if cfg.backend == "vllm":
        from t2lgepa.backends.vllm import VLLMBackend

        return VLLMBackend(cfg, urls)
    from t2lgepa.backends.ollama import OllamaBackend

    return OllamaBackend(cfg)


__all__ = ["Backend", "BackendError", "Generation", "Request", "make_backend"]
