from t2lgepa.backends.base import Backend, BackendError, Generation, Request
from t2lgepa.config import ModelConfig


def make_backend(cfg: ModelConfig) -> Backend:
    if cfg.backend == "vllm":
        from t2lgepa.backends.vllm import VLLMBackend

        return VLLMBackend(cfg)
    from t2lgepa.backends.ollama import OllamaBackend

    return OllamaBackend(cfg)


__all__ = ["Backend", "BackendError", "Generation", "Request", "make_backend"]
