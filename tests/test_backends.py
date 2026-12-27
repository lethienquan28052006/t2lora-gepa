import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from t2lgepa.backends.base import BackendError, Request
from t2lgepa.backends.ollama import OllamaBackend
from t2lgepa.backends.vllm import VLLMBackend, render
from t2lgepa.config import Sampling, load_model

URLS = ["http://a:1"]
MODELS = Path(__file__).parents[1] / "configs/models"


def model(name):
    return load_model(MODELS / f"{name}.yaml")


def completion(text="42"):
    return {"choices": [{"text": text, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}}  # fmt: skip


def test_mistral_prompt_matches_the_official_evaluation():
    text = render(model("mistral_7b"), Request("Q\n\n", prefill="Let's think step by step."))
    assert text == "<s> [INST] \n\nQ\n\n [/INST]Let's think step by step."


def test_instruction_goes_before_the_question():
    text = render(model("mistral_7b"), Request("Q", system="Be careful."))
    assert text == "<s> [INST] Be careful.\n\nQ [/INST]"


def test_connection_pool_does_not_cap_concurrent_workers():
    backend = VLLMBackend(model("mistral_7b"), ["http://a:1", "http://b:1"])
    assert backend.http._transport._pool._max_connections >= backend.workers


def test_vllm_sends_rendered_prompt_and_adapter_name():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=completion())

    backend = VLLMBackend(model("mistral_7b"), URLS, httpx.MockTransport(handler))
    assert backend.generate([Request("Q")], Sampling(), "t2l_x")[0].text == "42"
    path, body = seen[0]
    assert path == "/v1/completions"
    assert body["model"] == "t2l_x"
    assert body["prompt"].endswith("[/INST]")
    assert (body["temperature"], body["max_tokens"]) == (0.0, 512)


def test_answers_keep_the_order_of_the_questions():
    def handler(request):
        prompt = json.loads(request.content)["prompt"]
        return httpx.Response(200, json=completion(prompt.split("item")[1].split(" ")[0]))

    backend = VLLMBackend(model("mistral_7b"), URLS, httpx.MockTransport(handler))
    outputs = backend.generate([Request(f"item{i} ") for i in range(50)], Sampling())
    assert [o.text for o in outputs] == [str(i) for i in range(50)]


def test_retries_then_succeeds_but_never_hides_a_failure():
    replies = iter([503, 429, 200])
    backend = VLLMBackend(
        model("mistral_7b"),
        URLS,
        httpx.MockTransport(lambda r: httpx.Response(next(replies), json=completion())),
        backoff_s=0,
    )
    assert backend.generate([Request("Q")], Sampling())[0].text == "42"

    calls = []

    def bad_request(request):
        calls.append(1)
        return httpx.Response(400, text="context too long")

    backend = VLLMBackend(model("mistral_7b"), URLS, httpx.MockTransport(bad_request), backoff_s=0)
    with pytest.raises(BackendError, match="context too long"):
        backend.generate([Request("Q")], Sampling())
    assert len(calls) == 1


def test_ollama_cloud_sends_the_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "test-key")
    seen = []

    def handler(request):
        seen.append(request)
        message = {"message": {"content": "hi"}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [message]})

    backend = OllamaBackend(model("ollama_cloud"), httpx.MockTransport(handler))
    assert backend.generate([Request("Q", system="S")], Sampling())[0].text == "hi"
    assert str(seen[0].url) == "https://ollama.com/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert [m["role"] for m in json.loads(seen[0].content)["messages"]] == ["system", "user"]


def test_ollama_cloud_without_key_fails_early(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    with pytest.raises(BackendError, match="OLLAMA_API_KEY"):
        OllamaBackend(model("ollama_cloud"))


def test_ollama_empty_answer_is_an_error():
    reply = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
    backend = OllamaBackend(
        model("ollama_local"), httpx.MockTransport(lambda r: httpx.Response(200, json=reply))
    )
    with pytest.raises(BackendError, match="max_tokens"):
        backend.generate([Request("Q")], Sampling())


def test_two_servers_share_the_questions_and_both_get_the_adapter():
    seen, adapters = [], {"a": set(), "b": set()}

    def handler(request):
        host, path = request.url.host, request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": n} for n in adapters[host]]})
        if path == "/v1/load_lora_adapter":
            adapters[host].add(json.loads(request.content)["lora_name"])
        elif path == "/v1/unload_lora_adapter":
            adapters[host].discard(json.loads(request.content)["lora_name"])
        elif path == "/version":
            return httpx.Response(200, json={"version": {"a": "1", "b": "2"}[host]})
        else:
            seen.append(host)
        return httpx.Response(200, json=completion())

    backend = VLLMBackend(
        model("mistral_7b"), ["http://a:1", "http://b:2"], httpx.MockTransport(handler)
    )
    backend.load_adapter("x", "p")
    assert adapters == {"a": {"x"}, "b": {"x"}}
    backend.generate([Request("Q")] * 40, Sampling(), "x")
    assert seen.count("a") == seen.count("b") == 20
    backend.unload_adapter("x")
    assert adapters == {"a": set(), "b": set()}
    with pytest.raises(BackendError, match="different vLLM versions"):
        backend.version()


def test_stop_keeps_the_answers_already_received():
    got, calls = [], [0]

    def handler(request):
        calls[0] += 1
        return httpx.Response(200, json=completion())

    backend = VLLMBackend(
        replace(model("mistral_7b"), concurrency=4),
        URLS,
        httpx.MockTransport(handler),
    )
    got.extend(backend.stream([Request("Q")] * 500, Sampling(), stop=lambda: calls[0] >= 10))
    assert 10 <= len(got) == calls[0] < 100
