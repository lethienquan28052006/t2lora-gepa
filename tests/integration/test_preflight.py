import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from gepa_repro.config import load_config
from gepa_repro.models import build_lms
from gepa_repro.preflight import PreflightError, check_llm, run_preflight


@contextmanager
def openai_server(status=200, include_usage=True, response_model=None, empty_choices=False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "headers": dict(self.headers), "json": payload})
            body = {"error": {"message": "invalid api key", "type": "authentication_error"}}
            if status == 200:
                body = {
                    "id": "chatcmpl-preflight",
                    "object": "chat.completion",
                    "created": 1,
                    "model": response_model or payload["model"],
                    "choices": [] if empty_choices else [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }],
                }
                if include_usage:
                    body["usage"] = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def make_config(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "preflight",
        "mode": "smoke",
        "benchmarks": ["aime_2025"],
        "llm": {"model": "served-model", "num_retries": 0, "max_tokens": 17},
    }))
    return load_config(path, environ={})


def environ(base_url):
    return {"GEPA_LLM_BASE_URL": base_url, "GEPA_LLM_API_KEY": "test-secret"}


def test_real_openai_compatible_request_checks_auth_model_and_usage(tmp_path):
    config = make_config(tmp_path)
    with openai_server() as (base_url, requests):
        roles = build_lms(config, environ(base_url))
        report = check_llm(roles)

    assert report["status"] == "ok"
    assert report["outputs"] == ["OK"]
    assert report["usage"] == {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}
    assert len(requests) == 1
    request = requests[0]
    assert request["path"] == "/v1/chat/completions"
    headers = {key.lower(): value for key, value in request["headers"].items()}
    assert headers["authorization"] == "Bearer test-secret"
    assert request["json"]["model"] == "served-model"
    assert request["json"]["max_tokens"] == 17
    assert request["json"]["temperature"] == 1.0
    assert "test-secret" not in str(report)


def test_missing_usage_is_preserved_as_null_instead_of_estimated(tmp_path):
    config = make_config(tmp_path)
    with openai_server(include_usage=False) as (base_url, requests):
        report = run_preflight(config, environ(base_url))

    assert report["completion"]["usage"] == {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }
    json.dumps(report, allow_nan=False)
    assert "test-secret" not in json.dumps(report)
    assert len(requests) == 1


@pytest.mark.parametrize("server_options", [
    {"response_model": "different-model"},
    {"empty_choices": True},
])
def test_unusable_preflight_completion_is_rejected(tmp_path, server_options):
    config = make_config(tmp_path)
    with openai_server(**server_options) as (base_url, requests), pytest.raises(PreflightError):
        run_preflight(config, environ(base_url))

    assert requests


def test_http_auth_failure_becomes_a_preflight_error(tmp_path):
    config = make_config(tmp_path)
    with openai_server(status=401) as (base_url, requests), pytest.raises(PreflightError):
        run_preflight(config, environ(base_url))

    assert requests
