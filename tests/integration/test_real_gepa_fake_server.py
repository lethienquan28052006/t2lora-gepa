import json
from pathlib import Path

import yaml
from tests.integration.test_preflight import openai_server
from tests.integration.test_runner import FakeBundle

from gepa_artifact.benchmarks.AIME.AIME_program import program_cot
from gepa_repro.config import load_config
from gepa_repro.runner import run_experiment


def make_config(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "real-gepa",
        "mode": "smoke",
        "output_dir": str(tmp_path / "runs"),
        "benchmarks": ["aime_2025"],
        "variants": ["gepa_merge"],
        "llm": {"model": "served-model", "num_retries": 0, "max_tokens": 32},
    }))
    return load_config(path, environ={})


def test_real_gepa_optimizer_against_fake_openai_server_and_resume(tmp_path):
    config = make_config(tmp_path)
    bundle = FakeBundle.create()
    bundle.program = program_cot.deepcopy()
    environments = {"GEPA_LLM_API_KEY": "offline-test-key"}

    with openai_server() as (base_url, requests):
        environments["GEPA_LLM_BASE_URL"] = base_url
        summary = run_experiment(
            config,
            environ=environments,
            loader=lambda name, config: bundle,
        )
        call_count = len(requests)

    assert summary.results[0]["status"] == "completed"
    run_dir = Path(config.output_dir) / config.run_name / "aime_2025" / "served-model" / "seed_0" / "gepa_merge"
    assert (run_dir / "gepa_state.bin").exists()
    assert (run_dir / "prog_candidates" / "0").exists()
    candidates = json.loads((run_dir / "candidates.json").read_text())
    assert candidates[0]["index"] == 0
    pareto = json.loads((run_dir / "pareto.json").read_text())
    # Upstream checks max_metric_calls before each 3-example feedback minibatch.
    # Two initial validation calls plus eight minibatches therefore stop at 26.
    assert pareto["total_metric_calls"] == 26
    assert len(pareto["full_trace"]) == 8
    predictions = (run_dir / "predictions.jsonl").read_text().splitlines()
    assert len(predictions) == 2
    assert call_count > 3
    assert all(request["json"]["model"] == "served-model" for request in requests)
    assert "offline-test-key" not in "".join(
        path.read_text(errors="ignore")
        for path in (Path(config.output_dir) / config.run_name).rglob("*")
        if path.is_file()
    )

    # A completed native-artifact run is skipped without loading datasets or another model call.
    resumed = run_experiment(
        config,
        environ=environments,
        loader=lambda name, config: (_ for _ in ()).throw(AssertionError("must not reload")),
        preflight=lambda config, environ: {
            "status": "cached-offline-preflight",
            "environment": {"base_url": base_url},
        },
    )
    assert resumed.results[0]["resumed"] is True
