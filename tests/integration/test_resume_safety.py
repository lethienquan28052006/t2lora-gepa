import json

import pytest
from tests.integration.test_runner import FakeBundle, FakeProgram, FakeRoles, make_config

from gepa_repro.runner import run_experiment


class InterruptAfterFirst(FakeProgram):
    def __call__(self, **inputs):
        if self.calls:
            raise KeyboardInterrupt
        return super().__call__(**inputs)


def interrupted_prediction_run(tmp_path):
    config = make_config(tmp_path, variants=["baseline"])
    bundle = FakeBundle.create()
    bundle.program = InterruptAfterFirst()
    preflight = lambda config, environ: {"status": "ok"}
    with pytest.raises(KeyboardInterrupt):
        run_experiment(
            config,
            roles=FakeRoles(),
            loader=lambda name, config: bundle,
            preflight=preflight,
        )
    run_dir = tmp_path / "runs" / config.run_name / "aime_2025" / "served-model" / "seed_0" / "baseline"
    return config, bundle, run_dir, preflight


def test_resume_rejects_changed_example_content_before_mixing_predictions(tmp_path):
    config, bundle, run_dir, preflight = interrupted_prediction_run(tmp_path)
    original_manifest = (run_dir.parent / "split_manifest.json").read_text()
    predictions_before = (run_dir / "predictions.jsonl").read_text()
    bundle.program = FakeProgram()
    bundle.test[0]["problem"] = "changed-after-interruption"

    resumed = run_experiment(
        config,
        roles=FakeRoles(),
        loader=lambda name, config: bundle,
        preflight=preflight,
    )

    assert resumed.results[0]["error_type"] == "ResumeError"
    assert (run_dir.parent / "split_manifest.json").read_text() == original_manifest
    assert (run_dir / "predictions.jsonl").read_text() == predictions_before


def test_resume_rejects_duplicate_prediction_records(tmp_path):
    config, bundle, run_dir, preflight = interrupted_prediction_run(tmp_path)
    with (run_dir / "predictions.jsonl").open("a") as stream:
        stream.write((run_dir / "predictions.jsonl").read_text())
    bundle.program = FakeProgram()

    resumed = run_experiment(
        config,
        roles=FakeRoles(),
        loader=lambda name, config: bundle,
        preflight=preflight,
    )

    assert resumed.results[0]["error_type"] == "ResumeError"
    assert resumed.results[0]["status"] == "failed"


def test_logging_boundary_redacts_configured_credentials(tmp_path):
    from gepa_repro.upstream import JSONLLogger

    secret = "server-echoed-api-key"
    logger = JSONLLogger(tmp_path / "run_log.jsonl")
    logger.redactions = [secret]

    logger.log(f"server rejected Authorization: Bearer {secret}")
    logger.log(ValueError(f"response body leaked {secret}"))

    persisted = (tmp_path / "run_log.jsonl").read_text()
    assert secret not in persisted
    assert "***REDACTED***" in persisted
    assert json.loads(persisted.splitlines()[0])["message"]
