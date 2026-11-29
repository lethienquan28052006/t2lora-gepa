import copy
import json
from pathlib import Path

import pytest
import yaml

from gepa_repro.config import LLMConfig, load_config
from gepa_repro.storage import (
    ResumeError,
    append_jsonl,
    assert_no_secrets,
    create_run,
    load_completed_work,
    read_jsonl,
    write_json_atomic,
)


def make_config(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "resume",
        "mode": "smoke",
        "output_dir": str(tmp_path / "runs"),
        "benchmarks": ["aime_2025", "pupa"],
        "llm": {"model": "org/served-model"},
    }))
    return load_config(path, environ={})


def test_atomic_json_replacement_and_append_only_records(tmp_path):
    target = tmp_path / "nested" / "state.json"
    write_json_atomic(target, {"version": 1})
    write_json_atomic(target, {"version": 2})

    assert json.loads(target.read_text()) == {"version": 2}
    assert list(target.parent.iterdir()) == [target]

    records = tmp_path / "records.jsonl"
    append_jsonl(records, {"id": 1, "score": 0.5})
    append_jsonl(records, {"id": 2, "score": None})

    assert read_jsonl(records) == [{"id": 1, "score": 0.5}, {"id": 2, "score": None}]


def test_unterminated_torn_final_jsonl_record_is_quarantined_for_resume(tmp_path):
    records = tmp_path / "records.jsonl"
    append_jsonl(records, {"id": "complete"})
    with records.open("a") as stream:
        stream.write('{"id": "cut-off"')

    assert read_jsonl(records) == [{"id": "complete"}]
    quarantined = list(tmp_path.glob("records.jsonl.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text() == '{"id": "cut-off"'
    assert records.read_text() == '{"id":"complete"}\n'


def test_malformed_completed_jsonl_record_is_not_recovered(tmp_path):
    records = tmp_path / "records.jsonl"
    append_jsonl(records, {"id": "complete"})
    with records.open("a") as stream:
        stream.write('{"id": malformed}\n')
    append_jsonl(records, {"id": "later"})

    with pytest.raises(ResumeError, match="line 2"):
        read_jsonl(records)
    assert not list(tmp_path.glob("records.jsonl.corrupt-*"))


def test_run_layout_and_only_completed_variants_resume(tmp_path):
    context = create_run(make_config(tmp_path))
    expected = (
        tmp_path / "runs" / "resume" / "aime_2025" / "org__served-model" / "seed_0" / "gepa"
    )

    assert context.variant_dir("aime_2025", "gepa") == expected
    write_json_atomic(expected / "status.json", {"status": "completed", "score": 0.25})
    running = context.variant_dir("pupa", "gepa")
    write_json_atomic(running / "status.json", {"status": "running"})

    assert load_completed_work(context) == {
        ("aime_2025", "gepa"): {"status": "completed", "score": 0.25}
    }


def test_changed_model_or_protocol_config_cannot_resume_an_existing_run(tmp_path):
    config = make_config(tmp_path)
    context = create_run(config)

    with pytest.raises(ResumeError, match="fingerprint"):
        changed = make_config(tmp_path)
        changed.llm.model = "different-model"
        create_run(changed)

    assert json.loads((context.root / "config.resolved.json").read_text())["llm"]["model"] == "org/served-model"


def test_changed_endpoint_cannot_resume_or_overwrite_resolved_metadata(tmp_path):
    config = make_config(tmp_path)
    context = create_run(config, base_url="https://first.example/v1")

    with pytest.raises(ResumeError, match="fingerprint"):
        create_run(config, base_url="https://second.example/v1")

    metadata = json.loads((context.root / "config.resolved.json").read_text())
    assert metadata["runtime"]["base_url"] == "https://first.example/v1"


def test_reflection_only_model_or_endpoint_change_cannot_resume(tmp_path):
    config = make_config(tmp_path)
    config.reflection_llm = LLMConfig(model="teacher-model")
    context = create_run(
        config,
        base_url="https://task.example/v1",
        reflection_base_url="https://teacher-one.example/v1",
    )

    changed_model = copy.deepcopy(config)
    changed_model.reflection_llm.model = "different-teacher"
    with pytest.raises(ResumeError, match="fingerprint"):
        create_run(
            changed_model,
            base_url="https://task.example/v1",
            reflection_base_url="https://teacher-one.example/v1",
        )
    with pytest.raises(ResumeError, match="fingerprint"):
        create_run(
            config,
            base_url="https://task.example/v1",
            reflection_base_url="https://teacher-two.example/v1",
        )

    metadata = json.loads((context.root / "config.resolved.json").read_text())
    assert metadata["runtime"]["reflection_base_url"] == "https://teacher-one.example/v1"


def test_redacted_metadata_neutralizes_secret_shaped_values(tmp_path):
    secret = "extremely-private-api-key"
    config = make_config(tmp_path)
    config.extra = {"nested": {"api_key": secret}}

    context = create_run(config)

    metadata = (context.root / "config.resolved.json").read_text()
    assert secret not in metadata
    assert "***REDACTED***" in metadata
    assert_no_secrets(context.root, [secret])


def test_secret_scan_refinds_a_credential_accidentally_written_to_artifacts(tmp_path):
    target = tmp_path / "bad.json"
    target.write_text('{"api_key": "do-not-store"}')

    with pytest.raises(ResumeError, match="credential"):
        assert_no_secrets(tmp_path, ["do-not-store"])
