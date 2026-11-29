# Separate Reflection Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add an independently configured reflection model/endpoint while preserving single-model YAML and task-model experiment semantics.

**Architecture:** `llm` remains the task profile and optional `reflection_llm` adds a second `LLMConfig`. Model construction, preflight, fingerprints, and usage are profile-aware; judge/untrusted remain attached to task and run directories remain task-model namespaced.

**Tech Stack:** Python 3.11, DSPy fork, httpx, PyYAML, pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-11-29-separate-reflection-model-design.md`

## Global Constraints

- No credentials in YAML or artifacts; only environment-variable names are persisted.
- Existing YAML without `reflection_llm` uses the same LM instance for task and reflection.
- PUPA judge and untrusted remain on task; task-model directory layout is unchanged.
- Do not change benchmark, optimizer, Pareto, merge, split, or budget behavior.
- Do not commit or push without a separate explicit request.

## Review Focus

- Missing reflection environment variables must fail before any task or reflection HTTP request; owned by Task 2.
- Reflection auth response/model errors must identify only sanitized failure types and never expose its key; owned by Task 2.
- Single-model fallback must remain identity-sharing and issue only one preflight request; owned by Tasks 1 and 2.
- Reflection-only config/endpoint changes must reject resume before metadata is overwritten; owned by Tasks 1 and 2.
- Custom reflection `max_tokens` and missing usage must reach the shared journal without estimating usage; owned by Task 3.

---

### Task 1: Typed reflection profile and independent LM roles

**Files:** Modify `src/gepa_repro/config.py`, `src/gepa_repro/models.py`, `tests/unit/test_config.py`, `tests/unit/test_models.py`.

**Interfaces:**
- Produces `AppConfig.reflection_llm: LLMConfig | None`.
- Produces `resolve_base_url(config, environ=None, llm_config=None)` and `resolve_api_key(config, environ=None, llm_config=None)`.
- Produces `ModelRoles(task, reflection)`; `judge` and `untrusted` remain task properties.

- [x] Write config tests proving omitted reflection is `None`, independent reflection fields load, unknown reflection fields fail, and defaults are `GEPA_REFLECTION_BASE_URL`/`GEPA_REFLECTION_API_KEY` with standard decoding defaults.
- [x] Run `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests/unit/test_config.py -q` and observe the new reflection assertions fail.
- [x] Implement `reflection_llm` parsing/validation with `model` required and `LLMConfig.validate(label="llm")` so errors identify `llm` versus `reflection_llm`; include the profile in `redacted_config` via the existing dataclass path.
- [x] Add model tests asserting separate names/endpoints/keys/decoding, task-owned judge/untrusted, credential-safe `public_dict()`, and identity fallback when reflection is omitted.
- [x] Run the new model tests and observe failure because `ModelRoles.reflection` remains a task property.
- [x] Refactor environment helpers to accept an optional `LLMConfig`, preserve existing task-call signatures, construct two `ArtifactLM` instances only when reflection is configured, and preserve task public metadata while adding credential-safe reflection metadata.
- [x] Run `tests/unit/test_config.py` and `tests/unit/test_models.py`; expect all to pass.

### Task 2: Two-profile preflight and resume fingerprints

**Files:** Modify `src/gepa_repro/preflight.py`, `src/gepa_repro/storage.py`, `src/gepa_repro/runner.py`, `tests/unit/test_preflight.py`, `tests/integration/test_preflight.py`, `tests/unit/test_storage.py`.

**Interfaces:**
- Keeps `check_llm(roles)` task-compatible and allows `check_llm(roles, lm=...)` for reflection.
- `validate_environment` preserves its old single-model mapping and adds `environment["reflection"]` only when configured.
- `run_preflight` keeps `completion` for task and adds `reflection_completion` when a distinct effective profile is checked.
- `create_run(config, base_url=None, reflection_base_url=None)` fingerprints both URLs.

- [x] Add fake-server tests with two URLs serving different model names; assert each gets its own model/key/max_tokens and reports its own completion. Cover identical-profile one-request behavior, missing reflection env with zero HTTP calls, and reflection auth/model failure without key output.
- [x] Run the focused preflight tests and observe missing reflection requests/validation.
- [x] Implement profile-aware environment reporting and preflight. Compare effective endpoint/model/key/decoding values to avoid duplicate checks only when they are identical; do not persist compared secrets.
- [x] Add a storage test proving reflection-only base-URL change raises `ResumeError` and leaves the original `runtime.reflection_base_url` unchanged.
- [x] Run the new storage test and observe missing `reflection_base_url` support.
- [x] Add `reflection_base_url` to config fingerprints/resolved runtime metadata and read `environment["reflection"]["base_url"]` in `run_experiment` without changing the old single-model fallback.
- [x] Run all preflight/storage tests; expect all to pass.

### Task 3: Reflection invocation, usage, examples, and documentation

**Files:** Modify `src/gepa_repro/runner.py`, `src/gepa_artifact/gepa/instruction_proposal.py`, `src/gepa_artifact/UPSTREAM.json`, `configs/paper.yaml`, `configs/smoke.yaml`, `README.md`, `tests/integration/test_usage_resume.py`, `tests/contract/test_pupa_injection.py`, `tests/integration/test_runner.py`.

**Interfaces:**
- Both `roles.task` and `roles.reflection` use the existing per-variant `_UsageSink`.
- `call_lm_and_extract_response(..., lm, ...)` uses the LM's configured token limit instead of overriding it.

- [x] Add a runner integration test whose optimizer calls `roles.reflection` and final evaluation calls task, using separate fake servers; assert model/auth routing, `teacher_lm is roles.reflection`, task judge/untrusted identity, and cumulative two-profile usage.
- [x] Add a direct reflection-call test proving custom `max_tokens` is not overwritten and missing usage remains `None`.
- [x] Run the new tests and observe the unrecorded reflection usage and forced token limit.
- [x] Attach one synchronized usage sink to both LMs, retaining FakeRole compatibility and task-only evaluation semantics. Remove only the reflection call's explicit `max_tokens=16384` override and record the local upstream change.
- [x] Add active `reflection_llm` examples to both YAML files and document task/reflection environment exports, fallback behavior, preflight, usage, and new-run-name requirements.
- [x] Run the focused runner/usage/reflection tests; expect all to pass.
- [x] Run `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q` and `.venv/bin/python -m ruff check .`; expect all tests and lint to pass.
- [x] Request one fresh-context whole-change review. Report real API experiments as not executed; leave the worktree uncommitted for the user's integration decision.
