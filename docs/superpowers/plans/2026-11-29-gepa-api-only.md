# GEPA API-Only Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build an API-only GEPA reproduction runner for AIME-2025, LiveBench-Math, IFBench, and PUPA using the pinned official artifact.

**Architecture:** Keep upstream optimizer and benchmark logic in `src/gepa_artifact`; put config, model wiring, dataset manifests, preflight, storage, orchestration, CLI, and reporting in `src/gepa_repro`. Replace rather than extend the current self-host T2L runtime.

**Tech Stack:** Python 3.11, pinned DSPy fork, datasets, PyYAML, httpx, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-11-29-gepa-api-only-design.md`

## Global Constraints

- Four benchmarks only; budgets AIME=1839, LiveBench-Math=1839, IFBench=3593, PUPA=2426.
- Seed 0; variants baseline/gepa/gepa_merge; minibatch 3 and max 5 merges.
- No HotpotQA, HoVer, ColBERT, GRPO, vLLM, Arbor, or required W&B.
- One OpenAI-compatible LLM profile feeds task/reflection/judge/untrusted by default.
- Never persist secrets; never expose test data to optimization; do not fabricate usage or costs.
- Do not perform git mutations without separate user approval.

## Review Focus

- Malformed endpoint URLs and missing environment variables must fail before optimization (Task 2 tests).
- Mutable LiveBench data must not silently masquerade as a paper snapshot (Task 3 tests).
- Interrupted appends and changed fingerprints must not corrupt or wrongly resume runs (Task 4 tests).
- PUPA role wiring must not leak private queries to a different role than configured (Task 6 tests).
- Fake-LLM tests must verify test-set isolation and budget accounting rather than only result presence (Task 6 tests).

---

### Task 1: Selected upstream snapshot and package skeleton

**Files:** Create `src/gepa_artifact/**`, `src/gepa_repro/__init__.py`, `tests/contract/test_upstream_scope.py`; modify `pyproject.toml`.

- [x] Write failing imports/scope tests for the four selected packages, GEPA defaults, and absence of excluded runtime.
- [x] Run the focused tests and verify failure because the new packages do not exist.
- [x] Vendor only the required source/licenses/provenance, make W&B optional, and update package metadata.
- [x] Run focused tests and import checks.

### Task 2: Typed config and LM role construction

**Files:** Create `configs/paper.yaml`, `src/gepa_repro/config.py`, `src/gepa_repro/models.py`, `tests/unit/test_config.py`, `tests/unit/test_models.py`.

**Interfaces:** `load_config(path)->AppConfig`, `resolve_api_key(config,environ)->str`, `redacted_config(config)->dict`, `build_lms(config)->ModelRoles`, `normalize_base_url(url)->str`.

- [x] Add failing tests for role sharing, URL normalization, missing key/model, paper budgets, and recursive secret redaction.
- [x] Implement the typed loader and LM factory with the exact four benchmark budgets and decoding defaults.
- [x] Run both test files.

### Task 3: Dataset registry and frozen split manifests

**Files:** Create `src/gepa_repro/datasets.py`, `src/gepa_repro/provenance.py`, `tests/contract/test_benchmark_splits.py`.

**Interfaces:** `load_benchmark(name,config)->BenchmarkBundle`, `build_split_manifest(bundle)->dict`, `assert_paper_split(name,bundle)->None`.

- [x] Add fixture-backed failing tests for AIME/IFBench/PUPA sizes, AIME occurrence IDs, split isolation, and mandatory LiveBench revision.
- [x] Implement registry and manifests while delegating upstream loaders and limiting smoke splits to two items.
- [x] Run focused contracts without network access.

### Task 4: Storage, provenance, and resume

**Files:** Create `src/gepa_repro/storage.py`, `tests/unit/test_storage.py`.

**Interfaces:** `create_run(config)->RunContext`, `append_jsonl(path,record)`, `write_json_atomic(path,value)`, `load_completed_work(context)`.

- [x] Add failing tests for atomic writes, resumable records, completed variants, fingerprint changes, and secret scanning.
- [x] Implement namespaced run directories and metadata writes.
- [x] Run storage tests.

### Task 5: API preflight

**Files:** Create `src/gepa_repro/preflight.py`, `tests/unit/test_preflight.py`, `tests/integration/test_preflight.py`.

**Interfaces:** `validate_environment(config)`, `check_llm(roles)`, `run_preflight(config)`.

- [x] Add failing tests using a real local fake HTTP server for auth/model/response checks and absent usage.
- [x] Implement one small completion request and a structured report without automatic model or decoding changes.
- [x] Run focused tests.

### Task 6: Baseline/GEPA/merge orchestration and role injection

**Files:** Create `src/gepa_repro/runner.py`, `src/gepa_repro/upstream.py`; patch PUPA factories in `src/gepa_artifact`; create `tests/integration/test_runner.py`.

**Interfaces:** `run_experiment(config)->RunSummary`, `run_baseline(...)`, `run_gepa(...,merge:bool)`, `evaluate_test(...)`.

- [x] Add failing fake-LM tests for baseline→optimize→test ordering, test isolation, merge flag, per-benchmark cap, PUPA roles, and per-benchmark failure persistence.
- [x] Implement optimization and final evaluation with checkpoint/resume.
- [x] Run focused integration tests.

### Task 7: CLI, reporting, scripts, and documentation

**Files:** Create `src/gepa_repro/cli.py`, `src/gepa_repro/reporting.py`, `scripts/run.py`, `scripts/summarize.py`; rewrite `README.md`; add `tests/unit/test_reporting.py`, `tests/integration/test_cli.py`.

- [x] Add failing tests for validate/run/summarize commands and required summary columns/status metadata.
- [x] Implement console entry points and custom-model reference report.
- [x] Run focused CLI/report tests.

### Task 8: Full offline verification and acceptance handoff

- [x] Remove obsolete self-host runtime/tests after their replacements pass.
- [x] Run `python -m pytest` and `python -m ruff check .`.
- [x] Run four fake-server smoke workflows and kill/resume one.
- [x] Report real API/full-budget runs as not executed unless credentials were explicitly provided and used.
