# Env-Only Experiment Configuration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Replace the public YAML workflow with one ignored `.env` file controlling the complete experiment and both LLM profiles.

**Architecture:** A dotenv adapter parses file values, overlays process-environment overrides, converts typed values into a raw config mapping, and reuses one central AppConfig validator. CLI passes the merged environment through preflight and runner so direct secrets never enter config artifacts.

**Tech Stack:** Python 3.11 standard library dotenv parser, existing dataclasses/PyYAML compatibility API, httpx, pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-11-29-env-only-config-design.md`

## Global Constraints

- Commit only `.env.example`; ignore `.env` and other non-example dotenv files.
- No real credentials or resolved secret values in committed files/artifacts.
- Seed 0, paper budgets/splits, LiveBench revision requirement, task-model run layout, and optimizer behavior are unchanged.
- Empty reflection model reuses task; judge/untrusted remain task-owned.
- Keep `load_config` as an internal compatibility API and `summarize` unchanged.
- Do not commit/push without separate explicit approval.

## Review Focus

- Local `.env` secrets must be ignored while `.env.example` remains trackable; owned by Task 1.
- Quoted values, comments, `export ` prefixes, and malformed assignments must not silently mutate credentials/settings; owned by Task 1.
- Process environment must override file values while preflight errors still precede HTTP; owned by Tasks 1 and 2.
- Required task fields, invalid lists/numbers/booleans, paper LiveBench revision, and non-zero seeds must produce `ConfigError`; owned by Task 1.
- Direct dotenv secrets must remain out of `redacted_config`, CLI errors, preflight reports, and resolved artifacts; owned by Tasks 1 and 2.

---

### Task 1: Dotenv parser, shared validation, and safe template

**Files:** Create `src/gepa_repro/env_config.py`, `tests/unit/test_env_config.py`, `.env.example`, `.env`; modify `src/gepa_repro/config.py`, `.gitignore`.

**Interfaces:**
- `load_env(path=".env", environ=None) -> tuple[AppConfig, dict[str, str]]`.
- `config_from_raw(raw: Mapping) -> AppConfig` centralizes existing raw-config validation.
- File values win only when a key is absent from the supplied process environment.

- [x] Add failing parser tests for complete paper/smoke settings, comments/blank lines/`export `/quoted values, process overrides, missing files/required fields, malformed assignments/names, invalid lists/booleans/numbers/seed, optional reflection, and redacted config excluding direct endpoint/key values.
- [x] Run `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests/unit/test_env_config.py -q` and observe missing `env_config` failure.
- [x] Extract the existing raw `AppConfig` construction from `load_config` into `config_from_raw` without changing its behavior; implement dotenv parsing and raw conversion with comma-separated lists and strict int/float/bool helpers.
- [x] Define full variable mappings for run/output/scope, task/reflection model/environment names/decoding, LiveBench revision, and smoke limits; require task model while resolving URL/key requirements at the existing preflight boundary.
- [x] Add `.env` plus `.env.*` ignore rules with exceptions for `*.example`; create `.env.example` and the same placeholder-only local `.env` containing `GEPA_MODE=smoke`, all current benchmarks/variants, seed 0, output runs, both profiles, current smoke limits, and the pinned LiveBench revision.
- [x] Add tests that Git ignore check excludes local `.env`, template remains includable, and repository example contains no real-looking credential assignments.
- [x] Run dotenv and existing config tests; expect all to pass.

### Task 2: Env-only CLI and wrappers

**Files:** Modify `src/gepa_repro/cli.py`, `tests/integration/test_cli.py`, `tests/integration/test_preflight.py`.

**Interfaces:**
- `validate [--env-file PATH]` and `run [--env-file PATH]`, default `.env`.
- CLI obtains `(config, environment) = load_env(...)` and calls `run_preflight(config, environment)` and `run_experiment(config, environ=environment)`.

- [x] Rewrite CLI tests to call validation/run without `--config`, assert the exact loaded model and merged environment are passed downstream, and prove a non-default `--env-file` works.
- [x] Add a two-fake-server dotenv preflight test covering task/reflection model/key routing and missing-variable-before-HTTP behavior through the CLI boundary.
- [x] Run the new CLI tests and observe rejected/ignored dotenv arguments and old downstream signatures.
- [x] Replace `--config` with `--env-file` for validate/run, load once per invocation, pass merged values through all calls, keep summarize unchanged, and preserve exit codes/sanitized errors.
- [x] Keep `scripts/run.py` forwarding arguments unchanged and update/copy CLI wrapper tests as needed so `scripts/summarize.py` behavior is untouched.
- [x] Run CLI/preflight integration tests; expect all to pass.

### Task 3: YAML removal, documentation, and acceptance

**Files:** Delete `configs/paper.yaml`, `configs/smoke.yaml`; modify `README.md`, `tests/unit/test_config.py`, `tests/contract/test_upstream_scope.py`, `docs/superpowers/specs/2026-11-29-env-only-config-design.md` implementation note if needed.

**Interfaces:** `.env.example` is the only shipped experiment template; `load_config` remains internal compatibility only.

- [x] Update repository-template/config contract tests to use `.env.example` for canonical scope, paper conversion, pinned revision, decoding defaults, and removal of shipped YAML before deleting the files; run them RED before cleanup.
- [x] Remove YAML files and rewrite run/validate/resume/artifact/tests documentation around `.env`, `--env-file`, process overrides, one-model fallback, and secret-ignore rules without claiming real API execution.
- [x] Grep active docs/tests for stale `--config` and `configs/paper.yaml`/`configs/smoke.yaml` references; retain only explicit compatibility documentation where intentional.
- [x] Run `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q` and `.venv/bin/python -m ruff check .`; expect all tests and lint to pass.
- [x] Verify `.env` is ignored and absent from staged/tracked files; request a fresh-context whole-change review and leave real API runs/commit/push unexecuted unless separately requested.
