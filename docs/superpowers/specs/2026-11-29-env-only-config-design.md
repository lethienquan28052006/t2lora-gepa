# Env-Only Experiment Configuration Design

## Intent

Replace YAML-based CLI configuration with one `.env` file so users configure models, endpoints, credentials, and experiment scope without repeating `export` commands or editing YAML.

## Goals

- CLI defaults to `.env`, with optional `--env-file PATH`.
- One file controls run name, paper/smoke mode, benchmarks, variants, task/reflection models, endpoints, keys, decoding, and smoke limits.
- Commit only `.env.example`; add `.env` and `.env.*` except examples to `.gitignore`.
- Create a local placeholder `.env` for the user, never actual credentials.
- Preserve existing typed `AppConfig`, redacted artifacts, preflight, fingerprints, usage, reporting, optimizer, budgets, and run layout.
- Preserve `GEPA_LIVEBENCH_REVISION` requirement in paper mode and seed 0 constraint.
- Empty `GEPA_REFLECTION_MODEL` reuses the task LM.

## Non-goals / anti-goals

- No credentials in committed files or artifacts.
- No new model-server management or changes to metrics/optimization.
- No automatic real API run, commit, or push without a separate request.
- Do not fabricate values when required task model/URL/key variables are missing.

## Approaches

### Selected: environment-to-AppConfig adapter

`src/gepa_repro/env_config.py` parses dotenv values and constructs the existing typed config. The CLI loads an immutable environment mapping and passes it through preflight/runner/build_lms. Process environment wins over file values for ad-hoc overrides. Existing `load_config` remains as an internal compatibility API, but shipped YAML files and the public `--config` workflow are removed.

This preserves the tested experiment core while replacing only the user-facing configuration boundary.

### Rejected: dotenv only for connection secrets

Smaller, but still requires YAML edits for model names and protocol scope and therefore does not meet the selected no-YAML workflow.

## Decisions

- `.env.example` is the authoritative example; the ignored `.env` starts with placeholder values only.
- Variables use direct names such as `GEPA_RUN_NAME`, `GEPA_MODE`, `GEPA_BENCHMARKS`, `GEPA_VARIANTS`, `GEPA_LLM_MODEL`, and `GEPA_REFLECTION_MODEL`.
- Lists are comma separated. Numeric/boolean fields are validated and receive current defaults when omitted.
- Existing `LLMConfig.base_url_env`/`api_key_env` fields remain internal names (`GEPA_LLM_*` or `GEPA_REFLECTION_*`), so resolved artifacts still never contain direct secret values.
- The environment parser handles blank lines, comments, `export ` prefixes, and quoted values; malformed lines/variable names fail with concise `ConfigError` diagnostics.
- CLI `validate` and `run` accept optional `--env-file`, defaulting to `.env`; `summarize` remains unchanged. Shell wrappers follow the same convention.
- Example YAML and YAML-only README instructions are removed. Tests construct their existing configs through compatibility helpers or the new environment path.
- No git commit/push is included without separate explicit approval.

## Builder scope

Add dotenv adapter/tests, update CLI wrappers/docs/gitignore/example files, delete shipped YAML, and run all existing unit/integration/contract tests plus two-profile fake-server CLI validation. No real API execution.
