# Separate Reflection Model Design

## Intent

Allow GEPA reflection to use a different served model and OpenAI-compatible endpoint from the task/training model. Credentials remain outside YAML.

## Goals

- `llm` configures the task/training model.
- Optional top-level `reflection_llm` configures an independent reflection model.
- Each profile has its own model, base-URL environment variable, API-key environment variable, temperature, token limit, cache, and retry settings.
- Preflight validates every distinct configured profile before optimization.
- Run fingerprints reject task or reflection model/endpoint changes on resume.
- Usage includes both task and reflection calls without persisting credentials or prompts.
- Existing single-model YAML remains valid and behaviorally unchanged.

## Non-goals / anti-goals

- Do not separate PUPA judge or untrusted roles from the task model in this change.
- Do not put API keys or resolved credentials in YAML/artifacts.
- Do not change the task-model run-directory layout.
- Do not start or manage model servers.
- Do not change optimization, benchmark, Pareto, merge, or metric-budget semantics.

## Approaches

### Selected: independent `reflection_llm` profile

```yaml
llm:
  model: task-model
  base_url_env: GEPA_LLM_BASE_URL
  api_key_env: GEPA_LLM_API_KEY

reflection_llm:
  model: reflection-model
  base_url_env: GEPA_REFLECTION_BASE_URL
  api_key_env: GEPA_REFLECTION_API_KEY
```

A reflection profile requires `model`; unspecified fields use normal LM defaults, with reflection-specific environment names shown above. Equivalent endpoints/keys can be configured by assigning the same environment values. Omitting `reflection_llm` retains the exact same LM instance for task and reflection.

This is more configuration than a reflection-model-name-only field, but it supports the user's selected requirement for separate endpoints, keys, and decoding settings.

### Rejected: `reflection_model` name only

Simpler, but forces both roles onto one endpoint, key, and decoding profile. It cannot support independently served models.

## Decisions

- `ModelRoles` stores task and reflection LMs; judge and untrusted still resolve to task.
- The existing task preflight response structure remains for compatibility, with additional reflection environment/completion fields. Identical effective profiles are checked once.
- Fingerprint metadata includes both non-secret resolved base URLs and both redacted profiles.
- Both LM instances share the variant's synchronized credential-free usage sink. JSONL records contain only usage, cost, and call identity.
- Remove the upstream reflection-time `max_tokens=16384` call override so the configured reflection profile is honored; paper defaults remain 16384.
- Example YAML documents the two profiles and reflection environment names.
- Tests cover independent wiring, single-model fallback, two-server preflight/auth/model checks, reflection decoding, usage aggregation, and endpoint-change resume rejection.
- No git commit or push is included without a separate explicit request.

## Builder scope

Modify config/model/preflight/storage/runner adapters, reflection invocation, example YAML, README, and focused unit/integration tests. Keep all other runtime and benchmark code unchanged.
