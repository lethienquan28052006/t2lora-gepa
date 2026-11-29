# GEPA API-only reproduction

A configuration-driven reproduction of the paper's GEPA experiments using the official research
artifact. This repository talks to **existing OpenAI-compatible servers**; it does not start or
manage model servers and does not use GPUs, vLLM, Arbor, LoRA, or the former T2L runtime.

## Scope

- Benchmarks: **AIME-2025, LiveBench-Math, IFBench, PUPA**.
- Variants: **baseline, gepa, gepa_merge**, seed `0`.
- Task and reflection can use independent model/endpoint profiles; judge and untrusted use task.
- Protocol source: `gepa-artifact` commit
  [`cbefbc1aa0f43dd39874ec4bf42211365dbda42e`](https://github.com/gepa-ai/gepa-artifact/tree/cbefbc1aa0f43dd39874ec4bf42211365dbda42e)
  with DSPy fork commit `62dc3b634d7dc0c4889abcf905cb4c391ea6b396`.
- Paper metric-call budgets: AIME `1839`, LiveBench-Math `1839`, IFBench `3593`, PUPA `2426`;
  minibatch size `3`, at most `5` merge invocations, validation-tracked Pareto selection.

Published paper scores are not acceptance thresholds for an arbitrary served model. PUPA uses a
custom single-model setup: trusted and untrusted calls have no real trust boundary.

## Install

Use Python 3.11 and a virtual environment in the checkout:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m spacy download en_core_web_sm
mkdir -p .cache/nltk_data
NLTK_DATA="$PWD/.cache/nltk_data" .venv/bin/python -c \
  "import nltk; [nltk.download(x, download_dir='.cache/nltk_data') for x in ['punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger_eng']]"
```

`uv sync --extra dev` and the `uv run` equivalents below work when `uv` is installed. Dependencies
and the two upstream revisions are pinned in `pyproject.toml`; provenance is also stored in
`src/gepa_artifact/UPSTREAM.json`.

## Configure the API

Do not put credentials in YAML. Set task/reflection endpoints and keys in the environment, and edit
`llm.model` plus `reflection_llm.model` in `configs/paper.yaml` or `configs/smoke.yaml` to match the
served model names:

```bash
export GEPA_LLM_BASE_URL='https://task-server.example/v1'
export GEPA_LLM_API_KEY='task-secret'
export GEPA_REFLECTION_BASE_URL='https://reflection-server.example/v1'
export GEPA_REFLECTION_API_KEY='reflection-secret'
export NLTK_DATA="$PWD/.cache/nltk_data"
```

To use one model for every role, omit the entire `reflection_llm` block; the task LM instance is
then reused for reflection. Judge and untrusted always use `llm`. Reflection has independent
`temperature`, `max_tokens`, `cache`, and `num_retries` fields in its YAML profile.

The URLs must be absolute HTTP(S) API roots ending before `/chat/completions`. Trailing slashes
are normalized. The runner never adds a provider-specific deployment or changes the requested
model/decoding settings. Usage combines task and reflection calls; missing usage on either profile
is retained as unknown.

Validate YAML, environment, authentication, served model names, and a small completion for each
distinct effective profile:

```bash
uv run gepa-repro validate --config configs/smoke.yaml
# without uv:
.venv/bin/gepa-repro validate --config configs/smoke.yaml
```

## Run

```bash
# Low-cost wiring check: two items per split and a small optimization cap.
uv run gepa-repro run --config configs/smoke.yaml

# Paper protocol using the frozen LiveBench revision in the YAML.
uv run gepa-repro run --config configs/paper.yaml

# Regenerate CSV/Markdown/JSON reports without contacting the API.
uv run gepa-repro summarize --run-dir runs/paper
```

AIME and PUPA data are fetched from their upstream Hugging Face datasets; IFBench data is vendored.
LiveBench paper mode refuses to run without an explicit dataset revision. Smoke mode is **not
paper-comparable**. The test set is withheld until optimization is complete; GEPA receives only
train and validation examples.

Run the same command after interruption to resume. Completed variants are skipped, and changed
config/model/upstream fingerprints are rejected instead of being mixed into an old run. Use a new
`run_name` for a new configuration.

## Artifacts

```text
runs/<run_name>/
  config.resolved.json       # redacted; no API key
  provenance.json
  preflight.json
  summary.json
  report.{json,csv,md}
  <benchmark>/<model>/seed_0/
    split_manifest.json
    <variant>/
      status.json
      predictions.jsonl
      evaluation.json
      usage.json               # cumulative across resume attempts
      usage.jsonl              # credential-free per-response usage journal
      optimized_program/
      candidates.json        # GEPA variants, when optimization produced state
      pareto.json
      gepa_state.bin         # compatibility link to active native state
      prog_candidates/       # compatibility link to active candidates
      native_checkpoint.json # atomic active-generation pointer
      run_log.jsonl
```

JSON files are replaced atomically and prediction records are append-only. Split manifests and
prediction example hashes are checked before resume; endpoint/config/upstream changes are rejected.
A torn final JSONL write is quarantined, and native GEPA checkpoints retain a previous complete
generation. Missing API usage is reported as null rather than estimated. Failed variants preserve
structured status without raw server error bodies or credentials.

## Tests

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

Tests use local fixtures, fake models, and a local fake OpenAI-compatible server. Real API and full
paper-budget runs are opt-in and require the environment variables above.
