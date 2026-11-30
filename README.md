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

## Configure the experiment

Copy the committed template to the ignored local file and replace its placeholders:

```bash
cp .env.example .env
export NLTK_DATA="$PWD/.cache/nltk_data"  # NLTK resource path, not an API setting
```

Edit `.env`:

```dotenv
GEPA_RUN_NAME=smoke
GEPA_MODE=smoke
GEPA_BENCHMARKS=aime_2025,livebench_math,ifbench,pupa
GEPA_VARIANTS=baseline,gepa,gepa_merge

GEPA_LLM_MODEL=your-task-model
GEPA_LLM_BASE_URL=https://task-server.example/v1
GEPA_LLM_API_KEY=your-task-secret
GEPA_REFLECTION_MODEL=your-reflection-model
GEPA_REFLECTION_BASE_URL=https://reflection-server.example/v1
GEPA_REFLECTION_API_KEY=your-reflection-secret
GEPA_LIVEBENCH_REVISION=bb66571c8ccf32d3df9e6f48b920d3770ff4aacb
```

`.env.example` also documents output directory, decoding, retry, evaluation concurrency, and
smoke-limit settings. `.env` is ignored by Git and is the default CLI input; use `--env-file PATH`
for another file. Existing process environment variables override corresponding file values. Set
`GEPA_REFLECTION_MODEL` empty to reuse the task LM for reflection. Judge and untrusted always use
the task profile.

URLs must be absolute HTTP(S) API roots ending before `/chat/completions`. Trailing slashes are
normalized. The runner never changes requested model/decoding settings. Usage combines task and
reflection calls; missing usage on either profile is retained as unknown.

Validate configuration, authentication, served model names, and a small completion for each
distinct effective profile, then run:

```bash
uv run gepa-repro validate                 # or .venv/bin/gepa-repro validate
uv run gepa-repro run                      # smoke defaults from .env
uv run gepa-repro run --env-file .env.custom
```

When using another filename or a file outside the checkout, remember that arbitrary custom paths are
not automatically ignored by Git. The documented `.env.*` names are ignored except example files.

For paper mode, set `GEPA_RUN_NAME=paper` and `GEPA_MODE=paper` before `run`; paper mode requires an
explicit LiveBench revision. Use a different run name when changing models, endpoints, or protocol.

Regenerate reports without contacting an API:

```bash
uv run gepa-repro summarize --run-dir runs/paper
```

AIME and PUPA data are fetched from their upstream Hugging Face datasets; IFBench data is vendored.
LiveBench paper mode refuses to run without an explicit dataset revision. Smoke mode is **not
paper-comparable**. The test set is withheld until optimization is complete; GEPA receives only
train and validation examples. GEPA rollout evaluation keeps up to `GEPA_NUM_THREADS` requests in
flight (default: CPU count); test-set scoring keeps up to `GEPA_EVAL_CONCURRENCY` (default `8`) and
checkpoints each completed prediction for resume.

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
