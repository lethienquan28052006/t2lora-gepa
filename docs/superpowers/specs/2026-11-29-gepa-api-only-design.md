# GEPA API-Only Reproduction Design

## Intent

Reproduce the paper's GEPA optimization protocol with the official research artifact while replacing local model-serving infrastructure with one user-provided OpenAI-compatible endpoint. The current T2L/Mistral runtime is removed from the active path so a later T2L refactor cannot change the GEPA reproduction protocol.

## Goals

- Run `baseline`, `gepa`, and `gepa_merge` with seed 0 on AIME-2025, LiveBench-Math, IFBench, and PUPA.
- Preserve the artifact programs, metrics, feedback, split logic, and per-benchmark budgets.
- Configure one served model and use it for task, reflection, judge, and untrusted roles by default; retain separate role bindings.
- Store complete local artifacts with resolved-but-redacted config, provenance, split manifests, candidates, reflections, scores, predictions, usage, and summaries.
- Support offline tests, low-cost smoke runs, validation, and safe resume.

## Non-goals

- HotpotQA, HoVer, ColBERT retrieval, GRPO, MIPROv2, Trace, TextGrad, T2L, vLLM, and Arbor.
- Reproducing the exact two paper models or treating published scores as pass/fail thresholds.
- Starting or managing the user's model server.
- Requiring W&B.

## Constraints

- Python >=3.11,<3.12.
- Artifact commit `cbefbc1aa0f43dd39874ec4bf42211365dbda42e`.
- DSPy `gepa_study` commit `62dc3b634d7dc0c4889abcf905cb4c391ea6b396`.
- Per-benchmark `max_metric_calls`: AIME 1839, LiveBench-Math 1839, IFBench 3593, PUPA 2426.
- GEPA minibatch size 3, Pareto selection, validation tracking, and at most 5 merge invocations.
- API keys come only from named environment variables and never enter persisted config or logs.
- Test data is used only after optimization. Published scores are references, not quality gates.

## Approaches

1. **Selected:** wrapper around pinned official artifact. This minimizes protocol drift and limits changes to model injection, optional W&B, configuration, running, and storage.
2. Rejected for canonical reproduction: reimplement all benchmarks against the latest `gepa` package. This is easier to maintain but would not establish whether differences come from the algorithm or the port.
3. Rejected: run upstream unchanged. It lacks the requested unified config and remains coupled to local serving and W&B.

## Design

`src/gepa_artifact` contains only the selected upstream optimizer and four benchmarks plus provenance and license. `src/gepa_repro` owns typed config, DSPy LM construction, preflight, benchmark loading, storage, run orchestration, and reporting. YAML is the only user-facing configuration. Runs use `runs/<run-name>/<benchmark>/<model>/seed_0/<variant>/`; JSON writes are atomic, JSONL appends are resumable, and completed work is not silently repeated.

PUPA permits the same LLM in trusted and untrusted roles for this custom single-model setup, but reports mark that this does not reproduce a real trust boundary. LiveBench requires an explicit dataset revision in paper mode. Smoke mode limits every split to two examples, uses a small metric-call cap, and is marked not paper comparable.

## Builder Choices

- Vendor only the required upstream source rather than adding self-host submodules.
- Keep historical documents but rewrite active README and dependencies for the new runtime.
- Use fake models/local fixtures in normal tests; real API calls are opt-in integration checks.
- Missing API usage fields are persisted as null rather than estimated.
