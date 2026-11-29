import importlib
import importlib.util
import inspect
from pathlib import Path


def test_selected_benchmark_packages_import_without_local_model_server():
    modules = [
        "gepa_artifact.benchmarks.AIME",
        "gepa_artifact.benchmarks.IFBench",
        "gepa_artifact.benchmarks.livebench_math",
        "gepa_artifact.benchmarks.papillon",
    ]
    for module in modules:
        assert importlib.import_module(module) is not None


def test_gepa_paper_defaults():
    from gepa_artifact.gepa.gepa import GEPA

    parameters = inspect.signature(GEPA.__init__).parameters
    assert parameters["num_dspy_examples_per_gepa_step"].default == 3
    assert parameters["max_merge_invocations"].default == 5
    assert parameters["use_merge"].default is False
    assert parameters["seed"].default == 0


def test_legacy_local_serving_and_retrieval_runtime_is_removed():
    root = Path(__file__).parents[2]

    assert importlib.util.find_spec("t2lgepa") is None
    assert not (root / "vendor" / "text-to-lora").exists()
    assert not (root / ".gitmodules").exists()
    assert (root / ".env.example").is_file()
    if (root / "configs").exists():
        assert not list((root / "configs").glob("*.yaml"))
    script_names = {path.name for path in (root / "scripts").iterdir()}
    assert "run_grid.py" not in script_names
    assert "build_serve_config.py" not in script_names

    benchmarks = root / "src" / "gepa_artifact" / "benchmarks"
    assert {path.name for path in benchmarks.iterdir() if path.is_dir() and path.name != "__pycache__"} == {
        "AIME", "IFBench", "livebench_math", "papillon"
    }
    project = (root / "pyproject.toml").read_text().lower()
    for excluded in ("vllm", "arbor", "torch", "fastapi", "bm25s", "colbert"):
        assert excluded not in project
