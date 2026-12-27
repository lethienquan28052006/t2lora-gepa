from typing import Any

from t2lgepa.tasks import gsm8k
from t2lgepa.tasks.choice import boolq, boolq_codes, hellaswag, winogrande

# Each has load, prompt, score, score_official and feedback.
TASKS: dict[str, Any] = {
    "gsm8k": gsm8k,
    "boolq": boolq,
    "boolq_codes": boolq_codes,
    "hellaswag": hellaswag,
    "winogrande": winogrande,
}


def get_task(name: str) -> Any:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name]
