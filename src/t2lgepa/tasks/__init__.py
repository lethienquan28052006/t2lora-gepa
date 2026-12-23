from types import ModuleType

from t2lgepa.tasks import gsm8k

TASKS: dict[str, ModuleType] = {"gsm8k": gsm8k}


def get_task(name: str) -> ModuleType:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name]
