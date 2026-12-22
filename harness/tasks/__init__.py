import json
from pathlib import Path

_PATH = Path(__file__).parent / "retail_tasks.json"


def load_tasks(ids: list[str] | None = None) -> list[dict]:
    tasks = json.loads(_PATH.read_text(encoding="utf-8"))
    if ids:
        wanted = set(ids)
        unknown = wanted - {t["id"] for t in tasks}
        if unknown:
            raise ValueError(f"unknown task ids: {sorted(unknown)}")
        tasks = [t for t in tasks if t["id"] in wanted]
    return tasks
