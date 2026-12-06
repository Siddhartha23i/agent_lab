import json
from pathlib import Path
from typing import Any


TASKS_FILE = Path(__file__).resolve().parent.parent / "tasks.json"


def load_tasks() -> dict[str, Any]:
    try:
        with TASKS_FILE.open("r", encoding="utf-8") as file:
            tasks = json.load(file)
    except FileNotFoundError:
        return {"ok": True, "tasks": []}
    except (OSError, json.JSONDecodeError) as error:
        return {"ok": False, "error": f"Could not load tasks: {error}"}

    if not isinstance(tasks, list) or any(
        not isinstance(task, dict)
        or not isinstance(task.get("text"), str)
        or type(task.get("done")) is not bool
        for task in tasks
    ):
        return {"ok": False, "error": "The tasks file has an invalid format."}
    return {"ok": True, "tasks": tasks}


def save_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        with TASKS_FILE.open("w", encoding="utf-8") as file:
            json.dump(tasks, file, indent=2)
    except OSError as error:
        return {"ok": False, "error": f"Could not save tasks: {error}"}
    return {"ok": True}


def add_task(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "Task text cannot be empty."}

    loaded = load_tasks()
    if not loaded["ok"]:
        return loaded
    tasks = loaded["tasks"]
    task = {"text": text.strip(), "done": False}
    tasks.append(task)
    saved = save_tasks(tasks)
    if not saved["ok"]:
        return saved
    return {"ok": True, "task": task, "total": len(tasks)}


def list_tasks() -> dict[str, Any]:
    loaded = load_tasks()
    if not loaded["ok"]:
        return loaded
    tasks = loaded["tasks"]
    return {
        "ok": True,
        "tasks": tasks,
        "total": len(tasks),
        "not_done": sum(not task["done"] for task in tasks),
    }


def complete_task(task_number: int) -> dict[str, Any]:
    if type(task_number) is not int:
        return {"ok": False, "error": "Task number must be an integer."}

    loaded = load_tasks()
    if not loaded["ok"]:
        return loaded
    tasks = loaded["tasks"]
    if task_number < 1 or task_number > len(tasks):
        return {"ok": False, "error": "Task not found."}

    tasks[task_number - 1]["done"] = True
    saved = save_tasks(tasks)
    if not saved["ok"]:
        return saved
    return {"ok": True, "task": tasks[task_number - 1]}
