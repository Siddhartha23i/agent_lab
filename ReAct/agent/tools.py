import ast
import json
import math
import operator
from pathlib import Path
from typing import Any

from agent import task_manager


WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Safely evaluate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic using numbers and +, -, *, /, //, %, **, and parentheses.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file located inside the workspace folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to workspace, such as notes.txt.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List text and other regular files directly inside the workspace folder.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Add a new task to the task list.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "List tasks and report how many are not done.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_task",
            "description": "Mark a task complete using its one-based task number.",
            "parameters": {
                "type": "object",
                "properties": {"task_number": {"type": "integer", "minimum": 1}},
                "required": ["task_number"],
            },
        },
    },
]

def _evaluate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        # Bound exponent work so a small input cannot create a huge result.
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude cannot exceed 100.")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    raise ValueError("Only basic arithmetic operators and numeric literals are allowed.")


def calculator(expression: str) -> dict[str, Any]:
    if not isinstance(expression, str) or not expression.strip():
        return {"ok": False, "error": "Expression cannot be empty."}
    # Limit parsing work and reject excessively long input.
    if len(expression) > 256:
        return {"ok": False, "error": "Expression is too long."}

    try:
        tree = ast.parse(expression, mode="eval")
        # Bound the amount of recursive work in the AST evaluator.
        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ValueError("Expression is too complex.")
        result = _evaluate_node(tree.body)
        if type(result) not in (int, float):
            raise ValueError("Expression did not produce a real number.")
        # Prevent huge integer results from consuming excessive memory.
        if isinstance(result, int) and result.bit_length() > 4096:
            raise ValueError("Result is too large.")
        # Reject infinity and NaN, which can arise from floating-point math.
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is not finite.")
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
        return {"ok": False, "error": f"Invalid arithmetic expression: {error}"}
    return {"ok": True, "result": result}


def read_file(path: str) -> dict[str, Any]:
    if not isinstance(path, str) or not path.strip():
        return {"ok": False, "error": "A workspace-relative file path is required."}

    workspace = WORKSPACE_DIR.resolve()
    try:
        file_path = (workspace / path).resolve(strict=True)
        if not file_path.is_relative_to(workspace):
            return {"ok": False, "error": "File path must stay inside workspace."}
        if not file_path.is_file():
            return {"ok": False, "error": "Path is not a file."}
        content = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"ok": False, "error": f"File not found in workspace: {path}"}
    except (OSError, RuntimeError, UnicodeDecodeError) as error:
        return {"ok": False, "error": f"Could not read file: {error}"}
    return {"ok": True, "path": path, "content": content}


def list_files() -> dict[str, Any]:
    workspace = WORKSPACE_DIR.resolve()
    try:
        files = [
            entry.name
            for entry in workspace.iterdir()
            if entry.is_file() and entry.resolve().is_relative_to(workspace)
        ]
    except (OSError, RuntimeError) as error:
        return {"ok": False, "error": f"Could not list workspace files: {error}"}
    return {"ok": True, "files": sorted(files)}


TOOL_REGISTRY = {
    "calculator": {
        "function": calculator,
        "required_args": {"expression"},
    },
    "read_file": {
        "function": read_file,
        "required_args": {"path"},
    },
    "list_files": {
        "function": list_files,
        "required_args": set(),
    },
    "add_task": {
        "function": task_manager.add_task,
        "required_args": {"text"},
    },
    "list_tasks": {
        "function": task_manager.list_tasks,
        "required_args": set(),
    },
    "complete_task": {
        "function": task_manager.complete_task,
        "required_args": {"task_number"},
    },
}


def execute_tool(name: str, arguments_json: str | None) -> dict[str, Any]:
    tool = TOOL_REGISTRY.get(name) if isinstance(name, str) else None
    if tool is None:
        return {"ok": False, "error": f"Unknown tool: {name}"}
    if arguments_json is None or arguments_json == "":
        arguments_json = "{}"
    try:
        arguments = json.loads(arguments_json)
    except (TypeError, json.JSONDecodeError) as error:
        return {"ok": False, "error": f"Tool arguments must be valid JSON: {error}"}
    if not isinstance(arguments, dict):
        return {"ok": False, "error": "Tool arguments must be a JSON object."}

    required_args = tool["required_args"]
    if set(arguments) != required_args:
        return {
            "ok": False,
            "error": f"{name} requires exactly these arguments: {sorted(required_args)}",
        }
    return tool["function"](**arguments)
