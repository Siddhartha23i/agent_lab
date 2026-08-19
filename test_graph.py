"""Manual runner for CompareAgent graph.

Run this file directly to watch the state machine execute step by step.
It prints the partial state updates coming back from each graph node.
"""

from __future__ import annotations

import json
from typing import Any

from dotenv import load_dotenv

from graph import build_graph


def _pretty(value: Any) -> str:
	return json.dumps(value, indent=2, ensure_ascii=True, default=str)


def main() -> None:
	load_dotenv()

	goal = "compare pricing of Notion, Obsidian, and Evernote"
	graph = build_graph()
	state: dict[str, Any] = {"goal": goal}

	print("Starting CompareAgent test run")
	print(f"Goal: {goal}")

	try:
		for step_index, update in enumerate(graph.stream(state), start=1):
			if isinstance(update, dict):
				for step_name, step_update in update.items():
					if isinstance(step_update, dict):
						state.update(step_update)
					else:
						state[step_name] = step_update
			print(f"\n--- Step {step_index} update ---")
			print(_pretty(update))
			print("--- Current state snapshot ---")
			print(_pretty(state))
	except Exception as exc:
		print("\nGraph execution failed:")
		print(exc)
		raise

	print("\nFinal output:\n")
	print(state.get("final_output", "No final output was produced."))


if __name__ == "__main__":
	main()
