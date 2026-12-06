import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from agent.agent import run_agent


def log_step(event: dict[str, Any]) -> None:
    print(json.dumps(event, indent=2, ensure_ascii=False))


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("Set GROQ_API_KEY in the project's .env file.")

    question = input("Ask a question: ").strip()
    if not question:
        raise SystemExit("Question cannot be empty.")

    answer = run_agent(question, Groq(api_key=api_key), on_step=log_step)
    print("Final answer:")
    print(answer)


if __name__ == "__main__":
    main()
