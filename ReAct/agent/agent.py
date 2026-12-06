import json
from collections.abc import Callable
from typing import Any

from groq import BadRequestError, Groq

from agent.tools import TOOLS, execute_tool


MODEL = "openai/gpt-oss-20b"
MAX_STEPS = 8
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the available tools when needed. "
    "Explain tool errors honestly and give a concise final answer."
)
StepLogger = Callable[[dict[str, Any]], None]


def run_agent(
    question: str,
    client: Groq,
    on_step: StepLogger | None = None,
) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, MAX_STEPS + 1):
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=TOOLS,
                    temperature=0,
                )
                break
            except BadRequestError:
                if attempt == 1:
                    return (
                        "Groq rejected the request twice. "
                        "Please try rephrasing the question."
                    )

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        if not tool_calls:
            if assistant_message.content is None:
                return "The model returned an empty final response."
            return assistant_message.content

        assistant_tool_calls = []
        for tool_call in tool_calls:
            assistant_tool_calls.append(
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
            )

        # Send the assistant's tool requests back as plain message data.
        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": assistant_tool_calls,
            }
        )

        for tool_call in tool_calls:
            name = tool_call.function.name
            raw_arguments = tool_call.function.arguments
            result = execute_tool(name, raw_arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

            try:
                logged_arguments = json.loads(raw_arguments)
            except (TypeError, json.JSONDecodeError):
                logged_arguments = raw_arguments

            if on_step is not None:
                on_step(
                    {
                        "step": step,
                        "tool": name,
                        "args": logged_arguments,
                        "result": result,
                    }
                    
                )

    return f"Stopped after reaching the maximum of {MAX_STEPS} steps."
