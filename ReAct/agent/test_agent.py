import json
from types import SimpleNamespace

import httpx
from groq import BadRequestError

from agent import agent
from agent.agent import MAX_STEPS, MODEL, run_agent


def make_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_response(content: str | None, tool_calls: list | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeCompletions:
    def __init__(self, responses: list) -> None:
        self.responses = responses
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses: list) -> None:
        self.chat = SimpleNamespace(
            completions=FakeCompletions(responses),
        )


def bad_request() -> BadRequestError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return BadRequestError("Bad request", response=response, body=None)


def test_direct_answer() -> None:
    client = FakeClient([make_response("Hello!", [])])
    assert run_agent("Say hello", client) == "Hello!"
    assert len(client.chat.completions.calls) == 1
    request = client.chat.completions.calls[0]
    assert request["model"] == MODEL
    assert request["temperature"] == 0
    assert [message["role"] for message in request["messages"]] == ["system", "user"]


def test_tool_round_trip_and_logging() -> None:
    first = make_response(
        None,
        [make_tool_call("call-1", "calculator", '{"expression":"(1234*56)/7"}')],
    )
    second = make_response("The answer is 9872.", [])
    client = FakeClient([first, second])
    events = []

    answer = run_agent("What is (1234 * 56) / 7?", client, events.append)

    assert answer == "The answer is 9872."
    assert events == [
        {
            "step": 1,
            "tool": "calculator",
            "args": {"expression": "(1234*56)/7"},
            "result": {"ok": True, "result": 9872.0},
        }
    ]
    second_request_messages = client.chat.completions.calls[1]["messages"]
    assert second_request_messages[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "calculator",
                    "arguments": '{"expression":"(1234*56)/7"}',
                },
            }
        ],
    }
    assert second_request_messages[3] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": json.dumps({"ok": True, "result": 9872.0}),
    }


def test_multiple_tool_calls() -> None:
    first = make_response(
        None,
        [
            make_tool_call("call-a", "calculator", '{"expression":"2+2"}'),
            make_tool_call("call-b", "read_file", '{"path":"notes.txt"}'),
        ],
    )
    client = FakeClient([first, make_response("Done.", [])])
    events = []

    assert run_agent("Calculate and read notes", client, events.append) == "Done."
    messages = client.chat.completions.calls[1]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert messages[3]["tool_call_id"] == "call-a"
    assert messages[4]["tool_call_id"] == "call-b"
    assert len(events) == 2


def test_bad_request_retries_once() -> None:
    client = FakeClient([bad_request(), make_response("Recovered.", [])])
    assert run_agent("Hello", client) == "Recovered."
    assert len(client.chat.completions.calls) == 2


def test_bad_request_returns_clear_error_after_retry() -> None:
    client = FakeClient([bad_request(), bad_request()])
    answer = run_agent("Hello", client)
    assert "rejected the request twice" in answer
    assert len(client.chat.completions.calls) == 2


def test_step_limit_does_not_make_an_extra_request() -> None:
    original_limit = agent.MAX_STEPS
    agent.MAX_STEPS = 1
    try:
        client = FakeClient(
            [
                make_response(
                    None,
                    [make_tool_call("call-1", "list_tasks", "")],
                )
            ]
        )
        answer = run_agent("List my tasks", client)
    finally:
        agent.MAX_STEPS = original_limit

    assert answer == "Stopped after reaching the maximum of 1 steps."
    assert len(client.chat.completions.calls) == 1


def main() -> None:
    test_direct_answer()
    test_tool_round_trip_and_logging()
    test_multiple_tool_calls()
    test_bad_request_retries_once()
    test_bad_request_returns_clear_error_after_retry()
    test_step_limit_does_not_make_an_extra_request()
    assert MAX_STEPS == 8
    print("All agent tests passed.")


if __name__ == "__main__":
    main()
