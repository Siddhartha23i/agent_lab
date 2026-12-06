# ReAct Agent from Scratch

A small ReAct-style agent built by hand with Python and the Groq API. It uses
local Python functions for tools and does not use LangChain, LangGraph, or
another agent framework.

## Setup and run

Requires Python 3.10+.

1. Open a terminal in this project folder.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env`, then put your Groq API key in `.env`.
   Never commit or share `.env`.
4. Start the interactive CLI:

   ```powershell
   python -m agent.main
   ```

The CLI asks one question, prints observable tool activity, and then prints
the final answer. It never logs the API key. The generated `tasks.json` is
git-ignored. File tools can only access files within `workspace/`.

The model constant is `openai/gpt-oss-20b`. Groq currently lists it as a
production model and supports local tool calling for it in the
[supported models](https://console.groq.com/docs/models) and
[tool-use documentation](https://console.groq.com/docs/tool-use). If your
account still reports that the model is unavailable, check the models enabled
for your Groq account.

## Tools

- `calculator(expression)` evaluates arithmetic using a restricted AST
  evaluator; it does not use `eval`.
- `read_file(path)` reads a UTF-8 file from `workspace/` and rejects paths
  that resolve outside it.
- `list_files()` lists regular files directly inside `workspace/`.
- `add_task(text)`, `list_tasks()`, and `complete_task(task_number)` manage
  tasks in `tasks.json`.

Each tool has a Groq JSON schema in `agent/tools.py`, describing the function
and its arguments to the model. The Python `TOOL_REGISTRY` connects each tool
name to its function and required arguments. Errors are returned as data for
the model to explain or recover from.

## How the loop works

1. The program sends the system prompt and user's question to Groq with the
   available tool schemas.
2. If the model requests a tool call, the program appends that assistant
   request to the conversation and runs the matching local Python function.
3. The tool result is appended as a tool message with the same
   `tool_call_id`, linking the result to the request.
4. The conversation is sent back to the model. A response without tool calls
   is the final answer.
5. The loop stops after `MAX_STEPS` (8). A malformed Groq tool request gets one
   retry before a clear error is returned.

The callback logs the step number, tool name, arguments, and result. It does
not log hidden reasoning or credentials.

## Test locally

These tests do not call Groq and do not need an API key:

```powershell
python -m agent.test_tools
python -m agent.test_agent
```

`agent.test_tools` checks arithmetic safety, file access boundaries, invalid
tool calls, and registry consistency. `agent.test_agent` uses a fake API client
to check direct answers, tool round trips, parallel tool requests, retry
behavior, logging, and the step limit.

## Questions to try

- `What is (1234 * 56) / 7?`
- `Read notes.txt and add each line as a task`
- `How many tasks do I have not done?`
- `What is a ReAct agent?`
- `Read missing.txt`

## Run log

No live Groq response is included here: live output depends on the configured
account and model response. Run `python -m agent.main` with your own `.env` to
see an authentic log in your terminal. The offline test output is:

```text
All tool tests passed.
All agent tests passed.
```
