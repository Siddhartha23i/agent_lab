# CompareAgent

CompareAgent is a multi-step AI agent that compares products or tools using a LangGraph workflow. It plans the comparison, searches for evidence, extracts structured facts, retries once when the first pass is thin, and then synthesises a markdown comparison plus a recommendation.

## Graph Structure

```mermaid
flowchart TD
    A[plan] --> B[search]
    B[search] --> C[extract]
    C[extract] --> D{should_retry?}
    D -- retry --> B[search]
    D -- synthesize --> E[synthesize]
    E --> F[END]
```

The graph stays intentionally small so the agentic behaviour is easy to explain in an interview: planning decides what to compare, search gathers evidence, extract structures it, the conditional edge decides whether the evidence is good enough, and synthesise writes the final answer.

## Features

- **Conditional retry** — if the first search pass is thin, the graph re-searches with a tighter query targeting official and pricing pages
- **Streamlit UI** — step-by-step status panel, comparison table, recommendation, and CSV export
- **Session history** — past comparisons are listed in the sidebar for the current session
- **Model selector** — switch Groq models from the sidebar without touching `.env`
- **Graceful LLM error handling** — malformed JSON is retried once with explicit schema hints

## Setup

### Local

1. Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

2. Create a `.env` file from `.env.example` and add your keys:

```env
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```

3. Run the manual graph test:

```bash
python test_graph.py
```

4. Launch the Streamlit app:

```bash
streamlit run app.py
```

### Streamlit Community Cloud

1. Push the repo to GitHub (the `.env` file is in `.gitignore` and will not be committed).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing at `app.py`.
3. Open **Settings → Secrets** and paste your keys (see `secrets.toml.example`):

```toml
GROQ_API_KEY = "your_groq_key_here"
TAVILY_API_KEY = "your_tavily_key_here"
```

The app reads secrets from `st.secrets` automatically when `os.environ` keys are not present, so no code change is required between local and cloud runs.

## What It Does

The agent accepts a goal like `"compare pricing of Notion, Obsidian, and Evernote"`, extracts the products and comparison attributes, searches for recent pricing and feature information, and produces a comparison table plus a short recommendation summary.

## Example Run

Input goal:

```text
compare pricing of Notion, Obsidian, and Evernote
```

Sample output:

| Attribute | Notion | Obsidian | Evernote |
| --- | --- | --- | --- |
| Pricing | Free tier, paid plans available | Free for core use, paid sync options | Free tier, paid personal/professional plans |
| Key features | Databases, docs, wiki-style pages | Local-first notes, markdown, plugins | Note capture, notebooks, search |
| Platform support | Web, macOS, Windows, iOS, Android | macOS, Windows, Linux, iOS, Android | Web, macOS, Windows, iOS, Android |

Recommendation: Notion is usually the best fit for teams that want an all-in-one workspace, while Obsidian is strongest for local-first note taking and customisation. Evernote is a practical choice if your priority is classic note capture and organisation rather than workspace-style collaboration.

## Design Decisions

**Conditional retry edge** — the first search pass can return thin or incomplete evidence, especially for pricing pages that are buried or poorly indexed. Instead of returning a broken comparison, the graph adapts once by refining the query to target official and pricing pages, then stops after one retry per product so the workflow cannot loop forever or waste Tavily credits.

**Structured output with fallback** — `_invoke_with_structured_fallback` in `tools.py` tries Langchain's `.with_structured_output()` first, then falls back to manual JSON extraction, then retries once with an explicit schema hint in the prompt. This keeps malformed-JSON failures contained and explainable.

**Secrets portability** — `_get_secret()` in `tools.py` checks `os.environ` first, then `st.secrets`, so the same codebase runs locally via `.env` and on Streamlit Cloud via the secrets panel without any configuration switch.

## Project Structure

```text
compare-agent/
├── .env.example          # Local environment template
├── secrets.toml.example  # Streamlit Cloud secrets template
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── app.py                # Streamlit UI
├── graph.py              # LangGraph state machine
├── test_graph.py         # Manual CLI runner
└── tools.py              # LLM + Tavily helpers
```

## Notes

- The project expects `GROQ_API_KEY` and `TAVILY_API_KEY` — either in `.env` locally or in Streamlit Cloud secrets.
- `test_graph.py` is a manual runner, not a pytest suite.
- If the LLM returns malformed JSON during planning or extraction, the helper layer retries parsing once and then fails gracefully with a clear error.
- The model can be changed at runtime via the sidebar dropdown in the Streamlit app.
