"""Streamlit entrypoint for CompareAgent."""

from __future__ import annotations

import io
import re
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from graph import build_graph
from tools import ensure_required_api_keys

load_dotenv()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _escape_dollars(text: str) -> str:
	"""Escape dollar signs so Streamlit markdown does not treat them as math."""

	return re.sub(r"(?<!\\)\$", r"\\$", text)


def _build_display_frame(comparison_rows: list[dict[str, object]]) -> pd.DataFrame:
	"""Convert graph rows into a display-friendly dataframe."""

	if not comparison_rows:
		return pd.DataFrame(columns=["Product", "Data Quality"])

	display_rows: list[dict[str, object]] = []
	for row in comparison_rows:
		display_row: dict[str, object] = {
			"Product": row.get("product", ""),
			"Data Quality": "⚠️ Limited data" if row.get("data_quality") == "thin" else "✅ Complete",
		}
		for key, value in row.items():
			if key in {"product", "data_quality"}:
				continue
			display_row[str(key).replace("_", " ").title()] = value if str(value).strip() else "Not found"
		display_rows.append(display_row)

	return pd.DataFrame(display_rows)


def _status_label(step_name: str, state: dict[str, object]) -> str:
	"""Return a more informative status label for each completed step."""

	product_count = len(state.get("products", []))
	if step_name == "plan":
		return f"✅ Planned {product_count} products"
	if step_name == "search":
		return f"✅ Searched {product_count} products"
	if step_name == "extract":
		return f"✅ Extracted {product_count} products"
	if step_name == "synthesize":
		return f"✅ Synthesized results for {product_count} products"
	return step_name.title()


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
	"""Serialise a dataframe to UTF-8 CSV bytes for st.download_button."""

	buffer = io.StringIO()
	df.to_csv(buffer, index=False)
	return buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Graph runner
# ---------------------------------------------------------------------------


def run_comparison(goal: str) -> dict[str, object]:
	"""Stream the LangGraph execution so the UI can show each step."""

	graph = build_graph()
	state: dict[str, object] = {"goal": goal}
	status = st.status("Starting comparison...", expanded=True)

	try:
		for update in graph.stream(state):
			if not isinstance(update, dict):
				continue
			for step_name, step_update in update.items():
				if isinstance(step_update, dict):
					state.update(step_update)
				else:
					state[step_name] = step_update
				status.update(label=_status_label(step_name, state), state="running")

		status.update(label="Comparison complete ✅", state="complete", expanded=False)
		return state
	except Exception as exc:
		status.update(label="Comparison failed ❌", state="error")
		st.error(str(exc))
		return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _render_sidebar() -> None:
	"""Render sidebar controls: graph diagram, model picker, history."""

	with st.sidebar:
		st.header("⚙️ Settings")

		# Model selector — written to env so get_groq_llm() picks it up
		model_options = {
			"openai/gpt-oss-120b (default)": "openai/gpt-oss-120b",
			"llama-3.3-70b-versatile": "llama-3.3-70b-versatile",
			"llama-3.1-8b-instant": "llama-3.1-8b-instant",
			"gemma2-9b-it": "gemma2-9b-it",
		}
		chosen_label = st.selectbox("Groq model", list(model_options.keys()), index=0)
		import os
		os.environ["GROQ_MODEL_NAME"] = model_options[chosen_label]

		st.divider()

		# Graph diagram
		with st.expander("🗺️ Graph Architecture", expanded=False):
			st.markdown(
				"""
```
START
  │
  ▼
plan ──────────────────────────────────────────────────┐
  │  extracts products + attributes from the goal      │
  ▼                                                    │
search                                                 │
  │  fetches Tavily results for each product           │
  ▼                                                    │
extract                                                │
  │  structures raw snippets into comparison dict      │
  ▼                                                    │
should_retry?                                          │
  ├─ thin evidence ──► search (one retry per product)  │
  └─ complete ──────► synthesize ──► END               │
                                                       │
All nodes share AgentState ────────────────────────────┘
```
				""",
				unsafe_allow_html=False,
			)

		# Comparison history
		history: list[dict] = st.session_state.get("history", [])
		if history:
			st.divider()
			st.subheader(f"🕑 History ({len(history)})")
			for i, entry in enumerate(reversed(history), start=1):
				with st.expander(f"{i}. {entry['goal'][:50]}", expanded=False):
					st.caption(entry["timestamp"])
					st.markdown(f"**Products:** {', '.join(entry.get('products', []))}")
					if entry.get("recommendation"):
						st.info(_escape_dollars(entry["recommendation"]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
	st.set_page_config(
		page_title="CompareAgent",
		page_icon="⚖️",
		layout="wide",
		menu_items={"About": "CompareAgent — LangGraph-powered product comparison agent."},
	)

	# --- session state init ---
	if "history" not in st.session_state:
		st.session_state.history = []

	_render_sidebar()

	# --- header ---
	st.title("⚖️ CompareAgent")
	st.markdown(
		"Compare products with a **LangGraph** workflow that plans, searches, extracts, "
		"and retries automatically when the first pass is thin."
	)

	# --- key check ---
	try:
		ensure_required_api_keys()
	except RuntimeError as exc:
		st.warning(str(exc))

	# --- input ---
	goal = st.text_input(
		"Comparison goal",
		value="compare pricing of Notion, Obsidian, and Evernote",
		help="Describe what you want to compare and which products to include.",
		placeholder="e.g. compare React, Vue, and Svelte for a SaaS frontend",
	)

	run_clicked = st.button("▶ Run Comparison", type="primary", use_container_width=False)

	if run_clicked:
		if not goal.strip():
			st.error("Enter a comparison goal before running the agent.")
			return

		st.divider()
		result = run_comparison(goal.strip())

		if result.get("error"):
			st.stop()

		comparison_rows: list[dict] = result.get("comparison_rows", [])  # type: ignore[assignment]
		final_output: str = result.get("final_output", "")  # type: ignore[assignment]
		products: list[str] = result.get("products", [])  # type: ignore[assignment]

		if comparison_rows or final_output:
			with st.container(border=True):
				col_title, col_dl = st.columns([4, 1])
				with col_title:
					st.subheader("📊 Comparison")

				display_frame = _build_display_frame(comparison_rows)
				st.dataframe(
					display_frame,
					use_container_width=True,
					hide_index=True,
					column_config={
						"Product": st.column_config.TextColumn("Product"),
						"Data Quality": st.column_config.TextColumn("Data Quality"),
					},
				)

				# CSV download button
				with col_dl:
					st.download_button(
						label="⬇ Export CSV",
						data=_to_csv_bytes(display_frame),
						file_name=f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
						mime="text/csv",
						help="Download the comparison table as a CSV file.",
					)

				st.subheader("💡 Recommendation")
				st.info(_escape_dollars(final_output) if final_output else "No recommendation was produced.")

		# Save to history
		st.session_state.history.append(
			{
				"goal": goal.strip(),
				"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
				"products": products,
				"recommendation": final_output,
				"rows": comparison_rows,
			}
		)
		st.rerun()


if __name__ == "__main__":
	main()
