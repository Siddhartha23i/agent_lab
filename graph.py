"""LangGraph definition for CompareAgent.

The graph is intentionally small and explicit:
plan -> search -> extract -> conditional retry -> synthesize.

The comments in this file are meant to make the control flow interview-ready.
Each node does one job, and the retry logic stays in the graph instead of being
hidden inside a helper so the adaptive behavior is easy to explain.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from tools import (
	compute_data_quality,
	extract_product_data,
	plan_products,
	search_tavily,
	get_groq_llm,
)


class AgentState(TypedDict, total=False):
	goal: str
	products: list[str]
	attributes: list[str]
	search_results: dict[str, list[dict[str, Any]]]
	product_data: dict[str, dict[str, Any]]
	comparison_rows: list[dict[str, Any]]
	retry_count: dict[str, int]
	final_output: str


def _normalize_list(values: list[str]) -> list[str]:
	"""Strip empty entries while preserving the original order."""

	seen: set[str] = set()
	normalized: list[str] = []
	for value in values:
		cleaned = str(value).strip()
		if not cleaned or cleaned.lower() in seen:
			continue
		seen.add(cleaned.lower())
		normalized.append(cleaned)
	return normalized


def plan_node(state: AgentState) -> AgentState:
	"""Extract the products and comparison attributes from the goal."""

	goal = state["goal"]
	plan = plan_products(goal)
	products = _normalize_list(plan.products)
	attributes = _normalize_list(plan.attributes)

	if not products:
		products = []
	if not attributes:
		attributes = ["pricing", "key features", "platform support"]

	return {
		"products": products,
		"attributes": attributes,
		"search_results": {},
		"product_data": {},
		"retry_count": {},
	}


def search_node(state: AgentState) -> AgentState:
	"""Search Tavily for the products that still need evidence.

	On the first pass we search every product. If a later retry is triggered,
	we only re-search the thin products and make the query more specific by
	appending the official-site and pricing-page hints.
	"""

	goal = state["goal"]
	products = state.get("products", [])
	search_results = dict(state.get("search_results", {}))
	product_data = state.get("product_data", {})
	retry_count = dict(state.get("retry_count", {}))

	for product in products:
		current_quality = product_data.get(product, {}).get("data_quality")
		current_retry_count = int(retry_count.get(product, 0))

		# Initial pass: search everything.
		# Retry pass: only re-search the product if the first extraction was thin
		# and the product has not already used its one allowed retry.
		needs_search = current_quality is None or (
			current_quality == "thin" and current_retry_count == 0
		)
		if not needs_search:
			continue

		results = search_tavily(product=product, goal=goal, retry_count=current_retry_count)
		search_results[product] = results

		if current_quality == "thin" and current_retry_count == 0:
			retry_count[product] = 1
		else:
			retry_count.setdefault(product, 0)

	return {
		"search_results": search_results,
		"retry_count": retry_count,
	}


def extract_node(state: AgentState) -> AgentState:
	"""Turn raw search snippets into a structured per-product comparison dict."""

	goal = state["goal"]
	products = state.get("products", [])
	attributes = state.get("attributes", [])
	search_results = state.get("search_results", {})
	product_data = dict(state.get("product_data", {}))

	for product in products:
		raw_results = search_results.get(product, [])
		extraction = extract_product_data(
			goal=goal,
			product=product,
			attributes=attributes,
			search_results=raw_results,
		)
		values = extraction.get("values", {})
		data_quality = compute_data_quality(values)
		product_data[product] = {
			**values,
			"data_quality": data_quality,
			"source_count": len(raw_results),
		}

	return {"product_data": product_data}


def should_retry(state: AgentState) -> Literal["search", "synthesize"]:
	"""Route back to search when any product is still thin and eligible for one retry."""

	product_data = state.get("product_data", {})
	retry_count = state.get("retry_count", {})

	for product, data in product_data.items():
		if data.get("data_quality") == "thin" and int(retry_count.get(product, 0)) == 0:
			return "search"
	return "synthesize"


def synthesize_node(state: AgentState) -> AgentState:
	"""Render the comparison table from state, and let the LLM write only the
	short recommendation summary - not the table itself."""

	llm = get_groq_llm()
	products = state.get("products", [])
	attributes = state.get("attributes", [])
	product_data = state.get("product_data", {})
	comparison_rows: list[dict[str, Any]] = []
	for product in products:
		data = product_data.get(product, {})
		comparison_rows.append(
			{
				"product": product,
				"data_quality": data.get("data_quality", "thin"),
				**{attribute: data.get(attribute, "") for attribute in attributes},
			}
		)

	messages = [
		(
			"system",
			"You are a product comparison assistant. Write a 2-3 sentence "
			"recommendation based ONLY on the structured data given. If a "
			"product's data is marked limited/thin, say so explicitly rather "
			"than guessing at missing details.",
		),
		(
			"user",
			"User goal: "
			+ state["goal"]
			+ "\n\nStructured comparison data:\n"
			+ str(comparison_rows)
			+ "\n\nWrite only the recommendation paragraph, no table, no headers.",
		),
	]

	try:
		response = llm.invoke(messages)
		recommendation = getattr(response, "content", str(response)).strip()
	except Exception as exc:
		recommendation = f"_Recommendation unavailable: {exc}_"

	return {
		"final_output": recommendation,
		"comparison_rows": comparison_rows,
	}


def build_graph():
	"""Build and compile the CompareAgent StateGraph."""

	graph = StateGraph(AgentState)
	graph.add_node("plan", plan_node)
	graph.add_node("search", search_node)
	graph.add_node("extract", extract_node)
	graph.add_node("synthesize", synthesize_node)

	graph.add_edge(START, "plan")
	graph.add_edge("plan", "search")
	graph.add_edge("search", "extract")
	graph.add_conditional_edges("extract", should_retry, {"search": "search", "synthesize": "synthesize"})
	graph.add_edge("synthesize", END)

	return graph.compile()
