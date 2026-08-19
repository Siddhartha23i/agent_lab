"""Tool and LLM helpers for CompareAgent.

This module owns the external integrations and the fragile parsing layer.
Keeping that logic out of the graph file makes the state machine easier to
read in interviews and easier to test in isolation.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-120b")
DEFAULT_MAX_RESULTS = 5


def _get_secret(name: str) -> str | None:
	"""Return a secret from os.environ, falling back to st.secrets for Streamlit Cloud.

	This lets the app work both locally via a .env file and on Streamlit Community
	Cloud where secrets live in the app's secrets.toml, not the environment.
	"""

	value = os.getenv(name)
	if value:
		return value
	try:
		import streamlit as st  # noqa: PLC0415

		return st.secrets.get(name)  # type: ignore[return-value]
	except Exception:
		return None


class PlanOutput(BaseModel):
	"""Structured result for the planning step."""

	products: list[str] = Field(default_factory=list)
	attributes: list[str] = Field(default_factory=list)


class ProductExtraction(BaseModel):
	"""Structured result for one product's comparison data."""

	values: dict[str, str] = Field(default_factory=dict)


def ensure_required_api_keys() -> None:
	"""Fail fast with a clear message when the app is missing secrets.

	Checks os.environ first, then st.secrets (for Streamlit Cloud deployments).
	"""

	missing = [
		name
		for name in ("GROQ_API_KEY", "TAVILY_API_KEY")
		if not _get_secret(name)
	]
	if missing:
		raise RuntimeError(
			"Missing required API keys: "
			+ ", ".join(missing)
			+ ". Set them in a .env file locally, or in the Streamlit Cloud secrets panel."
		)


def get_groq_llm(temperature: float = 0.0):
	"""Return the Groq chat model used by the agent."""

	ensure_required_api_keys()

	from langchain_groq import ChatGroq  # noqa: PLC0415

	return ChatGroq(
		model=_get_secret("GROQ_MODEL_NAME") or GROQ_MODEL_NAME,
		temperature=temperature,
		api_key=_get_secret("GROQ_API_KEY"),
	)


def _get_tavily_client():
	"""Return a Tavily client if the direct SDK is available."""

	ensure_required_api_keys()

	try:
		from tavily import TavilyClient  # noqa: PLC0415

		return TavilyClient(api_key=_get_secret("TAVILY_API_KEY"))
	except ImportError:
		return None


def search_tavily(product: str, goal: str, retry_count: int = 0) -> list[dict[str, Any]]:
	"""Search for product information using Tavily.

	The retry count is used to tighten the query if the first pass is thin.
	"""

	client = _get_tavily_client()
	query_parts = [goal, product]
	if retry_count > 0:
		query_parts.extend(["official site", "pricing page"])
	query = " ".join(part for part in query_parts if part).strip()

	if client is not None:
		response = client.search(
			query=query,
			max_results=DEFAULT_MAX_RESULTS,
			search_depth="advanced",
			include_answer=False,
			include_raw_content=False,
		)
		results = response.get("results", []) if isinstance(response, dict) else []
		return _normalize_tavily_results(results)

	# Fallback path for environments where the direct Tavily SDK is unavailable.
	from langchain_community.tools import TavilySearchResults

	tool = TavilySearchResults(
		max_results=DEFAULT_MAX_RESULTS,
		search_depth="advanced",
	)
	raw_results = tool.invoke({"query": query})
	if isinstance(raw_results, str):
		try:
			parsed = json.loads(raw_results)
		except json.JSONDecodeError:
			return []
		return _normalize_tavily_results(parsed if isinstance(parsed, list) else [])
	if isinstance(raw_results, list):
		return _normalize_tavily_results(raw_results)
	if isinstance(raw_results, dict):
		return _normalize_tavily_results(raw_results.get("results", []))
	return []


def _normalize_tavily_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
	"""Trim Tavily results to the fields the LLM needs."""

	normalized: list[dict[str, Any]] = []
	for result in results[:DEFAULT_MAX_RESULTS]:
		if not isinstance(result, dict):
			continue
		normalized.append(
			{
				"title": result.get("title", ""),
				"url": result.get("url", ""),
				"content": result.get("content", ""),
				"raw_content": result.get("raw_content", ""),
			}
		)
	return normalized


def format_search_results(results: list[dict[str, Any]]) -> str:
	"""Compact search results into a prompt-friendly text block."""

	if not results:
		return "No search results were returned."

	chunks: list[str] = []
	for index, result in enumerate(results, start=1):
		title = result.get("title", "")
		url = result.get("url", "")
		content = result.get("content", "") or result.get("raw_content", "")
		content = re.sub(r"\s+", " ", str(content)).strip()
		if len(content) > 900:
			content = content[:900].rstrip() + "..."
		chunks.append(f"Result {index}: {title}\nURL: {url}\nSnippet: {content}")
	return "\n\n".join(chunks)


def _extract_json_blob(text: str) -> dict[str, Any]:
	"""Pull the first JSON object out of an LLM response."""

	fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
	if fenced_match:
		return json.loads(fenced_match.group(1))

	brace_match = re.search(r"\{.*\}", text, re.DOTALL)
	if brace_match:
		return json.loads(brace_match.group(0))

	raise json.JSONDecodeError("No JSON object found", text, 0)


def _invoke_with_structured_fallback(
	llm,
	messages: list[tuple[str, str]],
	model_cls: type[BaseModel],
) -> BaseModel:
	"""Try structured output first, then retry once with manual JSON parsing.

	The user specifically asked for graceful handling when the model emits
	malformed JSON. This keeps that failure mode contained and explainable.
	"""

	structured_llm = llm.with_structured_output(model_cls)
	try:
		return structured_llm.invoke(messages)
	except Exception as first_error:
		raw_response = llm.invoke(messages)
		raw_text = getattr(raw_response, "content", str(raw_response))
		try:
			parsed = _extract_json_blob(raw_text)
			return model_cls.model_validate(parsed)
		except (json.JSONDecodeError, ValidationError):
			retry_messages = list(messages)
			retry_messages[-1] = (
				retry_messages[-1][0],
				retry_messages[-1][1]
				+ "\n\nReturn only valid JSON that matches the schema exactly."
				+ " Do not wrap the JSON in prose."
			)
			try:
				retry_response = llm.invoke(retry_messages)
				retry_text = getattr(retry_response, "content", str(retry_response))
				parsed_retry = _extract_json_blob(retry_text)
				return model_cls.model_validate(parsed_retry)
			except Exception as second_error:
				raise RuntimeError(
					f"Failed to parse structured LLM output after retry: {second_error}"
				) from first_error


def plan_products(goal: str):
	"""Extract product names and comparison attributes from the user goal."""

	llm = get_groq_llm()
	messages = [
		(
			"system",
			"You are a planning assistant for a product comparison agent. "
			"Extract the specific product names the user wants to compare and "
			"the comparison attributes they care about. Return concise results.",
		),
		(
			"user",
			"Goal: "
			+ goal
			+ "\n\nReturn JSON with two keys: products and attributes. "
			"products should be a list of product names only. attributes should "
			"be a list of comparison dimensions like pricing, key features, and "
			"platform support. Keep the lists short and useful.",
		),
	]
	return _invoke_with_structured_fallback(llm, messages, PlanOutput)


def extract_product_data(
	goal: str,
	product: str,
	attributes: list[str],
	search_results: list[dict[str, Any]],
) -> dict[str, Any]:
	"""Extract structured comparison data for one product.

	The extraction step uses the LLM to turn raw search snippets into a clean
	dict keyed by the comparison attributes from the planning step.
	"""

	if not search_results:
		return {
			"values": {attribute: "" for attribute in attributes},
		}

	llm = get_groq_llm()
	formatted_results = format_search_results(search_results)
	schema_hint = ", ".join(attributes)
	messages = [
		(
			"system",
			"You are a careful extraction assistant. Pull only facts supported by "
			"the provided search results. When the evidence is unclear, use an empty "
			"string for that field.",
		),
		(
			"user",
			"User goal: "
			+ goal
			+ f"\nProduct: {product}\nAttributes to extract: {schema_hint}\n\n"
			+ "Search results:\n"
			+ formatted_results
			+ "\n\nReturn JSON with a single key named values. The values object "
			+ "must include every attribute as a key, with concise string values. "
			+ "Use an empty string if a value is not clearly supported by the search results.",
		),
	]
	return _invoke_with_structured_fallback(llm, messages, ProductExtraction).model_dump()


def compute_data_quality(values: dict[str, Any]) -> Literal["complete", "thin"]:
	"""Classify extraction completeness based on empty values."""

	missing_fields = [value for value in values.values() if not str(value).strip()]
	return "complete" if not missing_fields else "thin"
