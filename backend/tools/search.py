"""
tools/search.py — Tavily search integration.

Provides:
  run_search()        — single query, raw Tavily response
  run_multi_search()  — multiple targeted sub-queries, merged & deduplicated results
  format_for_llm()    — compact text block from merged results, within a char budget

Multi-query design: one broad query rarely surfaces all relevant data for
company research (news + financials + leadership can scatter across sources).
Running 2–4 targeted sub-queries then deduplicating by URL gives significantly
better coverage without inflating token costs beyond the MAX_RESEARCH_FINDINGS_CHARS cap.
"""
from __future__ import annotations
import logging
from tavily import TavilyClient
import config

logger = logging.getLogger(__name__)


def _client() -> TavilyClient:
    """Instantiate a fresh TavilyClient. Lightweight — no connection pooling needed."""
    return TavilyClient(api_key=config.TAVILY_API_KEY)


def run_search(query: str) -> dict:
    """
    Execute a single Tavily search.

    Returns a dict with:
      "answer"  — Tavily's pre-synthesised answer string (may be empty)
      "results" — list of {title, url, content, score} dicts

    Returns empty structure on error (caller checks for empty results).
    """
    try:
        return _client().search(
            query=query,
            search_depth=config.TAVILY_SEARCH_DEPTH,
            max_results=config.TAVILY_MAX_RESULTS,
            include_answer=config.TAVILY_INCLUDE_ANSWER,
        )
    except Exception as exc:
        logger.error(f"Tavily search failed | query={query!r} | error={exc}")
        return {"answer": "", "results": []}


def run_multi_search(queries: list[str]) -> dict:
    """
    Run multiple targeted sub-queries and merge results.

    Deduplicates by URL so the same article doesn't appear twice.
    Results are sorted by Tavily relevance score (descending).

    Returns:
      {
        "combined_answer": str,           — joined Tavily answers across all queries
        "results": [...],                 — deduplicated, score-sorted result dicts
        "sources": [url, ...]             — unique source URLs
      }
    """
    seen_urls: set[str] = set()
    all_results: list[dict] = []
    answer_parts: list[str] = []

    for query in queries:
        logger.debug(f"Tavily sub-query: {query!r}")
        response = run_search(query)

        if response.get("answer"):
            answer_parts.append(response["answer"])

        for item in response.get("results", []):
            url = item.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_results.append(
                    {
                        "title": item.get("title", ""),
                        "url": url,
                        "content": item.get("content", ""),
                        "score": item.get("score", 0.0),
                    }
                )

    # Highest-score results first
    all_results.sort(key=lambda r: r["score"], reverse=True)

    return {
        "combined_answer": " ".join(answer_parts),
        "results": all_results,
        "sources": list(seen_urls),
    }


def format_for_llm(search_data: dict, max_chars: int = config.MAX_RESEARCH_FINDINGS_CHARS) -> str:
    """
    Format merged Tavily results into a compact, LLM-readable text block.

    Structure:
      Summary: <tavily pre-answer>
      [1] Title
      URL: ...
      <snippet>
      [2] ...

    Hard-truncated at max_chars with a clean newline boundary.
    Returns empty string if search_data has no usable content.
    """
    parts: list[str] = []

    if search_data.get("combined_answer"):
        parts.append(f"Summary: {search_data['combined_answer']}")

    for i, result in enumerate(search_data.get("results", []), start=1):
        entry = (
            f"\n[{i}] {result['title']}\n"
            f"URL: {result['url']}\n"
            f"{result['content']}"
        )
        parts.append(entry)

    combined = "\n".join(parts)

    if len(combined) <= max_chars:
        return combined

    # Truncate at clean newline boundary within budget
    truncated = combined[:max_chars]
    last_newline = truncated.rfind("\n")
    if last_newline > max_chars * 0.8:
        truncated = truncated[:last_newline]

    return truncated + "\n[Search results truncated]"
