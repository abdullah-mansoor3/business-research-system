"""
agents/research_agent.py — Research Agent node.

Role: Retrieve company data via Tavily search and produce a confidence-scored
summary. On retry runs (research_attempts > 1), the identified_gaps from the
Validator are incorporated into sub-queries to make each retry purposeful.

Scope (enforced in prompt — do NOT expand here):
  - Decompose the clarified_query into 2–4 targeted sub-queries
  - Run Tavily multi-search
  - Summarise and truncate findings
  - Self-score confidence 0–10
  - List source URLs

Out of scope:
  - Evaluating data quality (that's Validator's job)
  - Generating user-facing responses (that's Synthesis)
  - Touching clarity_status or any Clarity Agent fields

Model: llama-3.3-70b-versatile (needs reasoning to assess relevance + score confidence)

Output: ResearchOutput (structured)
"""
from __future__ import annotations
import logging
from langchain_core.messages import SystemMessage, HumanMessage
import re
from graph.state import GraphState
from agents.schemas import ResearchOutput
from tools.search import run_multi_search, format_for_llm
from utils.groq_client import get_groq_llm, call_with_structured_output
from utils.context_manager import trim_research_findings
from utils.ws_manager import manager as ws_manager, TokenStreamCallback
import config
import time

logger = logging.getLogger(__name__)


_COMPANY_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "ltd",
    "llc",
    "plc",
    "co",
    "company",
    "holdings",
    "group",
    "technologies",
    "systems",
    "industries",
    "partners",
    "brothers",
}


def _extract_company_name(query: str) -> str:
    suffix_pattern = r"(?:Inc\.?|Incorporated|Corp\.?|Corporation|Ltd\.?|LLC|PLC|Co\.?|Company|Holdings|Group|Technologies|Systems|Industries|Partners|Brothers)"
    match = re.search(
        rf"\b([A-Z][\w&'./-]*(?:\s+[A-Z][\w&'./-]*)*\s+{suffix_pattern})\b",
        query,
    )
    if match:
        return match.group(1)

    tokens = re.findall(r"\b[A-Z][a-zA-Z0-9&.-]{2,}\b", query)
    stop = {"Tell", "What", "How", "When", "Why", "The", "A", "An", "Is", "Are", "Was", "Were", "Do", "Does", "Did"}
    for token in tokens:
        if token not in stop:
            return token
    return ""


def _results_mention_company(company: str, search_data: dict) -> bool:
    if not company:
        return True

    combined_parts = []
    for item in search_data.get("results", []):
        combined_parts.append(item.get("title", ""))
        combined_parts.append(item.get("url", ""))
        combined_parts.append(item.get("content", ""))

    combined = " ".join(combined_parts).lower()
    company_key = re.sub(r"[^a-z0-9]+", " ", company.lower()).strip()

    if company_key and company_key in combined:
        return True

    tokens = [t for t in company_key.split() if t and t not in _COMPANY_SUFFIXES]
    tokens = [t for t in tokens if len(t) >= 4]

    if not tokens:
        return False

    if len(tokens) == 1:
        token = tokens[0]
        return bool(re.search(rf"\b{re.escape(token)}\b", combined))

    match_count = sum(1 for token in tokens if re.search(rf"\b{re.escape(token)}\b", combined))
    return match_count >= 2


def _load_system_prompt() -> str:
    try:
        with open("prompts/research.txt", "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                return content
    except FileNotFoundError:
        pass
    return "RESEARCH_AGENT_SYSTEM_PROMPT_PLACEHOLDER"


def _build_sub_queries(clarified_query: str, identified_gaps: list[str]) -> list[str]:
    """
    Build 2–4 targeted sub-queries for Tavily.

    Intentionally deterministic (no LLM call here) — keeps search behaviour
    predictable and avoids an extra Groq round-trip.

    On first attempt: 3 broad sub-queries covering news, financials, overview.
    On retry: prepend gap-targeted queries (from Validator) before the base queries.
    Total is capped at 4 to stay within Tavily cost/rate bounds.
    """
    base_queries = [
        clarified_query,
        f"{clarified_query} latest news 2024 2025",
        f"{clarified_query} financials revenue earnings",
    ]

    if not identified_gaps:
        return base_queries

    # Gap-targeted queries for retry: take the top 2 gaps, combine with the main query
    gap_queries = [f"{clarified_query} {gap}" for gap in identified_gaps[:2]]
    # Merge: gap queries first (higher priority), then base (up to total of 4)
    return (gap_queries + base_queries)[:4]


def run(state: GraphState) -> dict:
    """
    Research Agent node function.

    Reads:  clarified_query, identified_gaps, research_attempts
    Writes: research_findings, research_sources, confidence_score, research_attempts
    """
    attempt = state.get("research_attempts", 0) + 1
    logger.info(
        f"Research Agent | attempt={attempt}/{config.MAX_RESEARCH_ATTEMPTS} "
        f"| query={state['clarified_query']!r}"
    )

    # Build sub-queries (incorporates Validator gaps on retry)
    sub_queries = _build_sub_queries(
        clarified_query=state["clarified_query"],
        identified_gaps=state.get("identified_gaps", []),
    )
    logger.debug(f"Research sub-queries: {sub_queries}")

    # Hit Tavily
    search_data = run_multi_search(sub_queries)
    formatted = format_for_llm(search_data)

    company_name = _extract_company_name(state.get("clarified_query", ""))
    if company_name and not _results_mention_company(company_name, search_data):
        logger.warning(
            "Research Agent | search results do not mention expected company "
            f"({company_name!r}) — confidence=1"
        )
        return {
            "research_findings": (
                "Search results appear to be about a different company or topic. "
                f"No results mentioned {company_name}."
            ),
            "research_sources": [],
            "confidence_score": 1,
            "research_attempts": attempt,
        }

    # Short-circuit: if Tavily returned nothing, skip the LLM call
    if not formatted.strip():
        logger.warning("Research Agent | Tavily returned no results — confidence=0")
        return {
            "research_findings": "No results found for the given query.",
            "research_sources": [],
            "confidence_score": 0,
            "research_attempts": attempt,
        }

    session_id = state.get("session_id", "")
    start_time = time.monotonic()
    token_cb = TokenStreamCallback(ws_manager, session_id, "research") if session_id else None

    if session_id:
        ws_manager.emit(session_id, {"type": "agent_start", "agent": "research"})

    llm = get_groq_llm(
        config.RESEARCH_MODEL,
        temperature=0.0,
        streaming=bool(token_cb),
    )

    # Build gap context string for the prompt (only on retry)
    gaps_note = ""
    if state.get("identified_gaps"):
        gaps_str = "\n".join(f"  • {g}" for g in state["identified_gaps"])
        gaps_note = (
            f"\n\nThe previous validation pass identified these gaps — "
            f"address them specifically:\n{gaps_str}"
        )

    task_msg = HumanMessage(
        content=(
            f"Query: {state['clarified_query']}\n\n"
            f"Search results:\n{formatted}"
            f"{gaps_note}\n\n"
            "Summarise findings directly relevant to the query. "
            "Include specific facts, figures, and dates where present. "
            "Score your confidence (0–10) in how well the data answers the query. "
            "List source URLs."
        )
    )

    result: ResearchOutput = call_with_structured_output(
        llm=llm,
        messages=[SystemMessage(content=_load_system_prompt()), task_msg],
        output_schema=ResearchOutput,
        callbacks=[token_cb] if token_cb else None,
    )

    if session_id:
        summary = token_cb.summary() if token_cb else {"token_count": 0, "elapsed_ms": int((time.monotonic() - start_time) * 1000)}
        ws_manager.emit(
            session_id,
            {"type": "agent_end", "agent": "research", **summary},
        )

    # Truncate before writing to state — prevents context bloat on next turn
    trimmed_findings = trim_research_findings(result.research_findings)

    logger.info(
        f"Research Agent | confidence={result.confidence_score} "
        f"| sources={len(result.sources)} | attempt={attempt}"
    )

    return {
        "research_findings": trimmed_findings,
        "research_sources": result.sources,
        "confidence_score": result.confidence_score,
        "research_attempts": attempt,
    }
