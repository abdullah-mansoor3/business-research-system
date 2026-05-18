"""
agents/clarity_agent.py — Clarity Agent node.

Role: Binary classifier. Determines whether a query is specific enough to
research, or whether the user must be asked for clarification.

Scope (enforced in prompt — do NOT expand here):
  - Classify clarity_status: "clear" | "needs_clarification"
  - Resolve entity references from conversation history (follow-ups)
  - Produce a resolved_query and, if needed, a clarification_question

Out of scope for this agent:
  - Researching anything
  - Validating data quality
  - Generating responses

Model: llama-3.1-8b-instant (smaller model — this is a classification task,
not a reasoning task. Saves tokens and cuts latency for every turn.)

Output: ClarityOutput (structured via Pydantic + with_structured_output)
"""
from __future__ import annotations
import logging
from langchain_core.messages import SystemMessage, HumanMessage
import re
from graph.state import GraphState
from agents.schemas import ClarityOutput
from utils.groq_client import get_groq_llm, call_with_structured_output
from utils.context_manager import get_context_window
from utils.ws_manager import manager as ws_manager, TokenStreamCallback
import config
import time

logger = logging.getLogger(__name__)


_VAGUE_QUERY_PATTERNS = [
    re.compile(r"\bbig\s+tech\b", re.IGNORECASE),
    re.compile(r"\btech\s+company\b", re.IGNORECASE),
    re.compile(r"\bthe\s+company\b", re.IGNORECASE),
    re.compile(r"\ba\s+company\b", re.IGNORECASE),
    re.compile(r"\bhow\s+is\s+the\s+market\b", re.IGNORECASE),
    re.compile(r"\bthe\s+market\b", re.IGNORECASE),
]


def _is_vague_no_history(query: str, messages: list) -> bool:
    if len(messages) > 1:
        return False
    return any(pattern.search(query) for pattern in _VAGUE_QUERY_PATTERNS)


def _load_system_prompt() -> str:
    """Load the Clarity Agent system prompt from file. Returns placeholder if not yet written."""
    try:
        with open("prompts/clarity.txt", "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                return content
    except FileNotFoundError:
        pass
    # Placeholder — will be replaced when prompts are written
    return "CLARITY_AGENT_SYSTEM_PROMPT_PLACEHOLDER"


def run(state: GraphState) -> dict:
    """
    Clarity Agent node function.

    Reads:  messages, original_query
    Writes: clarity_status, clarified_query, clarification_question

    Behaviour:
      - Builds a focused message list (windowed history + task instruction)
      - Calls Groq with structured output schema (ClarityOutput)
      - Returns only the fields this agent owns — no touching research fields
    """
    logger.info(f"Clarity Agent | query={state['original_query']!r}")

    if _is_vague_no_history(state["original_query"], state.get("messages", [])):
        return {
            "clarity_status": "needs_clarification",
            "clarified_query": "",
            "clarification_question": "Which specific company would you like me to research?",
        }

    session_id = state.get("session_id", "")
    start_time = time.monotonic()
    token_cb = TokenStreamCallback(ws_manager, session_id, "clarity") if session_id else None

    if session_id:
        ws_manager.emit(session_id, {"type": "agent_start", "agent": "clarity"})

    llm = get_groq_llm(
        config.CLARITY_MODEL,
        temperature=0.0,
        streaming=bool(token_cb),
    )

    # Windowed history gives the agent follow-up context without flooding it
    windowed = get_context_window(state["messages"])

    task_msg = HumanMessage(
        content=(
            f"Evaluate this query for clarity:\n"
            f'"{state["original_query"]}"\n\n'
            "Check the conversation history above for prior entity context. "
            "If the current query is a follow-up, resolve it to the most recently "
            "mentioned company and mark as clear if there was a company mentioned. "
            "If no specific company is named and history does not resolve it, "
            "mark needs_clarification. Never guess a company."
        )
    )

    messages_to_send = [SystemMessage(content=_load_system_prompt())] + windowed + [task_msg]

    try:
        result: ClarityOutput = call_with_structured_output(
            llm=llm,
            messages=messages_to_send,
            output_schema=ClarityOutput,
            callbacks=[token_cb] if token_cb else None,
        )
    except Exception as exc:
        logger.error(f"Clarity Agent LLM call failed: {exc}", exc_info=True)
        if session_id:
            ws_manager.emit(session_id, {
                "type": "error",
                "agent": "clarity",
                "error": str(exc),
            })
        raise

    if session_id:
        summary = token_cb.summary() if token_cb else {"token_count": 0, "elapsed_ms": int((time.monotonic() - start_time) * 1000)}
        ws_manager.emit(
            session_id,
            {"type": "agent_end", "agent": "clarity", **summary},
        )

    logger.info(
        f"Clarity Agent | status={result.clarity_status} "
        f"| resolved={result.resolved_query!r}"
    )

    return {
        "clarity_status": result.clarity_status,
        "clarified_query": result.resolved_query,
        "clarification_question": result.clarification_question or "",
    }
