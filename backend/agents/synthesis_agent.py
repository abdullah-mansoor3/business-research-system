"""
agents/synthesis_agent.py — Synthesis Agent node.

Role: Consume research findings and produce a clear, structured, user-facing
response. The only agent that produces free-form text output.

Critical constraint (enforced in prompt):
  NEVER hallucinate or invent data. If specific information is missing,
  state that explicitly rather than filling in with LLM-generated guesses.

Degraded data handling: if the graph hit MAX_RESEARCH_ATTEMPTS with
identified_gaps still present, Synthesis receives a [DEGRADED DATA NOTE]
in its context and must explicitly tell the user what could not be retrieved.

Scope:
  - Combine research_findings with conversation history context
  - Structure the response with clear sections
  - Reference prior session context where relevant (multi-turn continuity)
  - Append final_response to messages (persists in conversation history)

Out of scope:
  - Re-running searches
  - Re-evaluating data quality
  - Touching routing signal fields

Model: llama-3.3-70b-versatile with temperature=0.1 (slight warmth for narrative
quality — the only place in the system where zero-temp would hurt readability)

Output: free-form text → final_response state field + messages append
"""
from __future__ import annotations
import logging
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from graph.state import GraphState
from utils.groq_client import get_groq_llm, call_with_text_output
from utils.context_manager import get_context_window, trim_research_findings
from utils.ws_manager import manager as ws_manager, TokenStreamCallback
import config
import time

logger = logging.getLogger(__name__)


def _load_system_prompt() -> str:
    try:
        with open("prompts/synthesis.txt", "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                return content
    except FileNotFoundError:
        pass
    return "SYNTHESIS_AGENT_SYSTEM_PROMPT_PLACEHOLDER"


def run(state: GraphState) -> dict:
    """
    Synthesis Agent node function.

    Reads:  clarified_query, research_findings, research_sources,
            identified_gaps, research_attempts, messages
    Writes: final_response, messages (appends AIMessage)
    """
    logger.info("Synthesis Agent | generating final response")

    session_id = state.get("session_id", "")
    start_time = time.monotonic()
    token_cb = TokenStreamCallback(
        ws_manager,
        session_id,
        "synthesis",
        include_text=True,
    ) if session_id else None

    if session_id:
        ws_manager.emit(session_id, {"type": "agent_start", "agent": "synthesis"})

    llm = get_groq_llm(
        config.SYNTHESIS_MODEL,
        temperature=0.1,
        streaming=bool(token_cb),
    )

    # Windowed conversation history for multi-turn continuity
    windowed_history = get_context_window(state["messages"])
    trimmed_findings = trim_research_findings(state.get("research_findings", ""))

    # ── Degraded data notice ───────────────────────────────────────────────────
    # If max attempts hit AND gaps still exist, inform Synthesis explicitly so
    # it can communicate the limitation to the user rather than papering over it.
    attempts = state.get("research_attempts", 0)
    gaps = state.get("identified_gaps", [])
    degraded_note = ""

    if attempts >= config.MAX_RESEARCH_ATTEMPTS and gaps:
        gaps_str = "\n".join(f"  • {g}" for g in gaps)
        degraded_note = (
            "\n\n[DEGRADED DATA NOTE]\n"
            f"Maximum research attempts ({config.MAX_RESEARCH_ATTEMPTS}) were reached. "
            f"The following data points could not be fully retrieved:\n{gaps_str}\n"
            "You MUST clearly inform the user about what was and was not found. "
            "Do not present incomplete data as complete.\n"
            "[END DEGRADED DATA NOTE]"
        )

    sources_str = "\n".join(state.get("research_sources", [])) or "No sources available."

    task_msg = HumanMessage(
        content=(
            f"Query to answer: {state['clarified_query']}\n\n"
            f"Research findings:\n{trimmed_findings}\n\n"
            f"Sources:\n{sources_str}"
            f"{degraded_note}\n\n"
            "Generate a clear, well-structured response. "
            "Do NOT invent figures, names, or facts not present in the findings. "
            "If information is missing, say so explicitly."
        )
    )

    messages_to_send = (
        [SystemMessage(content=_load_system_prompt())]
        + windowed_history
        + [task_msg]
    )

    final_response = call_with_text_output(
        llm=llm,
        messages=messages_to_send,
        callbacks=[token_cb] if token_cb else None,
    )

    if session_id:
        summary = token_cb.summary() if token_cb else {"token_count": 0, "elapsed_ms": int((time.monotonic() - start_time) * 1000)}
        ws_manager.emit(
            session_id,
            {"type": "agent_end", "agent": "synthesis", **summary},
        )

    logger.info(f"Synthesis Agent | response_length={len(final_response)} chars")

    return {
        "final_response": final_response,
        # Append to conversation history so follow-up queries have context
        "messages": [AIMessage(content=final_response)],
    }
