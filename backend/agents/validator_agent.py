"""
agents/validator_agent.py — Validator Agent node.

Role: Independent quality gate. Evaluates whether research_findings adequately
addresses the clarified_query. Critically: this agent does NOT trust the
Research Agent's self-reported confidence_score — it performs its own assessment.

Scope (enforced in prompt):
  - Assess data sufficiency against the clarified_query
  - Identify specific, actionable gaps if insufficient
  - Optionally recommend a search strategy for the next attempt

Out of scope:
  - Searching for data (Research Agent's job)
  - Generating user responses (Synthesis Agent's job)
  - Touching clarity_status or confidence_score

Circuit breaker: if research_attempts >= MAX_RESEARCH_ATTEMPTS, the node
returns "sufficient" without calling the LLM — forcing the graph to proceed
to Synthesis with best-effort data. This prevents infinite loops.

Model: llama-3.3-70b-versatile (needs rigorous reasoning to catch gaps)

Output: ValidatorOutput (structured)
"""
from __future__ import annotations
import logging
from langchain_core.messages import SystemMessage, HumanMessage
from graph.state import GraphState
from agents.schemas import ValidatorOutput
from utils.groq_client import get_groq_llm, call_with_structured_output
from utils.ws_manager import manager as ws_manager, TokenStreamCallback
import config
import time

logger = logging.getLogger(__name__)


def _load_system_prompt() -> str:
    try:
        with open("prompts/validator.txt", "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                return content
    except FileNotFoundError:
        pass
    return "VALIDATOR_AGENT_SYSTEM_PROMPT_PLACEHOLDER"


def run(state: GraphState) -> dict:
    """
    Validator Agent node function.

    Reads:  research_findings, clarified_query, research_attempts
    Writes: validation_result, identified_gaps
    """
    attempts = state.get("research_attempts", 0)
    logger.info(f"Validator Agent | attempts_so_far={attempts}")

    # ── Circuit breaker ────────────────────────────────────────────────────────
    # If max attempts already reached, don't waste an LLM call — force through.
    # Synthesis handles the degraded/incomplete data case gracefully.
    if attempts >= config.MAX_RESEARCH_ATTEMPTS:
        logger.warning(
            f"Validator Agent | max attempts ({config.MAX_RESEARCH_ATTEMPTS}) reached "
            f"— bypassing validation, routing to Synthesis."
        )
        return {
            "validation_result": "sufficient",   # Force forward
            "identified_gaps": state.get("identified_gaps", []),  # Carry existing gaps
        }

    session_id = state.get("session_id", "")
    start_time = time.monotonic()
    token_cb = TokenStreamCallback(ws_manager, session_id, "validator") if session_id else None

    if session_id:
        ws_manager.emit(session_id, {"type": "agent_start", "agent": "validator"})

    llm = get_groq_llm(
        config.VALIDATOR_MODEL,
        temperature=0.0,
        streaming=bool(token_cb),
    )

    task_msg = HumanMessage(
        content=(
            f"Query to validate against: {state['clarified_query']}\n\n"
            f"Research findings to assess:\n{state.get('research_findings', '(empty)')}\n\n"
            "Evaluate: do these findings provide specific, factual, relevant data "
            "that directly answers the query? "
            "If insufficient, list each missing data point as a concrete, searchable gap "
            "(e.g. 'Q3 2024 revenue figures' not just 'more financial data'). "
            "Be strict — vague or outdated data should be marked insufficient."
        )
    )

    result: ValidatorOutput = call_with_structured_output(
        llm=llm,
        messages=[SystemMessage(content=_load_system_prompt()), task_msg],
        output_schema=ValidatorOutput,
        callbacks=[token_cb] if token_cb else None,
    )

    if session_id:
        summary = token_cb.summary() if token_cb else {"token_count": 0, "elapsed_ms": int((time.monotonic() - start_time) * 1000)}
        ws_manager.emit(
            session_id,
            {"type": "agent_end", "agent": "validator", **summary},
        )

    logger.info(
        f"Validator Agent | result={result.validation_result} "
        f"| gaps={result.identified_gaps}"
    )

    return {
        "validation_result": result.validation_result,
        "identified_gaps": result.identified_gaps,
    }
