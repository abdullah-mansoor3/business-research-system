"""
graph/builder.py — LangGraph graph construction and compilation.

Graph topology:
  START
    └─► [clarity]
          ├─► (needs_clarification) → interrupt() → resume → [clarity] re-eval
          └─► (clear) → [research]
                ├─► (confidence >= CONFIDENCE_THRESHOLD) → [synthesis]
                └─► (confidence < CONFIDENCE_THRESHOLD) → [validator]
                      ├─► (sufficient OR attempts >= MAX) → [synthesis]
                      └─► (insufficient AND attempts < MAX) → [research]  ← loop
                                                         [synthesis]
                                                              └─► END

Human-in-the-loop:
  LangGraph's interrupt() primitive is called inside clarity_node when the
  Clarity Agent returns needs_clarification. This pauses graph execution at
  the checkpoint. The calling application reads clarification_question from
  state, asks the user, then resumes with:
    graph.invoke(Command(resume=user_answer), config=thread_config)
  interrupt() returns user_answer, the node continues, and the Clarity Agent
  re-evaluates with the enriched message history.

MemorySaver:
  Thread-scoped in-memory checkpointing. Each session gets a unique thread_id.
  For production, swap to SqliteSaver or PostgresSaver — the API is identical.
"""
from __future__ import annotations
import logging
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from graph.state import GraphState
from agents import clarity_agent, research_agent, validator_agent, synthesis_agent
import config

logger = logging.getLogger(__name__)


# ── Node functions ─────────────────────────────────────────────────────────────

def clarity_node(state: GraphState) -> dict:
    """
    Clarity Agent node with built-in human-in-the-loop interrupt.

    Flow:
      1. Run Clarity Agent on the current state.
      2. If clear → return result immediately (routing continues to research).
      3. If needs_clarification → call interrupt(question).
           - Graph execution pauses here.
           - Application surfaces the question to the user.
           - On resume, interrupt() returns the user's answer string.
      4. Append the user's answer to messages and re-run the Clarity Agent
         with the enriched context.
      5. Return the re-evaluation result (should be "clear" now).

    Note: We re-run the Clarity Agent inline after the interrupt (step 4)
    rather than routing back to the clarity node via a graph edge, because
    doing it inline keeps the state update atomic and avoids an extra
    MemorySaver checkpoint round-trip.
    """
    result = clarity_agent.run(state)

    if result["clarity_status"] != "needs_clarification":
        # Happy path: query is clear, no interrupt needed
        return result

    # ── Human-in-the-loop interrupt ────────────────────────────────────────────
    clarification_q = result.get("clarification_question") or "Could you clarify your query?"
    logger.info(f"Clarity Agent | interrupting | question={clarification_q!r}")

    # Write clarification_question to state before interrupting so the
    # application layer can read it from the checkpoint
    # (interrupt() itself carries the question value, but state is the
    # canonical store for the frontend to poll)
    state.update(
        {
            "clarity_status": result.get("clarity_status", "needs_clarification"),
            "clarified_query": result.get("clarified_query", ""),
            "clarification_question": clarification_q,
        }
    )
    user_answer: str = interrupt(clarification_q)

    logger.info(f"Clarity Agent | resumed | user_answer={user_answer!r}")

    # Build updated state with the user's clarification appended to messages
    updated_messages = list(state.get("messages", [])) + [HumanMessage(content=user_answer)]
    updated_state: GraphState = {
        **state,
        **result,                                # includes clarity_status="needs_clarification"
        "messages": updated_messages,
        "original_query": user_answer,           # Re-evaluate against the clarification
        "clarification_question": clarification_q,
    }

    # Re-run Clarity Agent with the enriched message history
    re_result = clarity_agent.run(updated_state)
    logger.info(f"Clarity Agent | post-clarification status={re_result['clarity_status']!r}")

    return {
        **re_result,
        # Persist the user's clarification message into graph state
        "messages": [HumanMessage(content=user_answer)],
        "clarification_question": clarification_q,
    }


def research_node(state: GraphState) -> dict:
    return research_agent.run(state)


def validator_node(state: GraphState) -> dict:
    return validator_agent.run(state)


def synthesis_node(state: GraphState) -> dict:
    return synthesis_agent.run(state)


# ── Routing / conditional edge functions ──────────────────────────────────────

def route_after_clarity(state: GraphState) -> str:
    """
    Route after the Clarity node.
    By the time we reach this function, the interrupt (if any) has already
    been handled inside clarity_node. clarity_status should be "clear".
    If re-evaluation still returned needs_clarification (edge case), we
    route to research anyway — one clarification cycle is the spec limit.
    """
    return "research"


def route_after_research(state: GraphState) -> str:
    """
    Route based on Research Agent's self-reported confidence score.

    >= CONFIDENCE_THRESHOLD → skip Validator, go straight to Synthesis
    <  CONFIDENCE_THRESHOLD → send to Validator for independent quality check
    """
    score = state.get("confidence_score", 0)
    destination = "synthesis" if score >= config.CONFIDENCE_THRESHOLD else "validator"
    logger.debug(f"route_after_research | confidence={score} → {destination}")
    return destination


def route_after_validator(state: GraphState) -> str:
    """
    Route based on Validator's assessment.

    sufficient → Synthesis
    insufficient AND attempts < MAX → loop back to Research (purposeful retry)
    insufficient AND attempts >= MAX → Synthesis (circuit breaker; handled in validator_node)
    """
    result = state.get("validation_result", "insufficient")
    attempts = state.get("research_attempts", 0)

    if result == "sufficient" or attempts >= config.MAX_RESEARCH_ATTEMPTS:
        logger.debug(f"route_after_validator | result={result}, attempts={attempts} → synthesis")
        return "synthesis"

    logger.debug(f"route_after_validator | result={result}, attempts={attempts} → research (retry)")
    return "research"


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_graph() -> tuple:
    """
    Construct, compile, and return the LangGraph graph + checkpointer.

    Returns:
        (compiled_graph, checkpointer)
        The checkpointer is returned separately so callers can inspect
        or clear state for testing.
    """
    checkpointer = MemorySaver()
    builder = StateGraph(GraphState)

    # Register nodes
    builder.add_node("clarity", clarity_node)
    builder.add_node("research", research_node)
    builder.add_node("validator", validator_node)
    builder.add_node("synthesis", synthesis_node)

    # Entry point
    builder.add_edge(START, "clarity")

    # Clarity → Research (interrupt handled inside node, not as a graph edge)
    builder.add_conditional_edges(
        "clarity",
        route_after_clarity,
        {"research": "research"},
    )

    # Research → Validator OR Synthesis
    builder.add_conditional_edges(
        "research",
        route_after_research,
        {"validator": "validator", "synthesis": "synthesis"},
    )

    # Validator → Research (loop) OR Synthesis
    builder.add_conditional_edges(
        "validator",
        route_after_validator,
        {"research": "research", "synthesis": "synthesis"},
    )

    # Synthesis → END
    builder.add_edge("synthesis", END)

    graph = builder.compile(checkpointer=checkpointer)
    logger.info("Graph compiled successfully.")
    return graph, checkpointer
