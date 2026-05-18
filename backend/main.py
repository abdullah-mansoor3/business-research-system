"""
main.py — CLI entry point for the Multi-Agent Research Assistant.

Manages multi-turn sessions, interrupt handling, and per-turn state resets.
Replace with FastAPI endpoint wrappers when connecting the frontend.

Session design:
  - Each session gets a unique thread_id — MemorySaver isolates checkpoints.
  - On every new user turn after the first, per-turn routing fields are reset
    (research_attempts, confidence_score, etc.) but messages are preserved
    (add_messages reducer appends, never overwrites).
  - Interrupt detection: after graph.invoke(), check state.next — if non-empty,
    the graph is paused at an interrupt awaiting human input.
"""
from __future__ import annotations
import sys
import uuid
import logging
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph.builder import build_graph
from utils.sanitizer import sanitize_user_input

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _fresh_turn_reset(new_query: str) -> dict:
    """
    State fields to reset at the start of each new user turn.
    Messages are NOT here — they accumulate via the add_messages reducer.
    """
    return {
        "original_query": new_query,
        "clarified_query": "",
        "clarity_status": "",
        "confidence_score": 0,
        "validation_result": "",
        "research_attempts": 0,
        "research_findings": "",
        "research_sources": [],
        "identified_gaps": [],
        "final_response": "",
        "clarification_question": "",
    }


def _initial_state(session_id: str, first_query: str) -> dict:
    """Full initial state for the first message of a session."""
    return {
        "messages": [HumanMessage(content=first_query)],
        "session_id": session_id,
        **_fresh_turn_reset(first_query),
    }


def _handle_interrupt(graph, thread_config: dict) -> str | None:
    """
    Check if the graph is paused at an interrupt and retrieve the question.
    Returns the clarification question string, or None if not interrupted.
    """
    state = graph.get_state(thread_config)
    if not state.next:
        return None
    # Clarification question was written to state before interrupt() was called
    return state.values.get("clarification_question") or "Could you please clarify your query?"


def run_session() -> None:
    """
    Interactive CLI session loop. Runs until the user types 'exit'.

    Turn lifecycle:
      1. Get + sanitize user input
      2. Invoke graph (first turn: full state; subsequent turns: reset fields via Command)
      3. Check for interrupt → ask clarification → resume
      4. Print final_response
    """
    graph, _ = build_graph()
    session_id = str(uuid.uuid4())
    thread_config = {"configurable": {"thread_id": session_id}}

    print("\n" + "=" * 55)
    print("  Multi-Agent Research Assistant")
    print("  Ask about any company. Type 'exit' to quit.")
    print("=" * 55 + "\n")

    is_first_turn = True

    while True:
        try:
            raw_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break

        if raw_input.lower() in ("exit", "quit", "q"):
            print("Session ended.")
            break

        # ── Sanitize ───────────────────────────────────────────────────────────
        try:
            clean_input = sanitize_user_input(raw_input)
        except ValueError as exc:
            print(f"\n[!] {exc}\n")
            continue

        # ── Build graph input ──────────────────────────────────────────────────
        if is_first_turn:
            invoke_input = _initial_state(session_id, clean_input)
            is_first_turn = False
        else:
            # Subsequent turns: reset per-turn fields, append new message to history
            invoke_input = Command(
                update={
                    "messages": [HumanMessage(content=clean_input)],
                    **_fresh_turn_reset(clean_input),
                }
            )

        # ── Invoke graph ───────────────────────────────────────────────────────
        try:
            graph.invoke(invoke_input, config=thread_config)
        except Exception as exc:
            logger.error(f"Graph invocation failed: {exc}", exc_info=True)
            print(f"\n[Error] Something went wrong: {exc}\n")
            continue

        # ── Check for interrupt ────────────────────────────────────────────────
        clarification_q = _handle_interrupt(graph, thread_config)

        if clarification_q:
            # Graph is paused — surface the clarification question
            print(f"\nAssistant: {clarification_q}")

            try:
                raw_clarification = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nSession ended.")
                break

            try:
                clean_clarification = sanitize_user_input(raw_clarification)
            except ValueError as exc:
                print(f"\n[!] {exc}\n")
                # Resume with empty string to unblock the graph, then continue loop
                graph.invoke(Command(resume=""), config=thread_config)
                continue

            # Resume graph with user's clarification answer
            try:
                graph.invoke(Command(resume=clean_clarification), config=thread_config)
            except Exception as exc:
                logger.error(f"Graph resume failed: {exc}", exc_info=True)
                print(f"\n[Error] Could not resume after clarification: {exc}\n")
                continue

        # ── Extract and display response ───────────────────────────────────────
        final_state = graph.get_state(thread_config).values
        response = final_state.get("final_response", "")

        if response:
            print(f"\nAssistant:\n{response}\n")
        else:
            print("\n[!] No response generated. The graph may not have reached synthesis.\n")


if __name__ == "__main__":
    run_session()
