"""
graph/state.py — Shared state schema for the LangGraph agent graph.

Design rules:
  - `messages` uses add_messages: append-only, never overwritten.
  - Routing fields (clarity_status, confidence_score, etc.) are written by
    exactly one agent and read by the edge routing functions. No other node
    should mutate another agent's routing field.
  - `research_attempts` lives in state (not a local var) so it survives
    graph cycles during the research→validator→research loop.
  - Optional fields are initialised to empty string / 0 / [] at graph entry
    (see main.py) — TypedDict does not enforce defaults at runtime.
"""
from __future__ import annotations
from typing import Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class GraphState(TypedDict):
    # ── Conversation ──────────────────────────────────────────────────────────
    # add_messages reducer: new messages appended, never replaced.
    messages: Annotated[list[BaseMessage], add_messages]
    # Unique per session; used by MemorySaver to isolate checkpoints.
    session_id: str

    # ── Query Tracking ────────────────────────────────────────────────────────
    original_query: str     # Raw user input as typed — never mutated after set
    clarified_query: str    # Rewritten query after Clarity Agent resolves entity refs

    # ── Routing Signals (one owner per field) ─────────────────────────────────
    clarity_status: str         # Owner: Clarity Agent   | "clear" | "needs_clarification"
    confidence_score: int       # Owner: Research Agent  | 0–10
    validation_result: str      # Owner: Validator Agent | "sufficient" | "insufficient"
    research_attempts: int      # Owner: Research Agent  | loop counter, capped at MAX_RESEARCH_ATTEMPTS

    # ── Research Data ─────────────────────────────────────────────────────────
    research_findings: str      # Truncated summary of Tavily results
    research_sources: list[str] # Source URLs from Tavily
    identified_gaps: list[str]  # Written by Validator; read by Research on retry

    # ── Output ────────────────────────────────────────────────────────────────
    final_response: str         # User-facing response from Synthesis Agent

    # ── Interrupt Control ─────────────────────────────────────────────────────
    clarification_question: str # Surfaced to user when Clarity Agent needs input
