"""
agents/schemas.py — Pydantic output schemas for structured agent responses.

Used with LangChain's `with_structured_output()` to guarantee parseable,
typed outputs from Groq. Agents that produce structured output (Clarity,
Research, Validator) use these schemas. Synthesis produces free-form text.

Each schema is intentionally minimal — only fields the agent owns.
Cross-agent field contamination is a design error, not a runtime error.
"""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


class ClarityOutput(BaseModel):
    """Structured output from the Clarity Agent."""

    clarity_status: Literal["clear", "needs_clarification"] = Field(
        description=(
            "clear: query has an identifiable company/entity and a specific question. "
            "needs_clarification: query is too vague to research without more info."
        )
    )
    resolved_query: str = Field(
        description=(
            "The query as fully understood. If the query referenced an entity from "
            "conversation history (e.g. 'their CEO'), rewrite it with the explicit entity. "
            "If already specific, return the original query unchanged."
        )
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description=(
            "A single, specific question to ask the user to resolve ambiguity. "
            "Only populated when clarity_status is needs_clarification. "
            "Must not be present when clarity_status is clear."
        ),
    )


class ResearchOutput(BaseModel):
    """Structured output from the Research Agent."""

    research_findings: str = Field(
        description=(
            "Summarised research findings relevant to the query. "
            "Include specific facts, figures, dates, and named sources. "
            "Do not pad with filler text."
        )
    )
    confidence_score: int = Field(
        ge=0,
        le=10,
        description=(
            "Self-assessed confidence in data quality and completeness. "
            "0 = no relevant results found. "
            "5 = partial data, missing key aspects. "
            "10 = comprehensive, specific, recent data directly answering the query."
        ),
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs from search results that support the findings.",
    )


class ValidatorOutput(BaseModel):
    """Structured output from the Validator Agent."""

    validation_result: Literal["sufficient", "insufficient"] = Field(
        description=(
            "sufficient: findings contain enough specific, relevant, accurate data "
            "to answer the original query. "
            "insufficient: findings are vague, incomplete, off-topic, or contradictory."
        )
    )
    identified_gaps: list[str] = Field(
        default_factory=list,
        description=(
            "Specific, actionable data gaps the Research Agent must fill on retry. "
            "Each gap should be precise (e.g. 'Missing Q3 2024 revenue figures'). "
            "Empty list if validation_result is sufficient."
        ),
    )
    recommendation: Optional[str] = Field(
        default=None,
        description=(
            "Optional: a specific search strategy for the next research attempt. "
            "Only provided when validation_result is insufficient."
        ),
    )
