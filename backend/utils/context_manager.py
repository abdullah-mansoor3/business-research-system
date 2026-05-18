"""
utils/context_manager.py — Smart context management for multi-turn conversations.

Goals:
  - Keep each agent's input focused on what it needs (signal > noise).
  - Prevent context window explosion over long sessions.
  - Preserve entity/key-fact context without LLM summarisation overhead.

Strategy:
  - Sliding window: keep the most recent CONTEXT_WINDOW_SIZE messages verbatim.
  - Older messages are dropped — key entity context (company name, clarified query)
    persists in state fields (clarified_query, research_findings), not the message list.
  - Research findings are truncated at MAX_RESEARCH_FINDINGS_CHARS with a clean
    sentence boundary cut to avoid mid-sentence confusion.

Note: We deliberately avoid LLM-based summarisation here. Adding an LLM call
to every agent invocation doubles latency and API costs for marginal benefit.
The state fields carry the essential context forward.
"""
from __future__ import annotations
import logging
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
import config

logger = logging.getLogger(__name__)


def trim_research_findings(findings: str) -> str:
    """
    Truncate research findings to MAX_RESEARCH_FINDINGS_CHARS.

    Tries to cut at the last sentence boundary (period) within the limit
    to avoid mid-sentence breaks. Falls back to hard truncation if no
    clean boundary exists in the final 25% of the budget.
    """
    if not findings or len(findings) <= config.MAX_RESEARCH_FINDINGS_CHARS:
        return findings

    truncated = findings[: config.MAX_RESEARCH_FINDINGS_CHARS]

    # Find the last sentence-ending period in the last 25% of the budget
    boundary_start = int(config.MAX_RESEARCH_FINDINGS_CHARS * 0.75)
    last_period = truncated.rfind(".", boundary_start)

    if last_period != -1:
        truncated = truncated[: last_period + 1]
    # else: hard cut (no sentence boundary found — rare)

    logger.debug(
        f"Research findings truncated: {len(findings)} → {len(truncated)} chars"
    )
    return truncated + "\n[Content truncated — token budget reached]"


def get_context_window(
    messages: list[BaseMessage],
    window_size: int = config.CONTEXT_WINDOW_SIZE,
) -> list[BaseMessage]:
    """
    Return the most recent `window_size` messages from conversation history.

    Preserves any SystemMessage at index 0 unconditionally — it contains
    agent instructions that must always be present.

    Older messages beyond the window are silently dropped. Their key content
    (entity names, prior query) is preserved in state fields (clarified_query,
    research_findings) — not in the message list.
    """
    if not messages:
        return []

    # Separate leading SystemMessage from conversation turns
    has_system = isinstance(messages[0], SystemMessage)
    system_msgs: list[BaseMessage] = messages[:1] if has_system else []
    conversation: list[BaseMessage] = messages[1:] if has_system else list(messages)

    if len(conversation) <= window_size:
        return system_msgs + conversation

    # Keep only the most recent `window_size` conversation messages
    windowed = conversation[-window_size:]
    dropped = len(conversation) - window_size
    logger.debug(f"Context window: dropped {dropped} older messages, kept {window_size}")

    return system_msgs + windowed


def build_agent_context(
    messages: list[BaseMessage],
    clarified_query: str,
    research_findings: str = "",
    identified_gaps: list[str] | None = None,
) -> list[BaseMessage]:
    """
    Construct a focused message list for an agent call.

    Combines windowed conversation history with a synthetic [CONTEXT BLOCK]
    message that surfaces the most relevant state fields explicitly.
    This prevents agents from having to hunt through message history for
    entity or query context — reducing the risk of misidentification.

    The context block is a HumanMessage so it lands in the `user` turn slot,
    which all models parse reliably.
    """
    windowed = get_context_window(messages)
    context_parts: list[str] = []

    if clarified_query:
        context_parts.append(f"Current query: {clarified_query}")

    if research_findings:
        trimmed = trim_research_findings(research_findings)
        context_parts.append(f"Research findings:\n{trimmed}")

    if identified_gaps:
        gaps_str = "\n".join(f"  • {g}" for g in identified_gaps)
        context_parts.append(f"Data gaps to address on this attempt:\n{gaps_str}")

    if not context_parts:
        return windowed

    context_block = HumanMessage(
        content=(
            "[CONTEXT BLOCK — structured state summary for this agent turn]\n"
            + "\n\n".join(context_parts)
            + "\n[END CONTEXT BLOCK]"
        )
    )

    return windowed + [context_block]
