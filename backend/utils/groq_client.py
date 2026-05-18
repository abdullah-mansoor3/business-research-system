"""
utils/groq_client.py — Groq LLM client with retry, backoff, and structured output.

All LLM calls in the system route through these two functions:
  - call_with_structured_output(): for Clarity / Research / Validator agents
  - call_with_text_output():        for Synthesis agent

Retry logic targets Groq's free-tier rate limits (429) and transient 5xx errors.
Non-retryable errors propagate immediately so callers see real failure reasons.
"""
from __future__ import annotations
import time
import logging
import random
import re
from typing import Type, TypeVar, Iterable
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage
import config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def get_groq_llm(model: str, temperature: float = 0.0, streaming: bool = False) -> ChatGroq:
    """
    Instantiate a ChatGroq client.

    temperature=0.0 by default for all agents — determinism is a higher
    priority than creativity everywhere except Synthesis.
    max_retries=0 because we manage retries ourselves with backoff.
    """
    return ChatGroq(
        model=model,
        api_key=config.GROQ_API_KEY,
        temperature=temperature,
        streaming=streaming,
        max_retries=0,
    )


def _parse_retry_after_seconds(message: str) -> float | None:
    """Extract a suggested retry delay (seconds) from a Groq error message."""
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", message, re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _sleep_with_jitter(delay: float) -> None:
    jitter = delay * config.GROQ_RETRY_JITTER
    sleep_for = delay + random.uniform(0, jitter)
    time.sleep(sleep_for)


def call_with_structured_output(
    llm: ChatGroq,
    messages: list[BaseMessage],
    output_schema: Type[T],
    max_retries: int = config.GROQ_MAX_RETRIES,
    callbacks: Iterable | None = None,
) -> T:
    """
    Invoke Groq with a Pydantic schema enforced via with_structured_output().
    Retries on rate-limit and transient server errors with exponential backoff.

    Raises:
        RuntimeError: if all retry attempts are exhausted.
        Any non-retryable exception: propagated immediately.
    """
    structured_llm = llm.with_structured_output(output_schema)
    delay = config.GROQ_RETRY_BASE_DELAY

    for attempt in range(max_retries):
        try:
            cb_list = list(callbacks or [])
            if cb_list:
                return structured_llm.invoke(messages, config={"callbacks": cb_list})
            return structured_llm.invoke(messages)
        except Exception as exc:
            err = str(exc).lower()
            is_retryable = any(code in err for code in ("429", "rate_limit", "503", "502", "timeout"))

            retry_after = _parse_retry_after_seconds(str(exc))
            if retry_after is not None:
                delay = max(delay, retry_after)
            elif "429" in err or "rate_limit" in err:
                delay = max(delay, config.GROQ_RATE_LIMIT_FALLBACK_DELAY)

            if is_retryable and attempt < max_retries - 1:
                logger.warning(
                    f"Groq retryable error (attempt {attempt + 1}/{max_retries}): "
                    f"{exc}. Retrying in {delay:.1f}s."
                )
                _sleep_with_jitter(delay)
                delay = min(delay * 2, config.GROQ_RETRY_MAX_DELAY)
                continue

            # Either not retryable, or final attempt — propagate
            raise

    # Unreachable, but satisfies type checker
    raise RuntimeError(f"Groq structured call failed after {max_retries} attempts.")


def call_with_text_output(
    llm: ChatGroq,
    messages: list[BaseMessage],
    max_retries: int = config.GROQ_MAX_RETRIES,
    callbacks: Iterable | None = None,
) -> str:
    """
    Invoke Groq and return raw text content (used by Synthesis Agent).
    Same retry logic as call_with_structured_output.
    """
    delay = config.GROQ_RETRY_BASE_DELAY

    for attempt in range(max_retries):
        try:
            cb_list = list(callbacks or [])
            if cb_list:
                response = llm.invoke(messages, config={"callbacks": cb_list})
            else:
                response = llm.invoke(messages)
            return response.content
        except Exception as exc:
            err = str(exc).lower()
            is_retryable = any(code in err for code in ("429", "rate_limit", "503", "502", "timeout"))

            retry_after = _parse_retry_after_seconds(str(exc))
            if retry_after is not None:
                delay = max(delay, retry_after)
            elif "429" in err or "rate_limit" in err:
                delay = max(delay, config.GROQ_RATE_LIMIT_FALLBACK_DELAY)

            if is_retryable and attempt < max_retries - 1:
                logger.warning(
                    f"Groq retryable error (attempt {attempt + 1}/{max_retries}): "
                    f"{exc}. Retrying in {delay:.1f}s."
                )
                _sleep_with_jitter(delay)
                delay = min(delay * 2, config.GROQ_RETRY_MAX_DELAY)
                continue

            raise

    raise RuntimeError(f"Groq text call failed after {max_retries} attempts.")
