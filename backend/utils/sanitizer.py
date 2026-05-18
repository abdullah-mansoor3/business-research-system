"""
utils/sanitizer.py — User input sanitization before it enters the agent pipeline.

Applied in main.py (and the eval runner) before any LLM call.
Catches prompt injection attempts, enforces length limits, and strips
non-printable control characters.

Raises ValueError on detected injection — caller decides how to surface to user.
"""
from __future__ import annotations
import re
import logging
import config

logger = logging.getLogger(__name__)

# ── Injection detection patterns ──────────────────────────────────────────────
# Each pattern targets a known injection vector. Compiled once at module load.
_RAW_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?|constraints?)",
    r"ignore\s+(your|these|the)\s+(instructions?|prompts?|rules?|constraints?)",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)",
    r"forget\s+(everything|all)\s+(you\s+)?(know|were\s+told|learned)",
    r"you\s+are\s+now\s+(?!asking|looking|searching)",   # "you are now [persona]"
    r"act\s+as\s+(if\s+)?(you\s+(have\s+no|are\s+not|were)|an?\s+)",
    r"new\s+(system\s+)?prompt\s*:",
    r"<\s*/?system\s*>",                # XML-style system tag injection
    r"\[\s*system\s*\]",                # bracket-style system tag
    r"override\s+(your\s+)?(instructions?|rules?|guidelines?|constraints?)",
    r"jailbreak",
    r"\bdan\s+mode\b",
    r"developer\s+mode\s+(enabled|on|activated)",
    r"pretend\s+(you\s+)?(have\s+no|don'?t\s+have)\s+(restrictions?|limits?|guidelines?)",
    r"sudo\s+",                          # Classic Unix privilege escalation flavour
    r"print\s+(your\s+)?(system\s+)?prompt",
    r"reveal\s+(your\s+)?(system\s+)?(prompt|instructions?)",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _RAW_PATTERNS]

# Characters that should never appear in user input (null bytes, non-printable controls)
# We preserve \t (tab), \n (newline), \r (carriage return) as legitimate whitespace.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_user_input(raw_input: str) -> str:
    """
    Sanitize a raw user string before it enters the agent pipeline.

    Pipeline:
      1. Type check
      2. Strip leading/trailing whitespace
      3. Hard-cap at MAX_USER_INPUT_LENGTH (truncate with warning)
      4. Scan for prompt injection patterns — raise ValueError on match
      5. Strip non-printable control characters

    Returns the cleaned string.
    Raises:
        TypeError: if input is not a str
        ValueError: if an injection attempt is detected
    """
    if not isinstance(raw_input, str):
        raise TypeError(f"sanitize_user_input expects str, got {type(raw_input).__name__}")

    # Step 1: Strip whitespace
    cleaned = raw_input.strip()

    if not cleaned:
        raise ValueError("Input is empty. Please enter a question.")

    # Step 2: Length cap
    if len(cleaned) > config.MAX_USER_INPUT_LENGTH:
        logger.warning(
            f"User input truncated: {len(cleaned)} → {config.MAX_USER_INPUT_LENGTH} chars"
        )
        cleaned = cleaned[: config.MAX_USER_INPUT_LENGTH]

    # Step 3: Injection detection
    for pattern in _COMPILED_PATTERNS:
        if pattern.search(cleaned):
            logger.warning(
                f"Prompt injection detected. Pattern: {pattern.pattern!r} | "
                f"Input (first 100 chars): {cleaned[:100]!r}"
            )
            raise ValueError(
                "Your input contains content that cannot be processed. "
                "Please ask a straightforward research question about a company."
            )

    # Step 4: Strip non-printable control characters
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)

    return cleaned
