"""
evals/metrics.py — Evaluation metrics and assertion helpers.

Each check_* function takes (expected, actual_state) and returns a
(passed: bool, detail: str) tuple. The runner aggregates these into
a per-test-case pass/fail with human-readable explanations.
"""
from __future__ import annotations


def check_field_equals(field: str, expected_value, actual_state: dict) -> tuple[bool, str]:
    """Check that a state field equals an expected value exactly."""
    actual = actual_state.get(field)
    passed = actual == expected_value
    detail = f"{field}: expected={expected_value!r}, actual={actual!r}"
    return passed, detail


def check_field_min(field: str, min_value: int, actual_state: dict) -> tuple[bool, str]:
    """Check that a numeric state field is >= a minimum."""
    actual = actual_state.get(field, 0)
    passed = actual >= min_value
    detail = f"{field}: expected >= {min_value}, actual={actual}"
    return passed, detail


def check_field_max(field: str, max_value: int, actual_state: dict) -> tuple[bool, str]:
    """Check that a numeric state field is <= a maximum."""
    actual = actual_state.get(field, 0)
    passed = actual <= max_value
    detail = f"{field}: expected <= {max_value}, actual={actual}"
    return passed, detail


def check_field_contains(field: str, substring: str, actual_state: dict) -> tuple[bool, str]:
    """Check that a string state field contains a substring (case-insensitive)."""
    actual = actual_state.get(field, "")
    passed = substring.lower() in (actual or "").lower()
    detail = f"{field}: expected to contain {substring!r}, actual={actual!r}"
    return passed, detail


def check_has_response(actual_state: dict) -> tuple[bool, str]:
    """Check that final_response is non-empty."""
    response = actual_state.get("final_response", "")
    passed = bool(response and len(response.strip()) > 10)
    detail = f"final_response: {'present' if passed else 'MISSING'} ({len(response)} chars)"
    return passed, detail


def evaluate_expectations(expected: dict, actual_state: dict) -> list[tuple[bool, str]]:
    """
    Run all applicable checks for a given expected dict against actual state.
    Returns a list of (passed, detail) tuples.

    Expected dict keys and their corresponding checks:
      - clarity_status           → exact match
      - confidence_score_min     → >= check
      - confidence_score_max     → <= check
      - has_final_response       → non-empty check
      - clarified_query_contains → substring check
      - research_attempts_max    → <= check
      - validation_result        → exact match
    """
    results = []

    if "clarity_status" in expected:
        results.append(check_field_equals("clarity_status", expected["clarity_status"], actual_state))

    if "confidence_score_min" in expected:
        results.append(check_field_min("confidence_score", expected["confidence_score_min"], actual_state))

    if "confidence_score_max" in expected:
        results.append(check_field_max("confidence_score", expected["confidence_score_max"], actual_state))

    if "has_final_response" in expected and expected["has_final_response"]:
        results.append(check_has_response(actual_state))

    if "clarified_query_contains" in expected:
        results.append(check_field_contains("clarified_query", expected["clarified_query_contains"], actual_state))

    if "research_attempts_max" in expected:
        results.append(check_field_max("research_attempts", expected["research_attempts_max"], actual_state))

    if "validation_result" in expected:
        results.append(check_field_equals("validation_result", expected["validation_result"], actual_state))

    return results
