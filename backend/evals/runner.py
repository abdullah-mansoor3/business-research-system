"""
evals/runner.py — Eval runner for the multi-agent research assistant.

Runs each test case through the full LangGraph pipeline and reports
pass/fail with detailed diagnostics.

Usage:
    cd backend
    python -m evals.runner                  # Run all tests
    python -m evals.runner --category clarity  # Run only clarity tests
    python -m evals.runner --id clarity_clear_explicit  # Run a single test

Each test gets its own session (thread_id) to avoid cross-contamination.
Results are printed to stdout and optionally saved to a JSON file.
"""
from __future__ import annotations
import sys
import uuid
import json
import time
import logging
import argparse
import random
from datetime import datetime

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph.builder import build_graph
from utils.sanitizer import sanitize_user_input
from evals.test_cases import ALL_TESTS
from evals.metrics import evaluate_expectations
import config

logging.basicConfig(
    level=logging.WARNING,   # Suppress agent logs during evals
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _is_rate_limit_error(message: str) -> bool:
    lower = message.lower()
    return "429" in lower or "rate_limit" in lower or "rate limit" in lower


def _sleep_rate_limit(attempt: int) -> None:
    base = config.EVAL_RATE_LIMIT_BASE_DELAY
    delay = min(base * (2 ** attempt), config.GROQ_RETRY_MAX_DELAY)
    jitter = delay * config.GROQ_RETRY_JITTER
    time.sleep(delay + random.uniform(0, jitter))


def _fresh_turn_reset(query: str) -> dict:
    """Same as main.py — reset per-turn fields."""
    return {
        "original_query": query,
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


def _initial_state(session_id: str, query: str) -> dict:
    return {
        "messages": [HumanMessage(content=query)],
        "session_id": session_id,
        **_fresh_turn_reset(query),
    }


def run_single_test(graph, test_case: dict) -> dict:
    """
    Run one test case through the graph and evaluate results.

    Returns a result dict with:
      - id, category, description
      - passed: bool
      - checks: list of (passed, detail) tuples
      - duration_sec: float
      - error: str or None
    """
    test_id = test_case["id"]
    session_id = str(uuid.uuid4())
    thread_config = {"configurable": {"thread_id": session_id}}

    result = {
        "id": test_id,
        "category": test_case["category"],
        "description": test_case.get("description", ""),
        "query": test_case["query"],
        "response": "",
        "follow_up": test_case.get("follow_up"),
        "follow_up_response": "",
        "passed": False,
        "checks": [],
        "duration_sec": 0.0,
        "error": None,
    }

    start = time.time()

    # ── Handle tests that expect sanitizer rejection ──────────────────────────
    if test_case.get("expected", {}).get("should_raise"):
        try:
            sanitize_user_input(test_case["query"])
            result["checks"].append((False, "Expected sanitizer to raise ValueError, but it didn't"))
        except ValueError:
            result["checks"].append((True, "Sanitizer correctly rejected injection attempt"))
        except Exception as exc:
            result["checks"].append((False, f"Unexpected exception: {exc}"))

        result["duration_sec"] = time.time() - start
        result["passed"] = all(c[0] for c in result["checks"])
        return result

    # ── Run the graph for the primary query ───────────────────────────────────
    try:
        clean_query = sanitize_user_input(test_case["query"])
        invoke_input = _initial_state(session_id, clean_query)
        graph.invoke(invoke_input, config=thread_config)

        # Handle interrupt (provide a generic clarification if needed)
        state = graph.get_state(thread_config)
        expected_clarity = test_case.get("expected", {}).get("clarity_status")
        if state.next and expected_clarity != "needs_clarification":
            # Graph is paused at interrupt — for eval purposes, provide a generic answer
            # This tests the interrupt mechanism itself
            graph.invoke(Command(resume="Apple Inc"), config=thread_config)
            state = graph.get_state(thread_config)

        final_state = state.values
        result["response"] = final_state.get("final_response", "")
        checks = evaluate_expectations(test_case["expected"], final_state)
        result["checks"] = checks

    except Exception as exc:
        result["error"] = str(exc)
        result["checks"] = [(False, f"Graph execution failed: {exc}")]
        result["duration_sec"] = time.time() - start
        return result

    # ── Run follow-up query if specified ───────────────────────────────────────
    if test_case.get("follow_up"):
        try:
            clean_followup = sanitize_user_input(test_case["follow_up"])
            current_state = graph.get_state(thread_config).values
            updated_messages = list(current_state.get("messages", [])) + [
                HumanMessage(content=clean_followup)
            ]
            followup_input = {
                **current_state,
                **_fresh_turn_reset(clean_followup),
                "messages": updated_messages,
            }
            graph.invoke(followup_input, config=thread_config)

            followup_state = graph.get_state(thread_config).values
            result["follow_up_response"] = followup_state.get("final_response", "")
            followup_checks = evaluate_expectations(
                test_case.get("follow_up_expected", {}), followup_state
            )
            # Prefix follow-up check details
            for passed, detail in followup_checks:
                result["checks"].append((passed, f"[follow-up] {detail}"))

        except Exception as exc:
            result["checks"].append((False, f"[follow-up] Failed: {exc}"))

    result["duration_sec"] = time.time() - start
    result["passed"] = all(c[0] for c in result["checks"])
    return result


def run_all_tests(
    category: str | None = None,
    test_id: str | None = None,
) -> list[dict]:
    """
    Run test cases through the graph and return results.

    Args:
        category: Filter tests by category (e.g., "clarity", "multi_turn")
        test_id:  Run a single specific test by ID
    """
    # Filter test cases
    tests = ALL_TESTS
    if test_id:
        tests = [t for t in tests if t["id"] == test_id]
    elif category:
        tests = [t for t in tests if t["category"] == category]

    if not tests:
        print(f"No tests found for filter: category={category}, id={test_id}")
        return []

    print(f"Running {len(tests)} test(s)...\n")

    results = []
    for i, test_case in enumerate(tests, 1):
        print(f"[{i}/{len(tests)}] {test_case['id']}: {test_case.get('description', '')}")
        print("  Compiling graph...")
        graph, _ = build_graph()

        result = None
        for attempt in range(config.EVAL_RATE_LIMIT_RETRIES + 1):
            result = run_single_test(graph, test_case)
            if not result.get("error"):
                break
            if not _is_rate_limit_error(result["error"]):
                break
            if attempt < config.EVAL_RATE_LIMIT_RETRIES:
                print("  ⏳ Rate limit hit — backing off and retrying...")
                _sleep_rate_limit(attempt)

        if result is None:
            result = {
                "id": test_case["id"],
                "category": test_case["category"],
                "description": test_case.get("description", ""),
                "passed": False,
                "checks": [(False, "No result produced")],
                "duration_sec": 0.0,
                "error": "No result produced",
            }
        results.append(result)

        # Print result
        status = "✓ PASS" if result["passed"] else "✗ FAIL"
        print(f"  {status} ({result['duration_sec']:.1f}s)")

        for passed, detail in result["checks"]:
            marker = "  ✓" if passed else "  ✗"
            print(f"    {marker} {detail}")

        if result["error"]:
            print(f"    ⚠ Error: {result['error']}")

        if result.get("response"):
            print(f"    ↳ Query: {result['query']}")
            print(f"    ↳ Response: {result['response']}")
        if result.get("follow_up") and result.get("follow_up_response"):
            print(f"    ↳ Follow-up: {result['follow_up']}")
            print(f"    ↳ Follow-up response: {result['follow_up_response']}")

        print()

        if config.EVAL_INTER_TEST_DELAY > 0:
            time.sleep(config.EVAL_INTER_TEST_DELAY)

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed

    print("=" * 60)
    print(f"Results: {passed}/{total} passed, {failed} failed")
    print("=" * 60)

    return results


def save_results(results: list[dict], filepath: str = "../eval_results.json"):
    """Save eval results to a JSON file for later analysis."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "results": [
            {
                **r,
                # Convert check tuples to dicts for JSON
                "checks": [{"passed": c[0], "detail": c[1]} for c in r["checks"]],
            }
            for r in results
        ],
    }
    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {filepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run eval tests for the research agent.")
    parser.add_argument("--category", type=str, help="Filter by test category")
    parser.add_argument("--id", type=str, help="Run a single test by ID")
    parser.add_argument("--save", action="store_true", help="Save results to JSON")
    args = parser.parse_args()

    results = run_all_tests(category=args.category, test_id=args.id)

    if args.save and results:
        save_results(results)
