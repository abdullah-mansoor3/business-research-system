"""
config.py — Central configuration for the research assistant.

All tuneable constants live here. Nothing hardcoded elsewhere.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY not set. Add it to your .env file.")
if not TAVILY_API_KEY:
    raise EnvironmentError("TAVILY_API_KEY not set. Add it to your .env file.")

# ── Model Selection ───────────────────────────────────────────────────────────
# Clarity is a binary classification — the smaller model is faster and sufficient.
CLARITY_MODEL: str = "llama-3.1-8b-instant"
# All other agents need stronger multi-step reasoning.
RESEARCH_MODEL: str = "llama-3.3-70b-versatile"
VALIDATOR_MODEL: str = "llama-3.3-70b-versatile"
SYNTHESIS_MODEL: str = "llama-3.3-70b-versatile"

# ── Research Loop ─────────────────────────────────────────────────────────────
# Hard cap on research+validate cycles before forcing synthesis with best-effort data.
MAX_RESEARCH_ATTEMPTS: int = 3
# Research Agent self-score threshold: >= routes to Synthesis directly; < routes to Validator.
CONFIDENCE_THRESHOLD: int = 6

# ── Tavily Search ─────────────────────────────────────────────────────────────
TAVILY_MAX_RESULTS: int = 5
TAVILY_SEARCH_DEPTH: str = "advanced"   # "basic" is faster but shallower
TAVILY_INCLUDE_ANSWER: bool = True       # Tavily pre-summarised answer alongside raw results

# ── Context Window Management ─────────────────────────────────────────────────
# Number of recent messages to keep verbatim before older ones are dropped.
# Key entity context survives in clarified_query / research_findings state fields.
CONTEXT_WINDOW_SIZE: int = 8
# Max characters stored in research_findings in state. Prevents context bloat.
MAX_RESEARCH_FINDINGS_CHARS: int = 3000

# ── Groq Retry / Rate Limit ───────────────────────────────────────────────────
# Base retries for all calls (CLI, evals, and backend)
GROQ_MAX_RETRIES: int = 5
# Base delay in seconds; doubles on each retry (exponential backoff)
GROQ_RETRY_BASE_DELAY: float = 2.0
# Upper bound for any single retry sleep (seconds)
GROQ_RETRY_MAX_DELAY: float = 20.0
# Added wait when a rate-limit response does not include a retry hint (seconds)
GROQ_RATE_LIMIT_FALLBACK_DELAY: float = 3.0
# Jitter factor applied to retry sleeps (0.0–0.5 recommended)
GROQ_RETRY_JITTER: float = 0.2

# ── Input Sanitization ────────────────────────────────────────────────────────
MAX_USER_INPUT_LENGTH: int = 1000    # Hard char cap on raw user input before it touches any agent

# ── Eval Runner Rate Limit Handling ──────────────────────────────────────────
EVAL_RATE_LIMIT_RETRIES: int = 3
EVAL_RATE_LIMIT_BASE_DELAY: float = 4.0
EVAL_INTER_TEST_DELAY: float = 0.5
