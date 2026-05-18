# Multi-Agent Business Research Assistant

A multi-agent research system built with **LangGraph** that uses 4 specialized AI agents to research companies. Features real-time agent pipeline visualization, human-in-the-loop clarification, and multi-turn conversations.

## Architecture

```
START → [Clarity Agent] → [Research Agent] → [Validator Agent] → [Synthesis Agent] → END
              │                  ↑                   │
              │ (interrupt)      └───── retry ───────┘
              ↓                    (if insufficient
         [User clarifies]          & attempts < 3)
```

| Agent | Model | Role |
|---|---|---|
| **Clarity** | llama-3.1-8b-instant | Classifies query clarity, resolves follow-up references |
| **Research** | llama-3.3-70b-versatile | Searches via Tavily, scores confidence 0–10 |
| **Validator** | llama-3.3-70b-versatile | Independent quality gate, identifies data gaps |
| **Synthesis** | llama-3.3-70b-versatile | Produces structured, factual response |

## Quick Start

### 1. Backend Setup

```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # Add your GROQ_API_KEY and TAVILY_API_KEY
```

### 2. Run the Backend Server

```bash
cd backend
python server.py     # FastAPI on port 8000
```

Or use the CLI directly:

```bash
cd backend
python main.py       # Interactive terminal mode
```

### 3. Run the Frontend

```bash
cd frontend
npm install
npm run dev          # Vite dev server on port 5173
```

Open `http://localhost:5173` in your browser.

### 4. Run Evals

```bash
cd backend
python -m evals.runner                     # All tests
python -m evals.runner --category clarity  # Filter by category
python -m evals.runner --id clarity_clear_explicit  # Single test
python -m evals.runner --save              # Save results to JSON
```

## Project Structure

```
├── backend/
│   ├── agents/               # Agent node functions
│   │   ├── clarity_agent.py
│   │   ├── research_agent.py
│   │   ├── validator_agent.py
│   │   ├── synthesis_agent.py
│   │   └── schemas.py        # Pydantic output schemas
│   ├── graph/
│   │   ├── state.py          # GraphState TypedDict
│   │   └── builder.py        # Graph assembly + routing
│   ├── tools/
│   │   └── search.py         # Tavily search integration
│   ├── utils/
│   │   ├── groq_client.py    # LLM calls with retry + backoff
│   │   ├── context_manager.py # Sliding window + truncation
│   │   └── sanitizer.py      # Input sanitization + injection detection
│   ├── prompts/              # Plain-text system prompts
│   │   ├── clarity.txt
│   │   ├── research.txt
│   │   ├── validator.txt
│   │   └── synthesis.txt
│   ├── evals/                # Evaluation framework
│   │   ├── test_cases.py
│   │   ├── metrics.py
│   │   └── runner.py
│   ├── config.py             # All tuneable constants
│   ├── server.py             # FastAPI + SSE streaming
│   └── main.py               # CLI entry point
├── frontend/                 # Vite vanilla JS app
│   ├── src/
│   │   ├── main.js
│   │   └── style.css
│   └── index.html
├── .env.example
└── README.md
```

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key from [Groq Console](https://console.groq.com) |
| `TAVILY_API_KEY` | API key from [Tavily](https://tavily.com) |
