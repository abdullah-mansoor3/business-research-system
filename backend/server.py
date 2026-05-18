"""
server.py — FastAPI backend for the Multi-Agent Research Assistant.

Exposes HTTP endpoints for the frontend to:
  - Start a new chat session
  - Send a message (triggers the full agent graph)
  - Resume after a clarification interrupt
  - Stream agent events via SSE (Server-Sent Events)

Each session maps to a unique LangGraph thread_id, isolating state
via MemorySaver checkpoints.

SSE event types the frontend consumes:
  - agent_start:  {agent: "clarity"|"research"|"validator"|"synthesis"}
  - agent_end:    {agent: ..., result: {...}}
  - interrupt:    {question: "..."}
  - final:        {response: "..."}
  - error:        {message: "..."}
"""
from __future__ import annotations
import uuid
import logging
import sys
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.types import Command

from graph.builder import build_graph
from utils.sanitizer import sanitize_user_input
from utils.ws_manager import manager as ws_manager

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ── Application state (module-level singletons) ──────────────────────────────
# graph and sessions are initialised in the lifespan context manager below.
graph = None
sessions: dict[str, dict] = {}   # session_id → {thread_config, turn_count}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the LangGraph graph once at startup."""
    global graph
    compiled, _ = build_graph()
    graph = compiled
    ws_manager.set_loop(asyncio.get_event_loop())
    logger.info("FastAPI startup complete — graph compiled.")
    yield
    logger.info("FastAPI shutting down.")


app = FastAPI(
    title="Business Research Agent",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend dev server (Vite default port 5173) to call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────

class NewSessionResponse(BaseModel):
    session_id: str


class MessageRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=1000)


class ResumeRequest(BaseModel):
    session_id: str
    clarification: str = Field(min_length=1, max_length=1000)


class SessionHistoryResponse(BaseModel):
    """Serialisable conversation history entry."""
    role: str       # "human" | "ai"
    content: str


# ── Helper: per-turn state reset ──────────────────────────────────────────────

def _fresh_turn_reset(query: str) -> dict:
    """
    Reset per-turn routing fields. Messages are NOT reset here —
    they accumulate via the add_messages reducer.
    """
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
    """Full initial state for the first message of a session."""
    return {
        "messages": [HumanMessage(content=query)],
        "session_id": session_id,
        **_fresh_turn_reset(query),
    }


def _serialize_messages(messages: list[BaseMessage]) -> list[dict]:
    """Convert LangChain messages to JSON-serialisable dicts for the frontend."""
    result = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            result.append({"role": "human", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "ai", "content": msg.content})
    return result


# ── SSE streaming helper ─────────────────────────────────────────────────────

async def _stream_graph_run(session_id: str, invoke_input, thread_config: dict):
    """
    Run graph.stream() in a thread and yield SSE events as each node executes.

    LangGraph's stream() yields (node_name, state_update) tuples, which we
    convert to SSE events so the frontend can show real-time agent activity.
    """
    import json

    def _run_stream():
        """Blocking generator — runs in executor thread."""
        events = []
        try:
            logger.debug(f"Starting graph stream for session {session_id}")
            logger.debug(f"Invoke input type: {type(invoke_input)}, keys: {invoke_input.keys() if isinstance(invoke_input, dict) else 'N/A'}")
            for event in graph.stream(invoke_input, config=thread_config, stream_mode="updates"):
                logger.debug(f"Stream event: {list(event.keys()) if isinstance(event, dict) else type(event)}")
                events.append(event)
            logger.debug(f"Graph stream completed for session {session_id}, {len(events)} events")
        except Exception as exc:
            logger.error(f"Graph stream failed for session {session_id}: {exc}", exc_info=True)
            events.append({"__error__": str(exc)})
        return events

    # Run the blocking stream call in a thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    events = await loop.run_in_executor(None, _run_stream)

    logger.debug(f"Processing {len(events)} events for session {session_id}")

    for event in events:
        # Error case
        if isinstance(event, dict) and "__error__" in event:
            logger.error(f"Graph error: {event['__error__']}")
            yield f"event: error\ndata: {json.dumps({'message': event['__error__']})}\n\n"
            return

        # Normal node update: event is {node_name: state_update_dict}
        for node_name, update in event.items():
            logger.debug(f"Node {node_name} returned: {list(update.keys()) if isinstance(update, dict) else type(update)}")
            
            # Emit agent_start
            yield f"event: agent_start\ndata: {json.dumps({'agent': node_name})}\n\n"

            # Build a safe summary of what the agent produced
            summary = {}
            if node_name == "clarity":
                summary = {
                    "clarity_status": update.get("clarity_status", ""),
                    "clarified_query": update.get("clarified_query", ""),
                    "clarification_question": update.get("clarification_question", ""),
                }
            elif node_name == "research":
                summary = {
                    "confidence_score": update.get("confidence_score", 0),
                    "research_attempts": update.get("research_attempts", 0),
                    "sources_count": len(update.get("research_sources", [])),
                    # Truncate findings for the event stream (full data in final response)
                    "findings_preview": (update.get("research_findings", "") or "")[:300],
                }
            elif node_name == "validator":
                summary = {
                    "validation_result": update.get("validation_result", ""),
                    "identified_gaps": update.get("identified_gaps", []),
                }
            elif node_name == "synthesis":
                summary = {
                    "response_length": len(update.get("final_response", "")),
                }

            yield f"event: agent_end\ndata: {json.dumps({'agent': node_name, 'result': summary})}\n\n"

    # Check if graph is paused at an interrupt (clarity needs clarification)
    state = graph.get_state(thread_config)
    logger.debug(f"Final state.next: {state.next}, has messages: {'messages' in state.values}")
    
    if state.next:
        question = state.values.get("clarification_question") or "Could you please clarify your query?"
        yield f"event: interrupt\ndata: {json.dumps({'question': question})}\n\n"
    else:
        # Graph completed — send final response
        final = state.values.get("final_response", "")
        logger.debug(f"Final response length: {len(final)}")
        yield f"event: final\ndata: {json.dumps({'response': final})}\n\n"

    yield f"event: done\ndata: {json.dumps({})}\n\n"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/api/session", response_model=NewSessionResponse)
async def create_session():
    """Create a new chat session with a unique thread_id."""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "thread_config": {"configurable": {"thread_id": session_id}},
        "turn_count": 0,
    }
    logger.info(f"Session created: {session_id}")
    return NewSessionResponse(session_id=session_id)


@app.post("/api/message")
async def send_message(req: MessageRequest):
    """
    Send a user message and stream agent events via SSE.

    First message in a session initialises the full graph state.
    Subsequent messages reset per-turn fields and append the new message.
    """
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Create one first.")

    # Sanitize input
    try:
        clean = sanitize_user_input(req.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    thread_config = session["thread_config"]
    turn = session["turn_count"]

    logger.info(f"Message received | session={req.session_id} | turn={turn} | message={clean[:50]!r}...")

    if turn == 0:
        # First turn: start fresh with initial state
        invoke_input = _initial_state(req.session_id, clean)
    else:
        # Subsequent turns: get current state, append message, reset per-turn fields
        # This ensures the graph knows to start from clarity node again
        current_state = graph.get_state(thread_config)
        accumulated_messages = list(current_state.values.get("messages", [])) + [HumanMessage(content=clean)]
        
        invoke_input = {
            "messages": accumulated_messages,
            "session_id": req.session_id,
            **_fresh_turn_reset(clean),
        }

    session["turn_count"] += 1

    logger.info(f"Invoking graph | session={req.session_id} | turn={turn + 1}")

    return StreamingResponse(
        _stream_graph_run(req.session_id, invoke_input, thread_config),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/resume")
async def resume_clarification(req: ResumeRequest):
    """
    Resume graph execution after a human-in-the-loop interrupt.
    The user's clarification answer is passed to the interrupt() call.
    """
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        clean = sanitize_user_input(req.clarification)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    thread_config = session["thread_config"]
    invoke_input = Command(resume=clean)

    return StreamingResponse(
        _stream_graph_run(req.session_id, invoke_input, thread_config),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """Return the full conversation history for a session."""
    session = sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    state = graph.get_state(session["thread_config"])
    messages = state.values.get("messages", [])
    return {"messages": _serialize_messages(messages)}


@app.get("/api/health")
async def health():
    return {"status": "ok", "graph_loaded": graph is not None}


# ── WebSocket streaming (tokens + agent timing) ─────────────────────────────

@app.websocket("/ws/{session_id}")
async def ws_stream(session_id: str, websocket: WebSocket):
    await ws_manager.connect(session_id, websocket)
    try:
        while True:
            # Keep connection alive; we don't require client messages
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(session_id, websocket)
    except Exception:
        await ws_manager.disconnect(session_id, websocket)


# ── Run with uvicorn ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
