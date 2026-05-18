"""
utils/ws_manager.py — WebSocket connection manager + LLM token streaming.

Provides:
  - WSManager: registry for session-scoped websocket connections
  - TokenStreamCallback: LangChain callback handler that emits token updates
"""
from __future__ import annotations
import asyncio
import json
import time
from typing import Any, Dict, Set

from fastapi import WebSocket
from langchain_core.callbacks import BaseCallbackHandler


class WSManager:
    def __init__(self) -> None:
        self._connections: Dict[str, Set[WebSocket]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.setdefault(session_id, set()).add(websocket)

    async def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            conns = self._connections.get(session_id)
            if not conns:
                return
            conns.discard(websocket)
            if not conns:
                self._connections.pop(session_id, None)

    async def _broadcast(self, session_id: str, payload: dict) -> None:
        conns = self._connections.get(session_id)
        if not conns:
            return
        message = json.dumps(payload)
        stale: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_text(message)
            except Exception:
                stale.append(ws)
        if stale:
            for ws in stale:
                await self.disconnect(session_id, ws)

    def emit(self, session_id: str, payload: dict) -> None:
        if not self._loop:
            # No event loop available (e.g., CLI/evals)
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self._broadcast(session_id, payload), self._loop
            )
        except RuntimeError as e:
            # Event loop might be closed or not available
            import logging
            logging.getLogger(__name__).debug(f"WS emit failed (loop issue): {e}")
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug(f"WS emit failed: {e}")


class TokenStreamCallback(BaseCallbackHandler):
    """Stream token updates and timing to connected websockets."""

    def __init__(
        self,
        manager: WSManager,
        session_id: str,
        agent_name: str,
        include_text: bool = False,
    ) -> None:
        self.manager = manager
        self.session_id = session_id
        self.agent_name = agent_name
        self.include_text = include_text
        self.token_count = 0
        self.start_time = time.monotonic()

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.token_count += 1
        payload = {
            "type": "token",
            "agent": self.agent_name,
            "token_count": self.token_count,
            "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
        }
        if self.include_text:
            payload["token"] = token
        self.manager.emit(self.session_id, payload)

    def summary(self) -> dict:
        return {
            "token_count": self.token_count,
            "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
        }


manager = WSManager()
