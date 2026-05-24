#!/usr/bin/env python3
"""
FastAPI SSE Dashboard for Agent Collaboration.

Real-time view:
- SSE event stream (reconnect support)
- Session state and turn count
- Agent A/B output snapshots
- Event log with auto-scroll
- Shared KV display
- Polling fallback when SSE is unavailable
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime
from typing import AsyncGenerator, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.responses import Response

logger = logging.getLogger("agent_collab.dashboard")

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SKILL_DIR)

# ---------------------------------------------------------------------------
# Dashboard state (in-memory, updated by event handlers)
# ---------------------------------------------------------------------------
_state: Dict = {
    "session_id": "",
    "state": "IDLE",
    "turn": 0,
    "task": "",
    "event_log": [],
    "a_output": "",
    "b_output": "",
    "a_think": "",
    "b_think": "",
    "shared_kv": {},
    "last_update": "",
    "redis_connected": False,
    "chroma_connected": False,
    "connected": False,
}

_MAX_EVENTS = 200
_event_buffer: List[Dict] = []


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _update_state(event: Dict) -> None:
    etype = event.get("type", "")
    if etype == "state_change":
        _state["state"] = event.get("state", "")
    elif etype == "turn_start":
        _state["turn"] = event.get("turn", 0)
    elif etype == "session_start":
        _state["task"] = (event.get("task") or "")[:300]
    elif etype == "agent_done":
        agent = event.get("agent", "")
        if agent == "Specialist-A":
            _state["a_output"] = (event.get("act") or "")[:800]
            _state["a_think"] = (event.get("think") or "")[:300]
        elif agent == "Specialist-B":
            _state["b_output"] = (event.get("act") or "")[:800]
            _state["b_think"] = (event.get("think") or "")[:300]
    elif etype == "converged":
        _state["state"] = "CONVERGED"

    _state["last_update"] = _now()
    _event_buffer.append(event)
    if len(_event_buffer) > _MAX_EVENTS:
        _event_buffer.pop(0)


# ---------------------------------------------------------------------------
# SSE streaming via Redis subscription
# ---------------------------------------------------------------------------

async def sse_stream(session_id: str) -> AsyncGenerator[str, None]:
    """SSE stream — subscribes to Redis pub/sub channel."""
    import redis as sync_redis

    try:
        r = sync_redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            decode_responses=True,
        )
        r.ping()
        pubsub = r.pubsub(ignore_subscribe_messages=True)
        channel = f"collab:{session_id}:events"
        pubsub.subscribe(channel)
        _state["redis_connected"] = True
        logger.info(f"[Dashboard] SSE subscribed to {channel}")
    except Exception as e:
        logger.warning(f"[Dashboard] Redis SSE failed: {e}")
        _state["redis_connected"] = False
        yield f"data: {json.dumps({'type':'error','msg':'Redis unavailable'})}\n\n"
        return

    _state["connected"] = True
    last_heartbeat = time.time()

    while True:
        # Non-blocking check for messages
        msg = pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
        if msg and msg["type"] == "message":
            try:
                data = json.loads(msg["data"])
                _update_state(data)
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except (json.JSONDecodeError, TypeError):
                pass

        # Heartbeat every 15s
        if time.time() - last_heartbeat > 15:
            yield f": heartbeat {int(time.time())}\n\n"
            last_heartbeat = time.time()

        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# SSE + Polling hybrid endpoint
# ---------------------------------------------------------------------------

async def events_endpoint(
    session: str = Query(...),
    use_sse: bool = Query(True),
) -> Response:
    """
    Returns SSE stream if use_sse=true (default).
    Falls back to polling via long-poll if SSE unavailable.
    """
    if not use_sse:
        # Long-polling fallback: wait up to 5s for new events
        time.sleep(min(5, max(1, int(os.getenv("POLL_INTERVAL", "2")))))
        events = _event_buffer[-20:] if _event_buffer else []
        return HTMLResponse(
            f"data: {json.dumps({'type':'poll','events': events})}\n\n",
            media_type="text/event-stream",
        )

    return StreamingResponse(
        sse_stream(session),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# HTML dashboard
# ---------------------------------------------------------------------------

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8"/>
<title>Agent Collab — 双Agent协作</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
    background: #0d1117;
    color: #e6edf3;
    min-height: 100vh;
    padding: 16px;
  }
  h1 { font-size: 16px; color: #58a6ff; margin-bottom: 12px; letter-spacing: 0.5px; }
  .top-bar {
    display: flex; gap: 16px; align-items: center;
    margin-bottom: 12px; font-size: 12px; flex-wrap: wrap;
  }
  .top-bar span { color: #8b949e; }
  .top-bar strong { color: #e6edf3; }
  .badge {
    display: inline-block; padding: 2px 10px; border-radius: 12px;
    font-size: 11px; font-weight: bold; letter-spacing: 0.5px;
  }
  .badge-IDLE    { background: #30363d; color: #8b949e; }
  .badge-INIT   { background: #30363d; color: #8b949e; }
  .badge-RUNNING_A, .badge-RUNNING_B { background: #1f6feb22; color: #58a6ff; border: 1px solid #1f6feb66; }
  .badge-WAIT_A, .badge-WAIT_B { background: #7ee78722; color: #7ee787; border: 1px solid #7ee78766; }
  .badge-CONVERGED { background: #f0883e22; color: #f0883e; border: 1px solid #f0883e66; }
  .badge-DONE { background: #7ee78744; color: #7ee787; }
  .badge-ERROR { background: #f8514922; color: #f85149; }

  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 10px;
  }
  .card-header {
    font-size: 10px; text-transform: uppercase; letter-spacing: 1px;
    color: #8b949e; margin-bottom: 6px;
    border-bottom: 1px solid #21262d; padding-bottom: 4px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .card-header .count { font-weight: normal; color: #484f58; }

  pre {
    font-size: 11px; white-space: pre-wrap; word-break: break-all;
    max-height: 180px; overflow-y: auto;
    background: #0d1117; padding: 8px;
    border-radius: 4px; border: 1px solid #21262d;
    color: #e6edf3;
  }
  .a-card { border-left: 3px solid #1f6feb; }
  .b-card { border-left: 3px solid #8957e5; }

  .think {
    font-size: 10px; color: #484f58;
    white-space: pre-wrap; word-break: break-all;
    max-height: 60px; overflow: hidden;
    margin-top: 4px;
  }
  .think-label { color: #3fb950; }

  .full { grid-column: 1 / -1; }
  .spacer { margin-bottom: 10px; }

  .event-log { max-height: 300px; overflow-y: auto; font-size: 10px; }
  .event { padding: 3px 0; border-bottom: 1px solid #21262d; }
  .evt-ts { color: #484f58; margin-right: 6px; }
  .evt-type { color: #58a6ff; margin-right: 6px; }
  .evt-A { color: #a5d6ff; }
  .evt-B { color: #d2a8ff; }
  .evt-state { color: #7ee787; }
  .evt-tools { color: #3fb950; margin-left: 10px; }

  .conn-status { font-size: 10px; margin-left: auto; display: flex; gap: 8px; }
  .conn-dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
  .conn-ok { background: #3fb950; }
  .conn-err { background: #f85149; }

  .kv-grid { display: grid; grid-template-columns: 80px 1fr; gap: 2px 8px; font-size: 11px; }
  .kv-key { color: #8b949e; }
  .kv-val { color: #e6edf3; word-break: break-all; }
</style>
</head>
<body>
<h1>🤖 Agent Collab Dashboard</h1>

<div class="top-bar">
  <span>Session: <strong id="sid">—</strong></span>
  <span>Turn: <strong id="turn">0</strong></span>
  <span>State: <span class="badge badge-IDLE" id="state">IDLE</span></span>
  <span>Updated: <span id="updated">—</span></span>
  <div class="conn-status">
    <span><span class="conn-dot" id="redis-dot"></span> Redis</span>
    <span><span class="conn-dot" id="sse-dot"></span> SSE</span>
  </div>
</div>

<div class="grid">
  <div class="card full">
    <div class="card-header">Task <span class="count" id="task-len">0 chars</span></div>
    <pre id="task">—</pre>
  </div>

  <div class="card a-card">
    <div class="card-header">
      <span class="evt-A">Specialist-A</span>
      <span id="a-tools" class="evt-tools"></span>
    </div>
    <pre id="a-output">—</pre>
    <div class="think"><span class="think-label">💭</span> <span id="a-think">—</span></div>
  </div>

  <div class="card b-card">
    <div class="card-header">
      <span class="evt-B">Specialist-B</span>
      <span id="b-tools" class="evt-tools"></span>
    </div>
    <pre id="b-output">—</pre>
    <div class="think"><span class="think-label">💭</span> <span id="b-think">—</span></div>
  </div>

  <div class="card full">
    <div class="card-header">
      Event Log <span class="count" id="event-count">0 events</span>
    </div>
    <div class="event-log" id="event-log">
      <div class="event" style="color:#484f58;">Waiting for events...</div>
    </div>
  </div>
</div>

<script>
const sessionId = new URLSearchParams(window.location.search).get("session") || "demo";
document.getElementById("sid").textContent = sessionId;

const badgeMap = {
  IDLE:"badge-IDLE", INIT:"badge-IDLE",
  RUNNING_A:"badge-RUNNING_A", RUNNING_B:"badge-RUNNING_B",
  WAIT_A:"badge-WAIT_A", WAIT_B:"badge-WAIT_B",
  CONVERGED:"badge-CONVERGED", DONE:"badge-DONE", ERROR:"badge-ERROR"
};

let eventList = [];
let reconnectDelay = 1000;
let es = null;

function updateConnStatus() {
  document.getElementById("redis-dot").className =
    "conn-dot " + (document.getElementById("redis-dot").getAttribute("data-ok") === "1" ? "conn-ok" : "conn-err");
  document.getElementById("sse-dot").className =
    "conn-dot " + (es && es.readyState === EventSource.OPEN ? "conn-ok" : "conn-err");
}

function renderEvents() {
  const recent = eventList.slice(-50).reverse();
  if (recent.length === 0) {
    document.getElementById("event-log").innerHTML =
      '<div class="event" style="color:#484f58;">Waiting for events...</div>';
    return;
  }
  document.getElementById("event-count").textContent = eventList.length + " events";
  document.getElementById("event-log").innerHTML = recent.map(e => {
    const ts = e.ts ? e.ts.substring(11, 19) : "";
    const type = e.type || "";
    const agent = e.agent
      ? `<span class="evt-${e.agent.slice(-1)}">${e.agent}</span>`
      : "";
    const state = e.state ? `<span class="evt-state">→${e.state}</span>` : "";
    const tools = e.tool_calls && e.tool_calls.length
      ? `<span class="evt-tools">🔧${e.tool_calls.slice(0,3).join(",")}</span>`
      : "";
    const think = e.think ? `<div style="color:#484f58;margin-left:12px;font-style:italic;">💭${e.think.substring(0,60)}…</div>` : "";
    return `<div class="event"><span class="evt-ts">${ts}</span><span class="evt-type">[${type}]</span>${agent}${state}${tools}${think}</div>`;
  }).join("");
}

function handleEvent(ev) {
  if (ev.type === "state_change") {
    const badge = document.getElementById("state");
    badge.textContent = ev.state;
    badge.className = "badge " + (badgeMap[ev.state] || "badge-IDLE");
  }
  if (ev.type === "turn_start") document.getElementById("turn").textContent = ev.turn;
  if (ev.type === "session_start") {
    document.getElementById("task").textContent = (ev.task || "").substring(0, 400);
    document.getElementById("task-len").textContent = (ev.task || "").length + " chars";
  }
  if (ev.type === "agent_done") {
    if (ev.agent === "Specialist-A") {
      document.getElementById("a-output").textContent = (ev.act || "").substring(0, 600);
      document.getElementById("a-think").textContent = (ev.think || "").substring(0, 150);
      document.getElementById("a-tools").textContent = ev.tool_calls ? "🔧" + ev.tool_calls.slice(0,3).join(",") : "";
    }
    if (ev.agent === "Specialist-B") {
      document.getElementById("b-output").textContent = (ev.act || "").substring(0, 600);
      document.getElementById("b-think").textContent = (ev.think || "").substring(0, 150);
      document.getElementById("b-tools").textContent = ev.tool_calls ? "🔧" + ev.tool_calls.slice(0,3).join(",") : "";
    }
  }
  if (ev.ts) document.getElementById("updated").textContent = ev.ts.substring(11, 19);

  eventList.push(ev);
  if (eventList.length > 200) eventList.shift();
  renderEvents();
}

function connect() {
  es = new EventSource(`/api/events?session=${encodeURIComponent(sessionId)}`);

  es.onmessage = function(e) {
    try {
      const ev = JSON.parse(e.data);
      handleEvent(ev);
      reconnectDelay = 1000;  // reset backoff on success
    } catch(err) {}
  };

  es.onopen = function() {
    reconnectDelay = 1000;
    updateConnStatus();
  };

  es.onerror = function() {
    es.close();
    updateConnStatus();
    // Exponential backoff reconnect
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 30000);
  };
}

connect();

// Fallback polling every 5s if SSE never connects
setTimeout(() => {
  if (!es || es.readyState === EventSource.CLOSED) {
    setInterval(() => {
      fetch("/api/poll?session=" + encodeURIComponent(sessionId))
        .then(r => r.text())
        .catch(() => {});
    }, 5000);
  }
}, 10000);

// Periodic status update
setInterval(updateConnStatus, 3000);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

_app: Optional[FastAPI] = None


def create_app() -> FastAPI:
    app = FastAPI(title="Agent Collab Dashboard")

    @app.get("/")
    async def root():
        return HTMLResponse(_DASHBOARD_HTML)

    @app.get("/api/events")
    async def events(session: str = Query(...), use_sse: bool = Query(True)):
        return await events_endpoint(session, use_sse)

    @app.get("/api/poll")
    async def poll_fallback(session: str = Query(...)):
        """Polling fallback endpoint."""
        events = _event_buffer[-20:]
        return {
            "type": "poll",
            "events": events,
            "state": _state,
        }

    @app.get("/api/state")
    async def state():
        return _state

    @app.get("/api/events/history")
    async def history(limit: int = Query(100, le=500)):
        return _event_buffer[-limit:]

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_dashboard(session_id: str, port: int, bus) -> None:
    global _app, _state
    _app = create_app()
    _state["session_id"] = session_id
    _state["state"] = bus.get_state() if bus else "IDLE"
    _state["turn"] = bus.get_turn() if bus else 0

    try:
        import redis as sync_redis
        r = sync_redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
        )
        r.ping()
        _state["redis_connected"] = True
    except Exception:
        _state["redis_connected"] = False

    try:
        import chromadb
        _state["chroma_connected"] = True
    except Exception:
        _state["chroma_connected"] = False

    logger.info(f"[Dashboard] Starting on http://0.0.0.0:{port}")
    uvicorn.run(_app, host="0.0.0.0", port=port, log_level="warning", access_log=False)
