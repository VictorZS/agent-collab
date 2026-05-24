#!/usr/bin/env python3
"""
Agent Collab Runtime — two ReAct agents in parallel collaboration.

State machine:
  IDLE -> INIT -> RUNNING_A -> WAIT_B -> RUNNING_B -> WAIT_A
                                              |
                                        CONVERGED -> DONE

Features:
- Snapshot/resume (断点续跑)
- Timeout per agent turn (60s per LLM call, 5min per turn)
- Error recovery (retry once on LLM error)
- Shared session state file
- SSE dashboard integration
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPT_DIR)
AGENTS_DIR = os.path.dirname(SKILL_DIR)
sys.path.insert(0, os.path.dirname(AGENTS_DIR))  # skills/
sys.path.insert(0, SCRIPT_DIR)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from context_bus import ContextBus
from summarizer import DEFAULT_REASON_MODEL, DEFAULT_SUMMARIZER_MODEL, build_tool_schema
from react_agent import AgentConfig, ReActAgent

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("agent_collab")

# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class CollabState:
    IDLE = "IDLE"
    INIT = "INIT"
    RUNNING_A = "RUNNING_A"
    WAIT_B = "WAIT_B"
    RUNNING_B = "RUNNING_B"
    WAIT_A = "WAIT_A"
    CONVERGED = "CONVERGED"
    DONE = "DONE"
    ERROR = "ERROR"


# ---------------------------------------------------------------------------
# Session dataclass
# ---------------------------------------------------------------------------

@dataclass
class CollabSession:
    session_id: str
    task: str
    state: str
    turn: int
    a_output: Optional[str]
    b_output: Optional[str]
    final_report: Optional[str]
    started_at: str
    converged_at: Optional[str]
    snapshot_path: str = ""

    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "task": self.task,
            "state": self.state,
            "turn": self.turn,
            "a_output": self.a_output,
            "b_output": self.b_output,
            "final_report": self.final_report,
            "started_at": self.started_at,
            "converged_at": self.converged_at,
            "snapshot_path": self.snapshot_path,
        }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

class AgentCollabRunner:
    """
    Orchestrates two ReAct agents through a collaboration session.

    Protocol:
    1. A receives task -> ReAct loop -> result to B
    2. B receives A's output -> review/critique -> back to A
    3. Repeat until convergence or max_turns
    """

    def __init__(
        self,
        task: str,
        model: str = DEFAULT_REASON_MODEL,
        summarizer_model: str = DEFAULT_SUMMARIZER_MODEL,
        max_turns: int = 10,
        max_llm_timeout: int = 120,
        max_turn_timeout: int = 300,
        bus: Optional[ContextBus] = None,
        session_id: Optional[str] = None,
        dashboard_port: int = 8765,
        snapshot_dir: str = os.path.expanduser("~/.hermes/agent-collab/snapshots"),
        resume: bool = False,
    ):
        self.task = task
        self.model = model
        self.summarizer_model = summarizer_model
        self.max_turns = max_turns
        self.max_llm_timeout = max_llm_timeout
        self.max_turn_timeout = max_turn_timeout

        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.snapshot_dir = snapshot_dir
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self.snapshot_path = os.path.join(
            self.snapshot_dir, f"session_{self.session_id}.json"
        )

        self.bus = bus or ContextBus(session_id=self.session_id)

        # Dashboard
        self._dash_thread: Optional[threading.Thread] = None
        self._dash_port = dashboard_port

        # Event log
        self._events: List[Dict] = []
        self.bus.on_sse_event(lambda e: self._events.append(e))

        # Session
        self.session = CollabSession(
            session_id=self.session_id,
            task=task,
            state=CollabState.IDLE,
            turn=0,
            a_output=None,
            b_output=None,
            final_report=None,
            started_at=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            converged_at=None,
            snapshot_path=self.snapshot_path,
        )

        # Resume check
        self._resume = resume
        if resume:
            self._try_resume()

    # --------------------------------------------------------------------------
    # Snapshot / resume
    # --------------------------------------------------------------------------

    def _try_resume(self) -> None:
        """Try to resume from a snapshot file."""
        if os.path.exists(self.snapshot_path):
            try:
                state = ContextBus.load_session_state(self.snapshot_path)
                if state and state.get("session_id") == self.session_id:
                    logger.info(f"[Runner] Resuming session {self.session_id} from snapshot")
                    self.session.turn = state.get("turn", 0)
                    self.session.state = state.get("state", CollabState.INIT)
                    self.task = state.get("task", self.task)
                    logger.info(f"[Runner] Resumed at turn {self.session.turn}, state {self.session.state}")
            except Exception as e:
                logger.warning(f"[Runner] Resume failed: {e}")

    def _save_snapshot(self) -> None:
        """Save session state to disk for resume."""
        snapshot = {
            "session_id": self.session_id,
            "task": self.task,
            "state": self.session.state,
            "turn": self.session.turn,
            "a_output": self.session.a_output,
            "b_output": self.session.b_output,
            "started_at": self.session.started_at,
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        with open(self.snapshot_path, "w") as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------------------------
    # Event helpers
    # --------------------------------------------------------------------------

    def _emit(self, event_type: str, data: Dict) -> None:
        event = {
            "type": event_type,
            "session_id": self.session_id,
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            **data,
        }
        self._events.append(event)
        self.bus._emit(f"{self.session_id}:events", event)

    # --------------------------------------------------------------------------
    # Dashboard
    # --------------------------------------------------------------------------

    def _run_dashboard(self) -> None:
        try:
            from dashboard_app import run_dashboard
            run_dashboard(self.session_id, self._dash_port, self.bus)
        except ImportError as e:
            logger.warning(f"Dashboard not available: {e}")
        except Exception as e:
            logger.error(f"Dashboard error: {e}")

    def start_dashboard(self) -> None:
        self._dash_thread = threading.Thread(target=self._run_dashboard, daemon=True)
        self._dash_thread.start()
        logger.info(f"Dashboard starting on http://localhost:{self._dash_port}")

    # --------------------------------------------------------------------------
    # Agent setup
    # --------------------------------------------------------------------------

    def _setup_agents(self) -> tuple[ReActAgent, ReActAgent]:
        tools = build_tool_schema()

        config_a = AgentConfig(
            name="Specialist-A",
            role="depth",
            model=self.model,
            system_prompt_extra=(
                "你是深度执行专家。接收任务后，深入分析、搜索、执行工具调用，"
                "给出详细执行结果。如果需要验证，调用 ask_peer 请求 B 审查。"
                "当认为任务已完成且充分，返回 done。"
            ),
            tools=tools,
            bus=self.bus,
        )

        config_b = AgentConfig(
            name="Specialist-B",
            role="review",
            model=self.model,
            system_prompt_extra=(
                "你是批判审查专家。审查 Specialist-A 的执行结果，提出质疑、补充验证、"
                "指出漏洞。如果 A 的结果足够完整且正确，返回 done。"
                "如果发现问题，用 ask_peer 指出具体问题。"
            ),
            tools=tools,
            bus=self.bus,
        )

        agent_a = ReActAgent(config_a, self.bus)
        agent_b = ReActAgent(config_b, self.bus)
        return agent_a, agent_b

    # --------------------------------------------------------------------------
    # Agent turn with timeout
    # --------------------------------------------------------------------------

    async def _run_agent_with_timeout(
        self,
        agent: ReActAgent,
        task: str,
        peer_input: Optional[str] = None,
    ) -> Any:
        """Run agent with per-turn timeout."""
        try:
            return await asyncio.wait_for(
                agent.run(task, peer_input),
                timeout=self.max_turn_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(f"[Runner] {agent.name} turn timed out after {self.max_turn_timeout}s")
            return None

    # --------------------------------------------------------------------------
    # Main collaboration loop
    # --------------------------------------------------------------------------

    async def run(self) -> CollabSession:
        """Run the full collaboration session."""
        self.session.state = CollabState.INIT
        self._emit("session_start", {"task": self.task, "model": self.model})

        try:
            self.start_dashboard()
        except Exception as e:
            logger.warning(f"Dashboard start skipped: {e}")

        agent_a, agent_b = self._setup_agents()
        self.session.state = CollabState.RUNNING_A
        self._emit("state_change", {"state": CollabState.RUNNING_A})

        start_turn = self.session.turn + 1 if self._resume else 1

        for turn_num in range(start_turn, self.max_turns + 1):
            self.session.turn = turn_num
            self._emit("turn_start", {"turn": turn_num})
            self._save_snapshot()

            # ---- Specialist-A: depth execution ----
            logger.info(f"[Turn {turn_num}] Specialist-A executing...")
            self._emit("agent_start", {"agent": "Specialist-A", "turn": turn_num})

            a_turn = await self._run_agent_with_timeout(
                agent_a, self.task if turn_num == 1 else f"继续任务：\n{self.task}"
            )

            if a_turn is None:
                # Timeout — try to continue with what we have
                a_output_text = self.session.a_output or "[A timed out]"
            else:
                a_output_text = a_turn.act or a_turn.final_output or "[no output]"
                self.session.a_output = a_output_text
                self._emit("agent_done", {
                    "agent": "Specialist-A",
                    "turn": turn_num,
                    "act": (a_turn.act or "")[:500],
                    "think": (a_turn.think or "")[:300],
                    "tool_calls": [tc["name"] for tc in a_turn.tool_calls],
                    "ask_peer": a_turn.ask_peer,
                    "final": a_turn.final_output is not None,
                    "tokens": a_turn.tokens_used,
                })

            agent_a.store_state()

            # Convergence: A said done, no ask_peer
            if a_turn and a_turn.final_output and not a_turn.ask_peer:
                self.session.state = CollabState.CONVERGED
                self.session.converged_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"
                self.session.final_report = a_output_text
                self._emit("converged", {"reason": "Specialist-A done", "turn": turn_num})
                break

            # ---- Specialist-B: review ----
            self.session.state = CollabState.RUNNING_B
            self._emit("state_change", {"state": CollabState.RUNNING_B})

            logger.info(f"[Turn {turn_num}] Specialist-B reviewing...")
            self._emit("agent_start", {"agent": "Specialist-B", "turn": turn_num})

            b_task = f"以下是 Specialist-A 的最新输出，请审查并给出判断：\n\n{a_output_text[:4000]}"
            b_turn = await self._run_agent_with_timeout(agent_b, b_task)

            if b_turn is None:
                b_output_text = self.session.b_output or "[B timed out]"
            else:
                b_output_text = b_turn.act or b_turn.final_output or "[no output]"
                self.session.b_output = b_output_text
                self._emit("agent_done", {
                    "agent": "Specialist-B",
                    "turn": turn_num,
                    "act": (b_turn.act or "")[:500],
                    "think": (b_turn.think or "")[:300],
                    "tool_calls": [tc["name"] for tc in b_turn.tool_calls],
                    "ask_peer": b_turn.ask_peer,
                    "final": b_turn.final_output is not None,
                    "tokens": b_turn.tokens_used,
                })

            agent_b.store_state()

            # Convergence: B said done
            if b_turn and b_turn.final_output and not b_turn.ask_peer:
                self.session.state = CollabState.CONVERGED
                self.session.converged_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"
                self.session.final_report = (
                    f"[Specialist-A 最终输出]\n{a_output_text}\n\n"
                    f"[Specialist-B 审查结论]\n{b_output_text}"
                )
                self._emit("converged", {"reason": "Specialist-B done", "turn": turn_num})
                break

            # Next iteration: A continues with B's critique
            self.task = f"Specialist-B 对你的审查意见如下，请回应并继续执行：\n\n{b_output_text[:3000]}"
            self.session.state = CollabState.RUNNING_A
            self._emit("state_change", {"state": CollabState.RUNNING_A})

        else:
            # Max turns
            self.session.state = CollabState.CONVERGED
            self.session.converged_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"
            self.session.final_report = (
                f"[Max turns ({self.max_turns}) reached]\n\n"
                f"[Latest A]\n{self.session.a_output}\n\n"
                f"[Latest B]\n{self.session.b_output}"
            )
            self._emit("max_turns", {"turns": self.max_turns})

        self.session.state = CollabState.DONE
        self._emit("session_end", self.session.to_dict())

        # Save final snapshot
        self._save_snapshot()

        return self.session


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Two-Agent ReAct Collaboration")
    parser.add_argument("--task", type=str,
                        default="解释量子纠缠原理，并给出生活中的一个类比",
                        help="Task for agents to collaborate on")
    parser.add_argument("--model", type=str, default=DEFAULT_REASON_MODEL,
                        help="litellm model (e.g. openai/gpt-4o, anthropic/claude-3-5-sonnet-20250620)")
    parser.add_argument("--summarizer-model", type=str, default=DEFAULT_SUMMARIZER_MODEL)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-turn-timeout", type=int, default=300,
                        help="Max seconds per agent turn")
    parser.add_argument("--session-id", type=str, default=None)
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last snapshot")
    parser.add_argument("--redis-host", type=str, default="localhost")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Redis check
    try:
        import redis as sync_redis
        r = sync_redis.Redis(host=args.redis_host, port=args.redis_port)
        r.ping()
        logger.info(f"Redis connected: {args.redis_host}:{args.redis_port}")
    except Exception as e:
        logger.error(f"Redis connection failed: {e}")
        logger.error("Start Redis: redis-server")
        sys.exit(1)

    session_id = args.session_id or uuid.uuid4().hex[:12]
    bus = ContextBus(session_id=session_id)

    runner = AgentCollabRunner(
        task=args.task,
        model=args.model,
        summarizer_model=args.summarizer_model,
        max_turns=args.max_turns,
        max_turn_timeout=args.max_turn_timeout,
        bus=bus,
        session_id=session_id,
        dashboard_port=args.dashboard_port if not args.no_dashboard else None,
        resume=args.resume,
    )

    # Shutdown handler
    def shutdown(signum, frame):
        logger.info("Shutdown received, saving snapshot...")
        runner._save_snapshot()
        bus.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    logger.info(f"Starting session: {session_id}")
    logger.info(f"Model: {args.model} | Task: {args.task[:80]}...")

    result = asyncio.run(runner.run())

    logger.info("=" * 60)
    logger.info(f"Session: {result.session_id}")
    logger.info(f"State: {result.state}")
    logger.info(f"Turns: {result.turn}")
    logger.info(f"Converged: {result.converged_at}")
    logger.info("=" * 60)
    print("\n### Final Report ###\n")
    print(result.final_report or "[no report]")

    bus.close()
    logger.info("Session closed.")


if __name__ == "__main__":
    main()
