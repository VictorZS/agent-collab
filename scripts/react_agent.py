#!/usr/bin/env python3
"""
ReAct Agent Runtime — wraps AIAgent with ReAct loop, context compression,
tool-result summarization, and peer communication via ContextBus.

Specialist-A = depth executor (深度执行)
Specialist-B = critical reviewer (批判审查)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Setup path
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPT_DIR)
AGENTS_DIR = os.path.dirname(SKILL_DIR)
if AGENTS_DIR not in sys.path:
    sys.path.insert(0, os.path.dirname(AGENTS_DIR))  # skills/
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from context_bus import ContextBus
from summarizer import (
    REACT_SYSTEM_PROMPT,
    compress_context,
    a_summarize_tool_result,
    count_messages_tokens,
    DEFAULT_REASON_MODEL,
    DEFAULT_SUMMARIZER_MODEL,
    build_tool_schema,
    TOOL_RESULT_MAX_CHARS,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MAX_ITERATIONS = 30
CONVERGENCE_THRESHOLD = 2
TOOL_TIMEOUT = 60.0

# ---------------------------------------------------------------------------
# ReAct output parsing
# ---------------------------------------------------------------------------

_REACT_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_REACT_ACT_RE = re.compile(r"<act>(.*?)</act>", re.DOTALL | re.IGNORECASE)
_REACT_OBSERVE_RE = re.compile(r"<observe>(.*?)</observe>", re.DOTALL | re.IGNORECASE)


def parse_react_output(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse Think/Act/Observe from agent output. Returns (think, act, observe)."""
    think_m = _REACT_THINK_RE.search(text)
    act_m = _REACT_ACT_RE.search(text)
    observe_m = _REACT_OBSERVE_RE.search(text)
    return (
        think_m.group(1).strip() if think_m else None,
        act_m.group(1).strip() if act_m else None,
        observe_m.group(1).strip() if observe_m else None,
    )


def extract_tool_calls(act_text: str) -> List[Dict]:
    """Extract JSON tool calls from <act> block."""
    code_blocks = re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", act_text, re.DOTALL)
    tool_calls = []
    for block in code_blocks:
        block = block.strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict) and "name" in parsed:
                tool_calls.append(parsed)
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and "name" in item:
                        tool_calls.append(item)
        except json.JSONDecodeError:
            name_m = re.search(r'"name"\s*:\s*"([^"]+)"', block)
            args_m = re.search(r'"arguments"\s*:\s*(\{.*?\})\s*,?\s*}', block, re.DOTALL)
            if name_m:
                try:
                    args = json.loads(args_m.group(1)) if args_m else {}
                    tool_calls.append({"name": name_m.group(1), "arguments": args})
                except json.JSONDecodeError:
                    pass
    return tool_calls


def extract_ask_peer(act_text: str) -> Optional[Dict]:
    """Extract ask_peer action from <act> block."""
    code_blocks = re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", act_text, re.DOTALL)
    for block in code_blocks:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict) and parsed.get("type") == "ask_peer":
                return parsed
        except json.JSONDecodeError:
            pass
    return None


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    name: str
    role: str                      # "depth" | "review"
    model: str
    system_prompt_extra: str = ""
    tools: Optional[List[Dict]] = None
    max_iterations: int = MAX_ITERATIONS
    bus: Optional[ContextBus] = None


@dataclass
class AgentTurn:
    turn_id: str
    agent: str
    think: Optional[str]
    act: str
    observe: Optional[str]
    tool_calls: List[Dict]
    ask_peer: Optional[Dict]
    final_output: Optional[str]
    ts: str
    tokens_used: int = 0


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

class ReActAgent:
    """
    ReAct loop agent using litellm for LLM calls.

    Features:
    - Think/Act/Observe loop
    - Context compression (token >70% budget → compress)
    - Tool result summarization (>20k chars → summarize + ChromaDB)
    - Peer communication via ContextBus queues
    - Token budget tracking per turn
    - Convergence detection
    """

    def __init__(self, config: AgentConfig, bus: ContextBus):
        self.config = config
        self.bus = bus
        self.name = config.name
        self.role = config.role
        self.model = config.model
        self.max_iterations = config.max_iterations
        self.tools = config.tools or build_tool_schema()

        # Build system prompt
        role_desc = (
            "深度执行 — 接收任务，深入分析，执行工具调用，给出详细执行结果。"
            "如果需要验证或遇到困难，调用 ask_peer 请求 B 审查。"
            if self.role == "depth"
            else "批判审查 — 审查 Specialist-A 的执行结果，提出质疑、补充验证、指出漏洞。"
            "如果 A 的结果足够完整且正确，返回 done。"
        )
        self.system_prompt = f"{REACT_SYSTEM_PROMPT}\n\n## 身份\n你是 **{self.name}**，角色：{role_desc}\n\n{config.system_prompt_extra}".strip()

        # State
        self.messages: List[Dict] = []
        self.turns: List[AgentTurn] = []
        self._consecutive_done = 0
        self._total_tokens = 0

    # --------------------------------------------------------------------------
    # Messaging helpers
    # --------------------------------------------------------------------------

    def _build_llm_messages(self, user_content: str) -> List[Dict]:
        """Build messages for litellm call."""
        msgs = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(self.messages)
        msgs.append({"role": "user", "content": user_content})
        return msgs

    # --------------------------------------------------------------------------
    # Token budget
    # --------------------------------------------------------------------------

    def _check_and_compress(self) -> Optional[str]:
        """Check token budget, compress if needed. Returns note or None."""
        if self.bus.check_compress(self.messages):
            old_len = len(self.messages)
            old_tokens = count_messages_tokens(self.messages)
            self.messages, note = compress_context(self.messages)
            new_tokens = count_messages_tokens(self.messages)
            logger.info(
                f"[{self.name}] Compressed {old_len}->{len(self.messages)} msgs, "
                f"tokens {old_tokens}->{new_tokens}. {note}"
            )
            if self.bus:
                self.bus.save_checkpoint(
                    self.name.lower().replace("-", "_").replace(" ", "_"),
                    self.messages,
                    note,
                )
            return note
        return None

    # --------------------------------------------------------------------------
    # Tool execution
    # --------------------------------------------------------------------------

    async def _execute_tool(
        self,
        tool_call: Dict,
    ) -> Tuple[Dict, str]:
        """Execute a single tool call. Returns (call_spec, result_str)."""
        name = tool_call.get("name")
        args = tool_call.get("arguments", {})

        logger.info(f"[{self.name}] Tool: {name}({json.dumps(args, ensure_ascii=False)[:150]})")

        # Import tool executor lazily
        try:
            from tool_adapter import execute_tool
            result = await execute_tool(name, args, timeout=TOOL_TIMEOUT)
        except Exception as e:
            logger.error(f"[{self.name}] Tool adapter error: {e}")
            result = json.dumps({"error": str(e)})

        # Summarize if too large
        if self.bus and self.bus.should_summarize_result(result):
            summary = await a_summarize_tool_result(result, name)
            chunk_id = self.bus.store_tool_result(
                tool_name=name,
                raw_result=result,
                summary=summary,
                metadata={"agent": self.name},
            )
            result = f"{summary}\n\n[CHROMADB:{chunk_id}]"

        # Append to message history (truncated)
        result_short = result[:3000] if len(result) > 3000 else result
        self.messages.append({
            "role": "tool",
            "tool_call_id": f"tc_{uuid.uuid4().hex[:8]}",
            "name": name,
            "content": result_short,
        })

        return tool_call, result

    async def _execute_tools(self, tool_calls: List[Dict]) -> str:
        """Execute all tool calls concurrently. Returns combined result text."""
        results = await asyncio.gather(
            *[self._execute_tool(tc) for tc in tool_calls],
            return_exceptions=True,
        )
        output = ""
        for r in results:
            if isinstance(r, Exception):
                output += f"[Tool Error] {r}\n"
            else:
                tc, result = r
                output += f"[{tc['name']}] {result[:500]}\n"
        return output

    # --------------------------------------------------------------------------
    # LLM call
    # --------------------------------------------------------------------------

    async def _call_llm(
        self,
        messages: List[Dict],
    ) -> Tuple[str, List[Dict], int]:
        """Call litellm. Returns (text, tool_calls_raw, tokens_used)."""
        import litellm
        try:
            response = litellm.completion(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                max_tokens=8192,
                temperature=0.7,
            )
            content = response["choices"][0]["message"]
            text = content.get("content") or ""
            tool_calls_raw = content.get("tool_calls") or []
            usage = response.get("usage", {})
            tokens_used = usage.get("total_tokens", 0)
            self._total_tokens += tokens_used
            return text, tool_calls_raw, tokens_used
        except Exception as e:
            logger.error(f"[{self.name}] LLM call failed: {e}")
            return f"[LLM Error] {e}", [], 0

    # --------------------------------------------------------------------------
    # Main ReAct loop
    # --------------------------------------------------------------------------

    async def run(
        self,
        task: str,
        peer_input: Optional[str] = None,
    ) -> AgentTurn:
        """
        Run ReAct loop until done/converge/max_iterations.
        """
        # Check/compress at start of each agent turn
        self._check_and_compress()
        iteration = 0
        first_turn = True
        last_act_has_tools = False

        while iteration < self.max_iterations:
            iteration += 1

            # Build user content
            if first_turn:
                content = task if not peer_input else f"[对方 Agent 的消息]\n{peer_input}"
            else:
                content = ""

            msgs = self._build_llm_messages(content)

            # LLM call
            text, tool_calls_raw, tokens_used = await self._call_llm(msgs)

            # Parse
            think, act, observe = parse_react_output(text)

            # Extract tool calls (from both tool_calls_raw and <act> block)
            all_tool_calls: List[Dict] = []
            for tcr in tool_calls_raw:
                all_tool_calls.append({
                    "name": tcr["function"]["name"],
                    "arguments": tcr["function"]["arguments"],
                })
            embedded = extract_tool_calls(act or "")
            for ec in embedded:
                if ec not in all_tool_calls:
                    all_tool_calls.append(ec)

            ask_peer_data = extract_ask_peer(act or "")

            # Execute tools concurrently
            tool_result_text = ""
            if all_tool_calls:
                tool_result_text = await self._execute_tools(all_tool_calls)
                last_act_has_tools = True
            else:
                last_act_has_tools = False

            # Append assistant message
            self.messages.append({"role": "assistant", "content": text})

            # Build observe
            if not observe:
                if tool_result_text:
                    observe = tool_result_text
                elif ask_peer_data:
                    observe = f"[请求审查] {ask_peer_data.get('content', '')[:200]}"

            # Check convergence
            is_done = (
                (act and ("done" in act.lower() or '"done"' in act.lower())) or
                (ask_peer_data is None and not all_tool_calls and last_act_has_tools)
            )

            if is_done:
                self._consecutive_done += 1
                if self._consecutive_done >= CONVERGENCE_THRESHOLD:
                    turn = AgentTurn(
                        turn_id=f"{self.name}_{iteration}_{uuid.uuid4().hex[:6]}",
                        agent=self.name,
                        think=think,
                        act=act or "",
                        observe=observe,
                        tool_calls=all_tool_calls,
                        ask_peer=ask_peer_data,
                        final_output=text,
                        ts=datetime.utcnow().isoformat(timespec="seconds") + "Z",
                        tokens_used=tokens_used,
                    )
                    self.turns.append(turn)
                    return turn
            else:
                self._consecutive_done = 0

            first_turn = False

        # Max iterations
        turn = AgentTurn(
            turn_id=f"{self.name}_{iteration}_{uuid.uuid4().hex[:6]}",
            agent=self.name,
            think=think,
            act=act or "",
            observe=observe,
            tool_calls=all_tool_calls,
            ask_peer=ask_peer_data,
            final_output=f"[Max iterations ({self.max_iterations}) reached]",
            ts=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            tokens_used=tokens_used,
        )
        self.turns.append(turn)
        return turn

    # --------------------------------------------------------------------------
    # State persistence
    # --------------------------------------------------------------------------

    def store_state(self) -> None:
        if self.bus:
            if self.name == "Specialist-A":
                self.bus.store_context_a(self.messages)
            else:
                self.bus.store_context_b(self.messages)

    def load_state(self) -> None:
        if self.bus:
            if self.name == "Specialist-A":
                self.messages = self.bus.load_context_a()
            else:
                self.messages = self.bus.load_context_b()

    def get_token_count(self) -> int:
        return count_messages_tokens(self.messages)
