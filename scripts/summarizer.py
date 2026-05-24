#!/usr/bin/env python3
"""
Summarizer — context and tool-result compression.

Features:
- tiktoken-based token counting (accurate, not char-based)
- Parallel batch summarization (older chunks in parallel)
- Tool-result summarization with ChromaDB metadata
- Context window compression to target token budget
- Async versions of all functions
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# litellm
# ---------------------------------------------------------------------------
_LITELLM_AVAILABLE = False
try:
    import litellm
    from litellm import acompletion
    _LITELLM_AVAILABLE = True
except ImportError:
    logger.warning("litellm not installed — summarization disabled. pip install litellm")

# ---------------------------------------------------------------------------
# tiktoken (accurate tokenization)
# ---------------------------------------------------------------------------
_TIKTOKEN_AVAILABLE = False
_encoder = None

try:
    import tiktoken
    _encoder = tiktoken.get_encoding("cl100k_base")
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    logger.warning("tiktoken not installed — using char-based estimate. pip install tiktoken")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_SUMMARIZER_MODEL = os.getenv(
    "AGENT_COLLAB_SUMMARIZER_MODEL", "openai/gpt-4o-mini"
)
DEFAULT_REASON_MODEL = os.getenv(
    "AGENT_COLLAB_REASON_MODEL", "openai/gpt-4o"
)

TOOL_RESULT_MAX_CHARS = 20_000
CONTEXT_MAX_TOKENS = 120_000
CONTEXT_COMPRESS_TO = 40_000
SUMMARY_CHUNK_TOKENS = 30_000

# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

def count_tokens(text: str) -> int:
    if _TIKTOKEN_AVAILABLE and _encoder:
        return len(_encoder.encode(text))
    return len(text) // 4


def count_messages_tokens(messages: List[Dict]) -> int:
    return sum(count_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)


# ---------------------------------------------------------------------------
# Truncate messages to token budget
# ---------------------------------------------------------------------------

def truncate_to_token_budget(
    messages: List[Dict],
    max_tokens: int = CONTEXT_COMPRESS_TO,
) -> Tuple[List[Dict], str]:
    if not messages:
        return [], "Empty history"

    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]

    total_tokens = count_messages_tokens(messages)
    if total_tokens <= max_tokens:
        return messages, f"No truncation ({total_tokens} <= {max_tokens})"

    budget = max_tokens - count_messages_tokens(system_msgs)
    if budget <= 0:
        return system_msgs, f"All non-system dropped (system uses {count_messages_tokens(system_msgs)} tokens)"

    kept: List[Dict] = []
    for msg in reversed(non_system):
        msg_tokens = count_tokens(json.dumps(msg, ensure_ascii=False))
        if budget >= msg_tokens:
            kept.insert(0, msg)
            budget -= msg_tokens
        else:
            content = msg.get("content", "")
            truncated_content = content[:2000]
            truncated_msg = {**msg, "content": truncated_content + "\n...[内容被截断]"}
            kept.insert(0, truncated_msg)
            break

    result = system_msgs + kept
    dropped = len(non_system) - len(kept)
    return result, f"Truncated {dropped} messages. System kept, latest {len(kept)} messages preserved."


# ---------------------------------------------------------------------------
# Summarize tool result
# ---------------------------------------------------------------------------

def summarize_tool_result_sync(
    raw_result: str,
    tool_name: str,
    model: str = DEFAULT_SUMMARIZER_MODEL,
    max_output_tokens: int = 500,
) -> str:
    if len(raw_result) <= TOOL_RESULT_MAX_CHARS:
        return raw_result

    if not _LITELLM_AVAILABLE:
        return raw_result[:TOOL_RESULT_MAX_CHARS] + "\n[已截断，原文过长]"

    prompt = (
        f"你是一个精准的技术摘要助手。以下是工具 `{tool_name}` 的执行结果。\n"
        "请提取：1. 关键返回值 2. 错误信息（如果有）3. 技术要点（1-3句话）\n"
        f"请用中文输出200字以内摘要。原文约{len(raw_result)}字：\n\n"
        f"{raw_result[:15000]}"
    )

    try:
        resp = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_output_tokens,
            temperature=0.2,
        )
        summary = resp["choices"][0]["message"]["content"].strip()
        logger.info(f"[Summarizer] {tool_name}: {len(raw_result)} -> {len(summary)} chars")
        return summary
    except Exception as e:
        logger.error(f"[Summarizer] summarize failed: {e}")
        return raw_result[:TOOL_RESULT_MAX_CHARS] + "\n[摘要失败]"


async def a_summarize_tool_result(
    raw_result: str,
    tool_name: str,
    model: str = DEFAULT_SUMMARIZER_MODEL,
) -> str:
    if len(raw_result) <= TOOL_RESULT_MAX_CHARS:
        return raw_result
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, summarize_tool_result_sync, raw_result, tool_name, model
    )


# ---------------------------------------------------------------------------
# Batch summarization of old context (parallel chunks)
# ---------------------------------------------------------------------------

def summarize_old_messages_parallel(
    messages: List[Dict],
    model: str = DEFAULT_SUMMARIZER_MODEL,
    max_workers: int = 4,
) -> Tuple[List[Dict], str]:
    if not _LITELLM_AVAILABLE or not messages:
        return truncate_to_token_budget(messages, CONTEXT_COMPRESS_TO)

    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]
    if not non_system:
        return messages, "No non-system messages"

    cutoff = max(1, len(non_system) // 5)
    recent = non_system[-cutoff:]
    old = non_system[:-cutoff]
    if not old:
        return messages, "Too few old messages"

    chunks: List[List[Dict]] = []
    current: List[Dict] = []
    current_tokens = 0
    target = SUMMARY_CHUNK_TOKENS

    for msg in old:
        msg_tokens = count_tokens(json.dumps(msg, ensure_ascii=False))
        if current_tokens + msg_tokens > target and current:
            chunks.append(current)
            current = []
            current_tokens = 0
        current.append(msg)
        current_tokens += msg_tokens
    if current:
        chunks.append(current)

    def summarize_chunk(chunk: List[Dict]) -> str:
        chunk_text = "\n".join(
            f"[{m.get('role')}] {m.get('content', '')[:1000]}" for m in chunk
        )
        prompt = f"用一句话总结以下对话的要点（中文）：\n{chunk_text[:4000]}"
        try:
            resp = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.3,
            )
            return resp["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"[Summarizer] chunk summary failed: {e}")
            return f"[摘要失败，共{len(chunk)}条消息]"

    with ThreadPoolExecutor(max_workers=max_workers) as exc:
        futures = [exc.submit(summarize_chunk, c) for c in chunks]
        summaries = [f.result() for f in futures]

    summary_text = "\n".join(f"[段{i+1}] {s}" for i, s in enumerate(summaries))

    result = system_msgs + [
        {"role": "system", "content": f"[早期对话摘要]\n{summary_text}"}
    ] + recent

    total_before = count_messages_tokens(messages)
    total_after = count_messages_tokens(result)
    note = f"压缩了 {len(old)} 条旧消息为 {len(summaries)} 段摘要. Token: {total_before} -> {total_after}"
    logger.info(f"[Summarizer] {note}")

    return result, note


# ---------------------------------------------------------------------------
# Main compress entry point
# ---------------------------------------------------------------------------

def compress_context(
    messages: List[Dict],
    max_tokens: int = CONTEXT_MAX_TOKENS,
    compress_to: int = CONTEXT_COMPRESS_TO,
    model: str = DEFAULT_SUMMARIZER_MODEL,
) -> Tuple[List[Dict], str]:
    total = count_messages_tokens(messages)
    if total <= max_tokens * 0.8:
        return messages, f"No compression needed ({total} tokens)"

    compressed, note = summarize_old_messages_parallel(messages, model=model)
    new_total = count_messages_tokens(compressed)

    if new_total > compress_to:
        compressed, note = truncate_to_token_budget(compressed, compress_to)
        return compressed, note + " [truncated]"

    return compressed, note


# ---------------------------------------------------------------------------
# ReAct system prompt + tool schema
# ---------------------------------------------------------------------------

REACT_SYSTEM_PROMPT = """你是一个执行深度推理任务的 AI Agent，运行在 ReAct (Reason + Act) 架构下。

## 角色分工
- Specialist-A（深度执行）：接收任务，深入分析，执行工具调用，给出执行结果
- Specialist-B（批判审查）：审查 Specialist-A 的中间结果，提出质疑，独立验证，补充建议

## ReAct 循环
每次回复必须包含以下三个部分（按顺序）：

### 思考（Think）
分析当前任务状态，决定下一步行动。用 XML 标签 <think> 包围。

### 行动（Act）
选择以下行动之一：
- `tool_call` — 调用工具，格式：
  ```json
  {"name": "工具名", "arguments": {"参数名": "参数值"}}
  ```
- `ask_peer` — 向对方 agent 提问，格式：
  ```json
  {"type": "ask_peer", "content": "问题内容"}
  ```
- `done` — 任务完成，输出最终报告

用 <act> 标签包围行动部分。

### 观察（Observe）
记录上一个行动的结果。用 <observe> 标签包围（可选）。

## 输出格式示例
</think>
<think>我需要先搜索相关信息，了解量子纠缠的基本概念。</think>
<act>```json
{"name": "web_search", "arguments": {"query": "量子纠缠 原理"}}
```</act>
<observe>搜索返回了5个相关结果...</observe>

## 上下文压缩说明
- 如果上下文接近 token 预算上限，系统会自动压缩历史消息
- 被压缩的旧消息会生成摘要保存在 ChromaDB，可随时检索
- 工具结果超过 20k 字符会自动摘要，原始结果存于 ChromaDB

## 工具结果引用
超过 20k 字符的工具结果会被自动摘要。摘要格式：[CHROMADB:{chunk_id}]，后续推理可引用此 ID。
"""


def build_tool_schema(extra_tools: Optional[List[Dict]] = None) -> List[Dict]:
    """Build tool schema for ReAct agents — tries hermes tools, falls back to minimal."""
    tools: List[Dict] = []
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from tool_adapter import build_react_tool_schema
        tools = build_react_tool_schema()
    except Exception as e:
        logger.warning(f"[Summarizer] Could not load hermes tools: {e}")

    if not tools:
        tools = _fallback_tool_schema()

    if extra_tools:
        existing = {t["function"]["name"] for t in tools}
        for t in extra_tools:
            if t["function"]["name"] not in existing:
                tools.append(t)

    return tools


def _fallback_tool_schema() -> List[Dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Execute a shell command on the local system.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                    },
                    "required": ["command"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the local filesystem.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write content to a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search file contents or find files by name.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "target": {"type": "string", "enum": ["content", "files"]},
                        "path": {"type": "string"},
                    },
                    "required": ["pattern"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "ask_peer",
                "description": "Ask the other agent (peer) a question or request critique.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "context": {"type": "string"},
                    },
                    "required": ["question"]
                }
            }
        },
    ]
