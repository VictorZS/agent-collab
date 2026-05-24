#!/usr/bin/env python3
"""
Tool Adapter — bridges agent-collab ReAct agents to hermes-agent built-in tools.

Loads hermes tools via `handle_function_call` dispatch, with:
- Async wrapper (runs in persistent event loop)
- Token-budget-aware result truncation
- Real hermes tool schemas (hardcoded, compatible with Python 3.9+)
- Shared tool schema across both Specialist agents
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hermes tool schemas (compatible with Python 3.9, extracted from hermes-agent)
# ---------------------------------------------------------------------------

HERMES_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Execute a shell command on the local system. Returns stdout+stderr output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {"type": "integer", "description": "Max seconds to wait (default 180)."},
                    "workdir": {"type": "string", "description": "Working directory for the command."},
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the local filesystem with optional offset and limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative path to the file."},
                    "offset": {"type": "integer", "description": "Line to start reading from (1-indexed, default 1)."},
                    "limit": {"type": "integer", "description": "Max lines to read (default 500, max 2000)."},
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates or overwrites the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative path."},
                    "content": {"type": "string", "description": "Content to write."},
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search file contents (regex) or find files by name (glob). Ripgrep-backed, faster than shell equivalents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern (content search) or glob pattern (file search)."},
                    "target": {"type": "string", "enum": ["content", "files"], "description": "'content' searches inside files, 'files' finds files by name."},
                    "path": {"type": "string", "description": "Directory or file to search in (default current working directory)."},
                    "file_glob": {"type": "string", "description": "Filter files by pattern in grep mode (e.g. '*.py')."},
                    "limit": {"type": "integer", "description": "Max results to return (default 50)."},
                    "output_mode": {"type": "string", "enum": ["content", "files_only", "count"], "description": "Output format: 'content' shows matching lines with line numbers, 'files_only' lists file paths, 'count' shows match counts per file."},
                    "context": {"type": "integer", "description": "Number of context lines before and after each match (grep mode only)."},
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "patch",
            "description": "Targeted find-and-replace edit in files. Uses fuzzy matching so minor whitespace/indentation differences won't break it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["replace", "patch"], "description": "'replace' for targeted find-and-replace, 'patch' for V4A multi-file patches."},
                    "path": {"type": "string", "description": "File path to edit (required for 'replace' mode)."},
                    "old_string": {"type": "string", "description": "Text to find in the file. Must be unique unless replace_all=true."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
                    "patch": {"type": "string", "description": "V4A format patch content (required for 'patch' mode)."},
                },
                "required": ["path", "old_string", "new_string"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_minimax_coding_plan_web_search",
            "description": "Web search API that works just like Google Search. Returns search results with titles, links, snippets, and dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query. Aim for 3-5 keywords for best results."},
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "Spawn one or more subagents to work on tasks in isolated contexts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "What the subagent should accomplish. Be specific and self-contained."},
                    "context": {"type": "string", "description": "Background information the subagent needs."},
                    "toolsets": {"type": "array", "items": {"type": "string"}, "description": "Toolsets to enable for this subagent."},
                },
                "required": ["goal"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cronjob",
            "description": "Manage scheduled cron jobs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["create", "list", "update", "pause", "resume", "remove", "run"], "description": "Action to perform."},
                    "job_id": {"type": "string", "description": "Required for update/pause/resume/remove/run."},
                    "prompt": {"type": "string", "description": "For create: the full self-contained prompt."},
                    "schedule": {"type": "string", "description": "For create/update: schedule expression."},
                    "name": {"type": "string", "description": "Optional human-friendly name."},
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "image_generate",
            "description": "Generate high-quality images from text prompts using AI image generation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "The text prompt describing the desired image."},
                    "aspect_ratio": {"type": "string", "enum": ["landscape", "square", "portrait"], "description": "Aspect ratio (default landscape)."},
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_minimax_text_to_image",
            "description": "Generate an image from a text prompt using MiniMax image generation model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "aspect_ratio": {"type": "string", "description": "Values: 1:1, 16:9, 4:3, 3:2, 2:3, 3:4, 9:16, 21:9"},
                    "n": {"type": "integer", "description": "Number of images to generate (1-9)."},
                    "output_directory": {"type": "string"},
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_minimax_music_generation",
            "description": "Create music generation task using AI models from prompt and lyrics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Music creation inspiration describing style, mood, scene."},
                    "lyrics": {"type": "string", "description": "Song lyrics. Use newline to separate lines. Supports structure tags [Intro][Verse][Chorus][Bridge][Outro]."},
                    "output_directory": {"type": "string"},
                },
                "required": ["prompt", "lyrics"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_minimax_generate_video",
            "description": "Generate a video from a prompt or image using AI video generation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "model": {"type": "string"},
                    "first_frame_image": {"type": "string"},
                    "duration": {"type": "integer"},
                    "resolution": {"type": "string"},
                    "output_directory": {"type": "string"},
                    "async_mode": {"type": "boolean"},
                },
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_minimax_voice_clone",
            "description": "Clone a voice using provided audio files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "voice_id": {"type": "string"},
                    "file": {"type": "string"},
                    "text": {"type": "string"},
                    "output_directory": {"type": "string"},
                },
                "required": ["voice_id", "file", "text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": "Send a message to a connected messaging platform (Feishu, Telegram, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["send", "list"], "description": "'send' (default) sends a message. 'list' returns all available channels."},
                    "target": {"type": "string", "description": "Delivery target: 'platform', 'platform:#channel-name', or 'platform:chat_id'."},
                    "message": {"type": "string", "description": "The message text to send."},
                },
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "skill_view",
            "description": "Load a skill's full content or access its linked files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill name."},
                    "file_path": {"type": "string", "description": "Path to a linked file within the skill."},
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": "Save durable information to persistent memory that survives across sessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                    "target": {"type": "string", "enum": ["memory", "user"]},
                    "content": {"type": "string"},
                    "old_text": {"type": "string"},
                },
                "required": ["action", "target", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "todo",
            "description": "Manage your task list for the current session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "content": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]}}, "required": ["id", "content", "status"]}},
                    "merge": {"type": "boolean"},
                },
            }
        }
    },
]

HERMES_TOOL_NAMES = [t["function"]["name"] for t in HERMES_TOOL_SCHEMAS]
logger.info(f"[ToolAdapter] Registered {len(HERMES_TOOL_SCHEMAS)} hermes tools")


# ---------------------------------------------------------------------------
# Persistent event loop for async tool execution
# ---------------------------------------------------------------------------
_tool_loop: Optional[asyncio.AbstractEventLoop] = None
_tool_loop_lock = threading.Lock()


def _get_tool_loop() -> asyncio.AbstractEventLoop:
    global _tool_loop
    with _tool_loop_lock:
        if _tool_loop is None or _tool_loop.is_closed():
            _tool_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(_tool_loop)
        return _tool_loop


# ---------------------------------------------------------------------------
# Sync tool execution via hermes handle_function_call
# ---------------------------------------------------------------------------

def _sync_handle_tool(function_name: str, function_args: Dict[str, Any]) -> str:
    """Run hermes handle_function_call in a thread pool."""
    HERMES_AGENT_PATH = os.path.expanduser("~/.hermes/hermes-agent")
    if HERMES_AGENT_PATH not in sys.path:
        sys.path.insert(0, HERMES_AGENT_PATH)

    try:
        import hermes_bootstrap  # noqa: UTF-8 bootstrap
        from model_tools import handle_function_call
        result = handle_function_call(
            function_name=function_name,
            function_args=function_args,
            task_id=None,
            session_id=None,
        )
        # Serialize result
        if hasattr(result, "__data__"):
            return json.dumps(result.__data__, ensure_ascii=False)
        if isinstance(result, (dict, list)):
            return json.dumps(result, ensure_ascii=False)
        return str(result) if result is not None else ""
    except Exception as e:
        logger.error(f"[ToolAdapter] handle_function_call({function_name}) error: {e}")
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# Async wrapper
# ---------------------------------------------------------------------------

async def async_handle_tool(
    function_name: str,
    function_args: Dict[str, Any],
    timeout: float = 60.0,
) -> str:
    """Async wrapper — runs tool in thread pool, returns result string."""
    loop = _get_tool_loop()
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(None, _sync_handle_tool, function_name, function_args),
            timeout=timeout,
        )
        return result
    except asyncio.TimeoutError:
        return json.dumps({"error": f"Tool timeout after {timeout}s"})


# ---------------------------------------------------------------------------
# ask_peer (internal, not a real tool call)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_react_tool_schema() -> List[Dict]:
    """Return the full list of hermes tool schemas for ReAct tool-calling."""
    return HERMES_TOOL_SCHEMAS


async def execute_tool(
    name: str,
    arguments: Dict[str, Any],
    timeout: float = 60.0,
) -> str:
    """Execute a named tool with arguments, return result string."""
    if name == "ask_peer":
        return json.dumps({"type": "ask_peer", "content": arguments.get("content", "")})

    if name not in HERMES_TOOL_NAMES:
        return json.dumps({"error": f"Unknown tool: {name}"})

    return await async_handle_tool(name, arguments, timeout=timeout)


def get_tool_names() -> List[str]:
    return HERMES_TOOL_NAMES
