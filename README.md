# Agent Collab

Two-Hermes-agent ReAct collaboration framework. Specialist-A (depth executor) and Specialist-B (critical reviewer) alternate turns through a shared Redis + ChromaDB context bus, with real-time SSE dashboard.

## Architecture

```
Specialist-A (ReAct) ←→ ContextBus (Redis List + pub/sub + ChromaDB) ←→ Specialist-B (ReAct)
                                                                           ↓
                                                              FastAPI SSE Dashboard (port 8765)
```

**State machine:** `IDLE → INIT → RUNNING_A → WAIT_B → RUNNING_B → WAIT_A → CONVERGED → DONE`

## Features

- **17 hermes built-in tools**: terminal, read_file, write_file, search_files, patch, web_search, image generation, music generation, video generation, voice cloning, delegate_task, cronjob, send_message, skill_view, memory, todo
- **Context compression**: tiktoken-based token counting, >70% window → parallel batch summarization
- **Tool-result offloading**: >20k chars → litellm summarization + ChromaDB persistence
- **Checkpoint / resume**: every turn snapshot, `--resume` flag
- **SSE dashboard**: reconnect + exponential backoff + polling fallback

## Quick Start

```bash
# Prerequisites
redis-server
pip install redis chromadb tiktoken fastapi uvicorn litellm

# Run
cd scripts
python3 agent_runtime.py \
  --task "Explain quantum entanglement with a real-life analogy" \
  --model openai/gpt-4o-mini
```

## Files

```
agent-collab/
├── SKILL.md                          # Full skill documentation
├── scripts/
│   ├── validate.py                   # Syntax validation
│   ├── tool_adapter.py               # 17 hermes tool schemas
│   ├── context_bus.py                # Redis + ChromaDB bus
│   ├── summarizer.py                 # tiktoken + litellm compression
│   ├── react_agent.py                # ReAct loop agent
│   ├── agent_runtime.py              # Dual-agent state machine
│   └── dashboard_app.py              # FastAPI SSE dashboard
└── references/
    └── quickstart.md
```
