# Quickstart — Agent Collab

## 前置条件

```bash
# 1. Redis (必须)
redis-server
redis-cli ping  # → PONG

# 2. Python依赖
pip install redis chromadb tiktoken fastapi uvicorn litellm

# 3. API Key (二选一)
export OPENAI_API_KEY=sk-...        # OpenAI
export MINIMAX_API_KEY=...          # MiniMax
```

## 30秒启动

```bash
cd ~/.hermes/skills/autonomous-ai-agents/agent-collab/scripts

# 最简运行
python3 agent_runtime.py \
  --task "用Python写一个快速排序算法" \
  --model openai/gpt-4o-mini
```

## Dashboard

```bash
# 另一个终端
curl http://localhost:8765/api/state | python3 -m json.tool
```

## 完整示例

```bash
python3 agent_runtime.py \
  --task "研究Transformer架构的核心attention机制" \
  --model openai/gpt-4o \
  --max-turns 8 \
  --dashboard-port 8765 \
  --verbose
```

## 中断恢复

```bash
# Session ID会打印在启动时
# 重启时加 --session-id 和 --resume
python3 agent_runtime.py \
  --session-id <之前ID> \
  --resume \
  --model openai/gpt-4o
```

## 验证工具加载

```bash
cd ~/.hermes/skills/autonomous-ai-agents/agent-collab/scripts
python3 -c "
import sys; sys.path.insert(0, '.')
from tool_adapter import get_tool_names
print('Tools:', ', '.join(get_tool_names()))
"
```

## 验证语法

```bash
cd ~/.hermes/skills/autonomous-ai-agents/agent-collab/scripts
python3 validate.py
```
