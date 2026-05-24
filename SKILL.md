# Agent Collab — 双Agent ReAct协作框架

## 什么场景需要这个Skill

当单个Agent无法高效完成复杂任务时，让两个专业Agent**并行协作**：
- **Specialist-A**（深度执行）：深入分析 + 工具调用 + 执行
- **Specialist-B**（批判审查）：审查A的结果 → 质疑/补充/验证 → done或发回重做

典型场景：
- 复杂代码调试（一人写，一人审）
- 深度研究（一人查，一人评）
- 长文档生成（一人起草，一人润色）
- 任何需要**双重验证**的高风险任务

---

## 架构

```
┌─────────────────────────────────────────────────────────┐
│                   AgentCollabRunner                      │
│              (状态机: IDLE→RUNNING_A→WAIT_B→…)          │
└──────────────┬──────────────────────────┬───────────────┘
               │                          │
     ┌─────────▼──────────┐     ┌────────▼──────────┐
     │   ReActAgent (A)    │◄───►│  ReActAgent (B)  │
     │   深度执行专家       │     │   批判审查专家    │
     └─────────┬──────────┘     └────────┬──────────┘
               │                          │
     ┌─────────▼──────────────────────────▼──────────┐
     │                    ContextBus                   │
     │  Redis pub/sub (SSE事件) + Redis List (队列)  │
     │  + ChromaDB (工具结果持久化) + 上下文压缩       │
     └───────────────────────────────────────────────┘
                           │
                 ┌─────────▼──────────┐
                 │  FastAPI SSE Dashboard  │
                 │    Port 8765         │
                 └─────────────────────┘
```

### 状态机

```
IDLE → INIT → RUNNING_A → WAIT_B → RUNNING_B → WAIT_A
                     ↑                           │
                     └───────── CONVERGED ← DONE ┘
```

---

## 核心模块

### `tool_adapter.py`
- 接入 **17个hermes内置工具**：terminal / read_file / write_file / search_files / patch / delegate_task / cronjob / image_generate / send_message / skill_view / memory / todo / MCP工具（web_search / text_to_image / music_generation / generate_video / voice_clone）
- 所有工具统一JSON schema，ReAct循环直接tool_call
- `execute_tool(name, args)` — async执行，超时60s
- Python 3.9兼容（不依赖model_tools.py的3.10+语法）

### `context_bus.py`
- **Redis List** LPUSH/BRPOP 消息队列（A↔B通信）
- **Redis pub/sub** 实时SSE事件（Dashboard订阅）
- **Redis Hash** 共享KV（A/B共享状态）
- **ChromaDB** 工具结果持久化（>20k char自动摘要存ChromaDB）
- `async with ContextBus() as bus` 上下文管理
- 70% token预算触发压缩，压缩后Checkpoint存ChromaDB

### `summarizer.py`
- **tiktoken精确token计数**（不是len/4估算）
- **批量并行摘要**（ThreadPoolExecutor，old messages分组并行压缩）
- 工具结果 >20k char → litellm摘要 + ChromaDB存原始
- ReAct system prompt + tool schema builder

### `react_agent.py`
- ReAct循环：Think → Act(tool_call/ask_peer/done) → Observe
- `parse_react_output()` 解析XML标签 + JSON提取
- 上下文Token预算精确追踪，>70%触发压缩
- 工具结果>20k自动摘要存ChromaDB，引用格式 `[CHROMADB:{chunk_id}]`
- `ask_peer` 走ContextBus队列传递给对方Agent

### `agent_runtime.py`
- 状态机驱动双Agent交替执行
- **断点续跑**：每轮自动写snapshot，--resume恢复
- **超时控制**：每轮LLM call 120s，每Agent turn 300s，超时重试一次
- SIGINT/SIGTERM优雅退出，退出前写snapshot

### `dashboard_app.py`
- FastAPI + SSE，实时推送Agent状态/输出/事件日志
- **reconnect + exponential backoff**（15s心跳，最长30s间隔）
- **polling fallback**：SSE不可用时5s轮询
- Redis连接状态 / ChromaDB连接状态指示器

---

## 使用方法

### 基础运行

```bash
cd ~/.hermes/skills/autonomous-ai-agents/agent-collab/scripts

# 确认Redis运行
redis-cli ping  # 应返回 PONG

# 运行（默认模型需要API key）
python3 agent_runtime.py \
  --task "解释量子纠缠原理，并给出生活中的一个类比" \
  --model openai/gpt-4o

# 指定MiniMax模型（需环境变量MINIMAX_API_KEY）
python3 agent_runtime.py \
  --task "用Python写一个快速排序" \
  --model openai/gpt-4o-mini

# 查看Dashboard
# 浏览器打开 http://localhost:8765
```

### 带Dashboard和日志

```bash
python3 agent_runtime.py \
  --task "研究RAG架构并给出实现方案" \
  --model openai/gpt-4o \
  --dashboard-port 8765 \
  --verbose
```

### 断点续跑

```bash
# Session中断后，用相同session-id恢复
python3 agent_runtime.py \
  --session-id abc123 \
  --resume \
  --model openai/gpt-4o
```

### Python API

```python
import asyncio
from scripts.agent_runtime import AgentCollabRunner
from scripts.context_bus import ContextBus

async def main():
    bus = ContextBus(session_id="my-session")
    runner = AgentCollabRunner(
        task="分析量子计算的现状与未来",
        model="openai/gpt-4o",
        bus=bus,
        max_turns=10,
    )
    result = await runner.run()
    print(result.final_report)
    bus.close()

asyncio.run(main())
```

---

## 关键配置

| 环境变量 | 默认值 | 说明 |
|---------|-------|------|
| `REDIS_HOST` | localhost | Redis主机 |
| `REDIS_PORT` | 6379 | Redis端口 |
| `AGENT_COLLAB_SUMMARIZER_MODEL` | openai/gpt-4o-mini | 摘要用模型 |
| `AGENT_COLLAB_REASON_MODEL` | openai/gpt-4o | 推理用模型 |
| `MINIMAX_API_KEY` | — | MiniMax API密钥 |

---

## Token预算与压缩策略

| 阈值 | 动作 |
|------|------|
| 总context > 120k tokens | 触发压缩 |
| 总context > 84k tokens (70%) | 预压缩检查 |
| 工具结果 > 20k chars | litellm摘要 → ChromaDB存原始 |
| 摘要引用 | `[CHROMADB:{chunk_id}]` 格式 |

压缩策略：保留system prompt + 最近20% messages，old 80%分组并行摘要。

---

## 文件结构

```
agent-collab/
├── SKILL.md
├── references/
│   └── quickstart.md
└── scripts/
    ├── validate.py          # 语法验证
    ├── tool_adapter.py      # hermes工具接入（17个工具）
    ├── context_bus.py       # Redis + ChromaDB + 压缩
    ├── summarizer.py        # tiktoken + litellm摘要
    ├── react_agent.py       # ReAct循环 + Agent类
    ├── agent_runtime.py     # 双Agent状态机 + 断点续跑
    └── dashboard_app.py     # FastAPI SSE监控面板
```
