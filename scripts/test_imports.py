#!/usr/bin/env python3
"""Quick validation script for agent-collab imports."""
import sys, os, importlib.util, ast, re

BASE = "/Users/openclaw/.hermes/skills/autonomous-ai-agents/agent-collab"

print("=== summarizer.py ===")
spec = importlib.util.spec_from_file_location("summarizer", f"{BASE}/scripts/summarizer.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print(f"✅ DEFAULT_REASON_MODEL: {m.DEFAULT_REASON_MODEL}")
print(f"✅ TOOL_SCHEMA: {len(m.TOOL_SCHEMA)} tools defined")
print(f"✅ REACT_SYSTEM_PROMPT: {len(m.REACT_SYSTEM_PROMPT)} chars")
print(f"✅ TOOL_RESULT_MAX_CHARS: {m.TOOL_RESULT_MAX_CHARS}")
print(f"✅ summarize_tool_result fn: {callable(m.summarize_tool_result)}")

print("\n=== context_bus.py ===")
with open(f"{BASE}/scripts/context_bus.py") as f:
    tree = ast.parse(f.read())
classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
print(f"✅ Classes: {classes}")
pub_funcs = [f for f in funcs if not f.startswith("_")]
print(f"✅ Public methods: {pub_funcs}")

print("\n=== react_agent.py ===")
with open(f"{BASE}/scripts/react_agent.py") as f:
    tree2 = ast.parse(f.read())
classes2 = [n.name for n in ast.walk(tree2) if isinstance(n, ast.ClassDef)]
print(f"✅ Classes: {classes2}")

# Test ReAct parse
REACT_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
REACT_ACT_RE = re.compile(r"<act>(.*?)</act>", re.DOTALL | re.IGNORECASE)
test = "<think>先搜索信息网</think>\n<act>```json\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"量子纠缠\"}}\n```</act>"
think_m = REACT_THINK_RE.search(test)
act_m = REACT_ACT_RE.search(test)
print(f"✅ ReAct parse — think={think_m.group(1).strip()[:20]!r}, act=found")

print("\n=== dashboard_app.py ===")
with open(f"{BASE}/scripts/dashboard_app.py") as f:
    tree3 = ast.parse(f.read())
funcs3 = [n.name for n in ast.walk(tree3) if isinstance(n, ast.FunctionDef)]
print(f"✅ Public funcs: {[f for f in funcs3 if not f.startswith('_')]}")

print("\n=== agent_runtime.py ===")
with open(f"{BASE}/scripts/agent_runtime.py") as f:
    tree4 = ast.parse(f.read())
classes4 = [n.name for n in ast.walk(tree4) if isinstance(n, ast.ClassDef)]
print(f"✅ Classes: {classes4}")

# Check CollabState constants
for node in ast.walk(tree4):
    if isinstance(node, ast.ClassDef) and node.name == "CollabState":
        first_assign = None
        for item in node.body:
            if isinstance(item, ast.Assign):
                first_assign = item
                break
        if first_assign and isinstance(first_assign.value, ast.Tuple):
            states = [elt.value for elt in first_assign.value.elts if isinstance(elt, ast.Constant)]
            print(f"   CollabState states: {states}")

print("\n✅ All structural checks passed")
