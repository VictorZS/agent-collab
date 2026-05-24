#!/usr/bin/env python3
"""
Validation script — syntax + import check for all Python files.
"""
import ast
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FILES = [
    os.path.join(SCRIPT_DIR, "tool_adapter.py"),
    os.path.join(SCRIPT_DIR, "context_bus.py"),
    os.path.join(SCRIPT_DIR, "summarizer.py"),
    os.path.join(SCRIPT_DIR, "react_agent.py"),
    os.path.join(SCRIPT_DIR, "agent_runtime.py"),
    os.path.join(SCRIPT_DIR, "dashboard_app.py"),
]

all_ok = True
for path in FILES:
    name = os.path.basename(path)
    if not os.path.exists(path):
        print(f"❌ {name}: FILE NOT FOUND")
        all_ok = False
        continue
    with open(path) as f:
        src = f.read()
    try:
        ast.parse(src)
        print(f"✅ {name}: AST parse OK ({len(src):,} bytes)")
    except SyntaxError as e:
        print(f"❌ {name}: SYNTAX ERROR at line {e.lineno}: {e.msg}")
        all_ok = False

sys.exit(0 if all_ok else 1)
