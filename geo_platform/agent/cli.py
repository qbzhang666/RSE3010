"""Command line of the book agent.

  list [--chapter N] [--query WORDS]       one line per tool
  describe TOOL                            description and argument schema
  call TOOL '{json}'                       run a tool, print its JSON output
  bench --agent scripted|naive|anthropic|openai [--k 3] [--set basic,trap,hard,judgement] [--chapters 16,26]
        [--model M] [--base-url URL] [--toolset all|chapter|search] [--out FILE]
  bench --prepare-external DIR [--k 1] [--set ...] [--chapters ...]
  bench --score-external DIR [--out FILE]
  validate                                 check every task file and the scripted baseline
  mcp                                      serve the tools over stdio (Model Context Protocol)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import bench, core


def _print(x):
    print(json.dumps(x, indent=1, default=str, ensure_ascii=False))


def mcp_serve():
    """Minimal MCP server (JSON-RPC 2.0 over stdio): initialize, tools/list, tools/call."""
    from . import __version__
    tools = core.schemas("mcp")
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        mid, method, res, err = msg.get("id"), msg.get("method"), None, None
        if method == "initialize":
            res = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2024-11-05"),
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": "underground-design-book", "version": __version__}}
        elif method == "tools/list":
            res = {"tools": tools}
        elif method == "tools/call":
            p = msg.get("params", {})
            try:
                out = core.call(p["name"], p.get("arguments") or {})
                res = {"content": [{"type": "text", "text": json.dumps(out)}]}
            except core.ToolError as e:
                res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
        elif mid is None:
            continue
        else:
            err = {"code": -32601, "message": f"unknown method {method}"}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, **({"error": err} if err else {"result": res})}) + "\n")
        sys.stdout.flush()


def _split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geo_platform.agent", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--chapter"); p.add_argument("--query")
    p = sub.add_parser("describe"); p.add_argument("tool")
    p = sub.add_parser("call"); p.add_argument("tool"); p.add_argument("args", nargs="?", default="{}")
    p = sub.add_parser("bench")
    p.add_argument("--agent", default="scripted"); p.add_argument("--k", type=int, default=3)
    p.add_argument("--set"); p.add_argument("--chapters"); p.add_argument("--modules")
    p.add_argument("--model"); p.add_argument("--base-url"); p.add_argument("--toolset", default=None)
    p.add_argument("--out"); p.add_argument("--prepare-external"); p.add_argument("--score-external")
    p.add_argument("--full", action="store_true", help="print every trial, not only the summary")
    p.add_argument("--rotate", action="store_true", help="external trials: rotate the phrasings across tasks")
    p = sub.add_parser("validate"); p.add_argument("--modules", help="comma-separated task/tool modules")
    sub.add_parser("mcp")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        _print(core.listing(a.chapter, a.query))
    elif a.cmd == "describe":
        core.load_all()
        if a.tool not in core.REGISTRY:
            _print({"error": f"unknown tool {a.tool}"}); return 1
        _print(core.REGISTRY[a.tool].schema("anthropic"))
    elif a.cmd == "call":
        try:
            _print(core.call(a.tool, json.loads(a.args)))
        except (core.ToolError, ValueError) as e:
            _print({"error": str(e)}); return 1
    elif a.cmd == "validate":
        mods = _split(a.modules)
        errs = {}
        for f in sorted(bench.TASK_DIR.glob("*.json")):
            if mods and f.stem not in mods:
                continue
            e = bench.validate_task_file(f)
            if e:
                errs[f.name] = e
        tasks = bench.load_tasks(modules=mods)
        r = bench.run(bench.scripted_agent, tasks, k=1, name="scripted")
        nv = bench.run(bench.naive_agent, [t for t in tasks if t.set in ("trap", "hard")], k=1, name="naive")
        naive_passes = [x["id"] for x in nv["per_task"] if x["pass_k"]]
        _print({"load_errors": core.LOAD_ERRORS, "task_file_errors": errs, "scripted": r["overall"],
                "scripted_failures": r["failures"], "naive_passes_trap_or_hard": naive_passes,
                "tools": len(core.load_all()), "tasks": len(tasks)})
        return 1 if errs or r["failures"] or naive_passes or core.LOAD_ERRORS else 0
    elif a.cmd == "bench":
        tasks = bench.load_tasks(_split(a.set), _split(a.chapters), _split(a.modules))
        if a.prepare_external:
            n = bench.prepare_external(a.prepare_external, tasks, a.k, rotate=a.rotate)
            _print({"trials": n, "dir": a.prepare_external}); return 0
        if a.score_external:
            r = bench.score_external(a.score_external)
        else:
            if a.agent == "scripted":
                agent, name = bench.scripted_agent, "scripted"
            elif a.agent == "naive":
                agent, name = bench.naive_agent, "naive"
            elif a.agent == "anthropic":
                from .llm import AnthropicAgent
                agent = AnthropicAgent(a.model, a.toolset or "all"); name = agent.name
            elif a.agent == "openai":
                from .llm import OpenAIAgent
                agent = OpenAIAgent(a.model, a.base_url, toolset=a.toolset or "search"); name = agent.name
            else:
                ap.error(f"unknown agent {a.agent}")
            r = bench.run(agent, tasks, a.k, name)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps({"run": time.strftime("%Y-%m-%d %H:%M"), **r}, indent=1, default=str),
                                   encoding="utf-8")
        _print(r if a.full else {k: v for k, v in r.items() if k != "per_task"})
    elif a.cmd == "mcp":
        mcp_serve()
    return 0
