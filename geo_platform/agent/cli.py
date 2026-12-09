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
import os
import sys
import time
from pathlib import Path

from . import bench, core

LAB_CURRENT = Path(__file__).resolve().parents[2] / "Agent Lab" / "work" / ".current"   # set by lab.py start


def _print(x):
    print(json.dumps(x, indent=1, default=str, ensure_ascii=False))


def mcp_serve():
    """Minimal MCP server (JSON-RPC 2.0 over stdio): initialize, tools/list, tools/call."""
    from . import __version__
    tools = core.schemas("mcp")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            bad = None if isinstance(msg, dict) else (-32600, "Invalid Request: not a single JSON-RPC object")
        except ValueError:
            bad = (-32700, "Parse error: not JSON")
        if bad:                                      # a malformed message is answered, never the end of the server
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                         "error": {"code": bad[0], "message": bad[1]}}) + "\n")
            sys.stdout.flush()
            continue
        if "id" not in msg:                          # a notification (initialized, cancelled): nothing to answer
            continue
        mid, method, res, err = msg.get("id"), msg.get("method"), None, None
        p = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if method == "initialize":
            res = {"protocolVersion": p.get("protocolVersion", "2024-11-05"),
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": "underground-design-book", "version": __version__}}
        elif method == "tools/list":
            res = {"tools": tools}
        elif method == "tools/call":
            try:
                out = core.call(p.get("name"), p.get("arguments") or {})
                res = {"content": [{"type": "text", "text": json.dumps(out)}]}
            except core.ToolError as e:
                res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
            except Exception as e:                   # noqa: BLE001 - a tool's own bug is reported, not fatal
                res = {"content": [{"type": "text", "text": f"error: {type(e).__name__}: {e}"}], "isError": True}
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
    p = sub.add_parser("call"); p.add_argument("tool"); p.add_argument("args", nargs="*")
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
        # usage errors in plain text, so the command they suggest can be copied as printed
        lab_form = f'python "Agent Lab/lab.py" call {a.tool} key=value ...'
        if len(a.args) > 1 or (a.args and not a.args[0].lstrip().startswith("{") and "=" in a.args[0]):
            print("error: python -m geo_platform.agent call takes the arguments as one JSON object. key=value is "
                  f"the Agent Lab's form, which also logs the call to the sheet's audit log:\n  {lab_form}")
            return 1
        try:
            args = json.loads(a.args[0] if a.args else "{}")
        except ValueError as e:
            print(f"error: the arguments are not valid JSON ({e}). Windows PowerShell 5.1 removes the double quotes "
                  f"inside an argument; there, and for an Agent Lab sheet (whose calls are logged), use:\n  {lab_form}")
            return 1
        if not isinstance(args, dict):
            print("error: the arguments must be a JSON object, {...}"); return 1
        try:
            _print(core.call(a.tool, args))
        except (core.ToolError, ValueError) as e:
            _print({"error": str(e)}); return 1
        except Exception as e:                       # noqa: BLE001 - a tool's own bug: a message, not a traceback
            _print({"error": f"{a.tool} failed ({type(e).__name__}: {e}); this is a fault in the tool, not in "
                             "the arguments: please report it"}); return 1
        # someone typing at a terminal after lab.py start (a student), not a program such as a benchmark agent
        if not os.environ.get("GEO_AGENT_AUDIT") and LAB_CURRENT.exists() and sys.stderr.isatty():
            print(f"(not logged: an Agent Lab sheet's calls are made with  {lab_form})", file=sys.stderr)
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
