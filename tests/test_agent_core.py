"""The book agent as a whole: registry, schemas, task files, reference agents, CLI and MCP server.

The scripted agent replays each task's reference plan; it must solve every task, which checks that the expected
answers, the plans and the tools agree. The naive agent must fail every trap and hard task, which checks that the
traps bite.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from geo_platform.agent import bench, core  # noqa: E402

core.load_all()
TASK_FILES = sorted(bench.TASK_DIR.glob("*.json"))


def test_every_module_loads():
    assert core.LOAD_ERRORS == {}


def test_registry_is_consistent():
    assert len(core.REGISTRY) >= 5
    for name, t in core.REGISTRY.items():
        assert t.chapters and t.book_ref and t.summary, name
        assert t.params.get("type") == "object", name
        assert (t.fn.__doc__ or "").strip(), f"{name} has no docstring"
        for p in t.params.get("properties", {}):
            assert p == p.lower(), f"{name}.{p} not lower case"


def test_schemas_serialise():
    for style in ("anthropic", "openai", "mcp"):
        json.dumps(core.schemas(style))


def test_every_tool_module_has_tasks_and_tests():
    from geo_platform.agent import tools as pkg
    import pkgutil
    for m in pkgutil.iter_modules(pkg.__path__):
        if m.name.startswith("_"):
            continue
        assert (bench.TASK_DIR / f"{m.name}.json").exists(), f"no tasks for {m.name}"
        chap = m.name.split("_")[0]
        assert any(f.startswith(f"test_agent_{chap}") for f in os.listdir(os.path.join(ROOT, "tests"))), \
            f"no tests/test_agent_{chap}*.py for {m.name}"


@pytest.mark.parametrize("path", TASK_FILES, ids=[p.stem for p in TASK_FILES])
def test_task_file(path):
    assert bench.validate_task_file(path) == []


def test_task_ids_unique():
    ids = [t.id for t in bench.load_tasks()]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("task", bench.load_tasks(), ids=lambda t: t.id)
def test_scripted_solves(task):
    ok, why = bench.score(task, bench.scripted_agent(task, 0))
    assert ok, why


@pytest.mark.parametrize("task", bench.load_tasks(sets=["trap", "hard"]), ids=lambda t: t.id)
def test_naive_fails_traps(task):
    ok, why = bench.score(task, bench.naive_agent(task, 0))
    assert not ok, f"{task.id}: the naive plan passes, so the trap does not bite"


def test_guard_rejects_long_series():
    with pytest.raises(core.ToolError):
        core._guard({"x": list(range(core.MAX_SERIES + 1))})


def test_cli_and_mcp():
    env = {**os.environ, "PYTHONPATH": ROOT}
    out = subprocess.run([sys.executable, "-m", "geo_platform.agent", "list", "--chapter", "16"], cwd=ROOT,
                         capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0 and "ccm_analyse" in out.stdout
    msgs = "\n".join(json.dumps(m) for m in [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ccm_longitudinal_profile",
                                                                     "arguments": {"x_m": 3, "a_m": 6, "method": "panet"}}},
    ]) + "\n"
    out = subprocess.run([sys.executable, "-m", "geo_platform.agent", "mcp"], cwd=ROOT, input=msgs,
                         capture_output=True, text=True, env=env, timeout=120)
    lines = [json.loads(x) for x in out.stdout.splitlines() if x.strip()]
    assert [m["id"] for m in lines] == [1, 2, 3]
    assert len(lines[1]["result"]["tools"]) == len(core.REGISTRY)
    assert json.loads(lines[2]["result"]["content"][0]["text"])["ustar"] == pytest.approx(0.73)


def test_basic_check_without_jsonschema():
    # the fallback used when jsonschema is missing still refuses bad arguments
    t = core.REGISTRY["ccm_ground_reaction"]
    good = {"p0_mpa": 16.9, "a_m": 4.75, "nu": 0.22, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72}
    core._basic_check(t, good)
    for bad, word in [({**good, "nu": 0.6}, "nu"), ({**good, "method": "x"}, "method"),
                      ({**good, "extra": 1}, "Additional"), ({k: v for k, v in good.items() if k != "a_m"}, "missing"),
                      ({**good, "a_m": "4.75"}, "type")]:
        with pytest.raises(core.ToolError, match=word):
            core._basic_check(t, bad)
    # every task's scripted arguments pass the fallback as they pass jsonschema
    for task in bench.load_tasks():
        for step in task.scripted:
            core._basic_check(core.REGISTRY[step["tool"]], step.get("args", {}))


def test_llm_tool_messages_stay_valid_json():
    from geo_platform.agent import llm
    full = json.loads(llm.run_tool("list_tools", {}))
    assert len(full["tools"]) == len(core.REGISTRY)          # every tool named, nothing cut off
    assert json.loads(llm.run_tool("list_tools", {"chapter": "16"}))
    assert llm.run_tool("call_tool", {"arguments": {}}).startswith("error:")


def test_openai_agent_survives_malformed_arguments(monkeypatch):
    from geo_platform.agent import llm
    replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "function": {"name": "call_tool", "arguments": "{not json"}}]}}]},
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "2", "function": {"name": "submit_answer",
                                     "arguments": json.dumps({"status": "done", "result": {}, "note": "x"})}}]}}]},
    ])
    agent = llm.OpenAIAgent("stub")
    monkeypatch.setattr(agent, "_post", lambda payload: next(replies))
    task = bench.load_tasks(modules=["c16_analytical"])[0]
    assert agent(task, 0)["status"] == "done"
