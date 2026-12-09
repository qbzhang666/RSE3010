"""The book agent as a whole: registry, schemas, task files, reference agents, CLI and MCP server.

The scripted agent replays each task's reference plan; it must solve every task, which checks that the expected
answers, the plans and the tools agree. The naive agent must fail every trap and hard task, which checks that the
traps bite.
"""

from __future__ import annotations

import json
import os
import re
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


def test_mcp_server_survives_malformed_messages():
    # a client's slip is answered as an error, and the server goes on to the next message
    msgs = "\n".join(["not json", "[1, 2]", json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                                        "params": {"arguments": {}}}),
                      json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                  "params": {"name": "ccm_longitudinal_profile", "arguments": [1]}}),
                      json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": "x"}),
                      json.dumps({"jsonrpc": "2.0", "id": 8, "method": "initialize", "params": "x"}),
                      json.dumps({"jsonrpc": "2.0", "method": "tools/call",            # a notification: no answer
                                  "params": {"name": "ccm_longitudinal_profile",
                                             "arguments": {"x_m": 3, "a_m": 6, "method": "panet"}}}),
                      json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list"})]) + "\n"
    out = subprocess.run([sys.executable, "-m", "geo_platform.agent", "mcp"], cwd=ROOT, input=msgs,
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT}, timeout=120)
    lines = [json.loads(x) for x in out.stdout.splitlines() if x.strip()]
    assert out.returncode == 0, out.stderr
    assert [m.get("id") for m in lines] == [None, None, 4, 5, 6, 8, 7]
    assert [m["error"]["code"] for m in lines[:2]] == [-32700, -32600]        # not JSON; JSON but not one object
    assert all(m["result"]["isError"] for m in lines[2:5]) and "tools" in lines[6]["result"]
    assert lines[5]["result"]["serverInfo"]["name"] == "underground-design-book"


def test_cli_call_points_key_value_to_the_lab():
    env = {**os.environ, "PYTHONPATH": ROOT}
    out = subprocess.run([sys.executable, "-m", "geo_platform.agent", "call", "ccm_ground_reaction", "p0_mpa=10",
                          "a_m=3"], cwd=ROOT, capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 1 and 'python "Agent Lab/lab.py" call ccm_ground_reaction key=value' in out.stdout
    assert "key=value is the Agent Lab's form" in out.stdout
    assert "\\\"" not in out.stdout                                      # plain text: copied as printed
    out = subprocess.run([sys.executable, "-m", "geo_platform.agent", "call", "ccm_ground_reaction", "{p0_mpa: 10}"],
                         cwd=ROOT, capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 1 and "not valid JSON" in out.stdout and "lab.py" in out.stdout


GOOD_CCM = {"p0_mpa": 16.9, "a_m": 4.75, "nu": 0.22, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72}


def test_cli_call_says_it_is_not_logged_to_a_student_only(tmp_path, monkeypatch, capsys):
    from geo_platform.agent import cli
    current = tmp_path / ".current"
    current.write_text("week07", encoding="utf-8")
    monkeypatch.setattr(cli, "LAB_CURRENT", current)
    monkeypatch.delenv("GEO_AGENT_AUDIT", raising=False)
    for tty, said in ((True, True), (False, False)):          # a terminal after lab.py start; a program
        monkeypatch.setattr(sys.stderr, "isatty", lambda: tty)
        assert cli.main(["call", "ccm_ground_reaction", json.dumps(GOOD_CCM)]) == 0
        assert ("not logged" in capsys.readouterr().err) is said
    current.unlink()                                            # no lab session: nothing to say
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    assert cli.main(["call", "ccm_ground_reaction", json.dumps(GOOD_CCM)]) == 0
    assert "not logged" not in capsys.readouterr().err


def test_a_tool_that_fails_is_logged_as_failed(tmp_path, monkeypatch, capsys):
    from geo_platform.agent import cli

    def boom(**kw):
        raise AttributeError("a bug")
    core.load_all()
    t = core.REGISTRY["ccm_ground_reaction"]
    monkeypatch.setitem(core.REGISTRY, "boom_tool", core.Tool("boom_tool", ("16",), "x", "x", t.params, boom))
    log = tmp_path / "a.jsonl"
    with pytest.raises(AttributeError):
        core.call("boom_tool", GOOD_CCM, audit=str(log))
    rec = json.loads(log.read_text(encoding="utf-8"))
    assert rec["ok"] is False and "AttributeError" in rec["error"]
    assert cli.main(["call", "boom_tool", json.dumps(GOOD_CCM)]) == 1      # a message, not a traceback
    assert "fault in the tool" in capsys.readouterr().out


def test_arguments_that_are_not_an_object():
    for args in ([1], "a_m=3", 5):
        with pytest.raises(core.ToolError, match="must be a JSON object"):
            core.call("ccm_ground_reaction", args)


def _keywords(s, acc):
    for k, v in s.items():
        acc.add(k)
        if k == "items" or (k == "additionalProperties" and isinstance(v, dict)):
            _keywords(v, acc)
        if k == "properties":
            for p in v.values():
                _keywords(p, acc)


def test_schemas_use_only_checked_keywords():
    # core._check implements exactly these; a tool using another keyword needs the checker extended first
    for name, t in core.REGISTRY.items():
        used = set()
        _keywords(t.params, used)
        assert used <= core.SCHEMA_KEYWORDS, f"{name}: {used - core.SCHEMA_KEYWORDS}"


def test_argument_messages():
    t = core.REGISTRY["ccm_ground_reaction"]
    good = {"p0_mpa": 16.9, "a_m": 4.75, "nu": 0.22, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72}
    core._check_args(t, good)
    for bad, word in [({**good, "nu": 0.6}, "nu: 0.6 is greater than or equal to the maximum of 0.5"),
                      ({**good, "method": "x"}, "method: 'x' is not one of"),
                      ({**good, "extra": 1}, "Additional properties are not allowed"),
                      ({k: v for k, v in good.items() if k != "a_m"}, "'a_m' is a required property"),
                      ({**good, "a_m": "4.75"}, "a_m: '4.75' is not of type 'number'")]:
        with pytest.raises(core.ToolError, match=re.escape(word)):
            core._check_args(t, bad)


def test_an_integer_valued_float_is_an_integer():
    # JSON's 5.0 is the integer 5 (jsonschema agrees); the tool gets an int, so range() and list repetition work
    args = {"segment_angle_deg": 67.5, "n_segments": 5, "key_centres_deg": [0, 67.5]}
    assert core.call("ring_joint_stagger", {**args, "n_segments": 5.0}) == core.call("ring_joint_stagger", args)
    with pytest.raises(core.ToolError, match=re.escape("n_segments: 5.5 is not of type 'integer'")):
        core.call("ring_joint_stagger", {**args, "n_segments": 5.5})
    assert core._ints({"type": "array", "items": {"type": "integer"}}, [1.0, 2]) == [1, 2]
    assert type(core._ints({"type": "number"}, 3.0)) is float
    # from Python, numpy's numbers too: the tool gets a plain int
    import numpy as np
    for n in (np.float32(5.0), np.int64(5)):
        assert type(core._ints({"type": "integer"}, n)) is int
        assert core.call("ring_joint_stagger", {**args, "n_segments": n}) == core.call("ring_joint_stagger", args)


def test_unknown_tool_of_any_type():
    for name in (None, 3, ["ccm_ground_reaction"], {"a": 1}, "ccm_ground_reacton"):
        with pytest.raises(core.ToolError, match="unknown tool"):
            core.call(name, {})


def test_enum_and_unique_items_use_json_equality():
    assert core._same([1, 2.0], [1.0, 2]) and core._same({"a": [1]}, {"a": [1.0]})
    assert not core._same([True], [1]) and not core._same({"a": True}, {"a": 1}) and not core._same(1, True)
    with pytest.raises(core._SchemaError, match="non-unique"):
        core._check({"type": "array", "uniqueItems": True}, [[1, 2], [1.0, 2.0]])
    core._check({"type": "array", "uniqueItems": True}, [[1], [True]])
    with pytest.raises(core._SchemaError, match=re.escape("too short (at least 1 item)")):
        core._check({"type": "array", "minItems": 1}, [])


def _variants(t, args):
    """The task's arguments, then altered copies: each argument of the wrong type, beyond each bound, off its
    enum, each required argument left out, and an unknown argument."""
    yield args
    props = t.params.get("properties", {})
    yield {**args, "unknown_argument_x": 1}
    for k in t.params.get("required", []):
        yield {a: v for a, v in args.items() if a != k}
    for k, s in props.items():
        for bad in ("text", 1.5, True, [1.0], {"a": 1}, 7):
            yield {**args, k: bad}
        for key in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"):
            if key in s:
                yield {**args, k: s[key]}
                yield {**args, k: s[key] - 1e-9}
                yield {**args, k: s[key] + 1e-9}
        if "enum" in s:
            yield {**args, k: "not_an_option"}
        if s.get("type") == "array" and isinstance(args.get(k), list):
            yield {**args, k: []}
            yield {**args, k: args[k] * 80}
            yield {**args, k: args[k][:1] + ["text"]}


def test_argument_check_matches_jsonschema():
    # core._check replaces jsonschema at run time; on every task's arguments and on altered copies it must
    # accept and refuse exactly what jsonschema does (except null for an argument whose default is null, which
    # core accepts as "not given")
    jsonschema = pytest.importorskip("jsonschema")
    seen = 0
    for task in bench.load_tasks():
        for step in (task.scripted or []) + (task.naive or []):
            t = core.REGISTRY[step["tool"]]
            for args in _variants(t, step.get("args", {})):
                try:
                    jsonschema.validate(args, t.params)
                    ref = True
                except jsonschema.ValidationError:
                    ref = False
                try:
                    core._check_args(t, args)
                    mine = True
                except core.ToolError:
                    mine = False
                assert mine == ref, f"{t.name} {args}: core {'accepts' if mine else 'refuses'}, jsonschema not"
                seen += 1
    assert seen > 10000


def test_loading_the_tools_imports_no_heavy_library():
    # the lab's commands and the MCP server start by loading every tool; scipy, pandas and jsonschema are
    # imported only when a call needs them (geo_platform._lazy)
    code = ("import sys; from geo_platform.agent import core; core.load_all(); "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'scipy', 'pandas', 'jsonschema'}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": ROOT})
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_every_reference_plan_runs_without_pandas():
    # requirements-lab.txt leaves pandas out: a lab machine without it must still run every tool the tasks call
    code = ("import sys; sys.modules['pandas'] = None\n"            # importing pandas now raises ImportError
            "from geo_platform.agent import bench, core\n"
            "bad, n = [], 0\n"
            "for t in bench.load_tasks():\n"
            "    for s in (t.scripted or []) + (t.naive or []):\n"
            "        n += 1\n"
            "        try:\n"
            "            core.call(s['tool'], s.get('args', {}))\n"
            "        except core.ToolError:\n"
            "            pass\n"
            "        except Exception as e:\n"
            "            bad.append(f\"{t.id} {s['tool']}: {type(e).__name__}: {e}\")\n"
            "bad += [f'{m} did not load: {e}' for m, e in core.LOAD_ERRORS.items()]\n"   # a module importing pandas
            "print(n, bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": ROOT})
    n, _, bad = out.stdout.strip().partition(" ")
    assert out.returncode == 0 and int(n) > 400 and bad == "[]", out.stdout[-2000:] + out.stderr[-2000:]


def test_llm_tool_messages_stay_valid_json():
    from geo_platform.agent import llm
    full = json.loads(llm.run_tool("list_tools", {}))
    assert len(full["tools"]) == len(core.REGISTRY)          # every tool named, nothing cut off
    assert json.loads(llm.run_tool("list_tools", {"chapter": "16"}))
    assert llm.run_tool("call_tool", {"arguments": {}}).startswith("error:")
    for args in ([1], "x", None):                            # a model's slip goes back to it, not up as a crash
        assert llm.run_tool("list_tools", args).startswith("error:")
        assert llm.run_tool("describe_tool", args).startswith("error:")


def test_null_fields_of_a_task_file_read_as_empty(tmp_path, monkeypatch):
    t = json.loads((bench.TASK_DIR / "c16_analytical.json").read_text(encoding="utf-8"))["tasks"][0]
    (tmp_path / "t.json").write_text(json.dumps({"tasks": [{**t, "traps": None, "source": None}]}), encoding="utf-8")
    monkeypatch.setattr(bench, "TASK_DIR", tmp_path)
    (task,) = bench.load_tasks()
    assert (task.traps, task.source) == ([], "")


@pytest.mark.parametrize("raw, value", [
    ("−13.7", -13.7), ("–13.7", -13.7), ("1 234.5", 1234.5), ("1 234", 1234.0), ("0,29", 0.29),
    ("11,17 mm", 11.17), ("1,234", 1234.0), ("1,234.5", 1234.5), ("1,234,567", 1234567.0), ("-.5", -0.5),
    ("u = 11.17", 11.17), ("1.0E+05", 1e5), ("[0,20,40]", 2040.0),
    # a label's digit is not the number, nor a part of an abbreviation's full stop
    ("σ1 = 198.8 MPa", 198.8), ("sigma3 = -13.7", -13.7), ("us0_mm = 61.95", 61.95), ("p0 = 16.9", 16.9),
    ("approx.11.17", 11.17), ("ca.0.29", 0.29), ("约12.7", 12.7),
    # a decimal comma after a lone 0, a minus with a space after it, powers of ten
    ("0,089", 0.089), ("-0,250", -0.25), ("10,089", 10089.0), ("− 13.7", -13.7), ("sigma = - 13.7", -13.7),
    ("fos – 2.78", 2.78), ("1 × 10^5", 1e5), ("1×10⁵", 1e5), ("1.2×10⁻³", 1.2e-3), ("10^5", 1e5)])
def test_numbers_as_people_write_them(raw, value):
    assert bench._num(raw) == pytest.approx(value)


@pytest.mark.parametrize("raw", ["GC3", "e5", "x12.5"])
def test_a_label_is_not_read_as_a_number(raw):
    assert bench._num(raw) is None


def test_a_query_that_is_not_text_costs_the_model_a_turn():
    from geo_platform.agent import llm
    for q in (5, ["plastic", "radius"]):
        out = llm.run_tool("list_tools", {"query": q})
        assert isinstance(out, str) and (out.startswith("error:") or isinstance(json.loads(out), (list, dict)))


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
