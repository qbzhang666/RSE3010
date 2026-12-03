"""Agent Lab: the book agent of *Underground Design and Construction* as a weekly RSE3010 lab.

The book agent (geo_platform/agent) follows the agentic EPB paper (TBM-X-Twin-Models/paper_agentic_15p6): a reader
chooses tools and their arguments, every number comes from a tested tool, and a bench of tasks with seeded traps
scores the reading. In the lab the student is the reader. Each week's sheet holds requests drawn from that week's
chapters; some contain a trap, some cannot be answered as asked. The student answers through the agent's tools,
and the sheet is scored by the same scorer the bench applies to language models.

    python "Agent Lab/lab.py" weeks                       the week map
    python "Agent Lab/lab.py" start 7                     copy the week 7 sheet to Agent Lab/work/ to fill in
    python "Agent Lab/lab.py" tools 7                     the tools of the week's chapters
    python "Agent Lab/lab.py" call TOOL key=value ...     run a tool (logged when GEO_AGENT_AUDIT is set)
    python "Agent Lab/lab.py" score SHEET [--audit LOG]   score a filled sheet; trace its numbers to the log
    python "Agent Lab/lab.py" review TASK [--solution]    after the lab: the literal reading, and the reference
    python "Agent Lab/lab.py" sheet 7|all [--check]       (instructor) regenerate the sheets, or check them
    python "Agent Lab/lab.py" key 7                       (instructor) the answer key, written to keys/
    python "Agent Lab/lab.py" bench 7 --agent ollama --model qwen3:8b --sheet    a local model on the week's sheet
    python "Agent Lab/lab.py" check FILE.json             (assignment) check a student-written task file

--tasks-dir DIR, given before the command, reads tasks from DIR instead of the agent's own task folder, so an
assessed sheet can use tasks that are not in the public repository. Its sheets, frozen tasks and keys are then
written under DIR too.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from geo_platform.agent import bench, core  # noqa: E402

# ---------------------------------------------------------------------------
# The week map. Edit this when the unit's schedule changes; everything else follows from it.
# Week 10 has no numbered slide set in Lecture Slides/; the sustainability and resilience lecture is placed there.
# Chapters 7, 20 and 24 are not lecture topics; they sit in the week whose method they extend.
# ---------------------------------------------------------------------------

WEEKS = {
    1: ("Engineering earth sciences and geotechnical topics", ["1", "4", "7"]),
    2: ("Stress and failure criteria for intact rock", ["8", "11"]),
    3: ("Rock mass classification: RMR, Q and GSI", ["10"]),
    4: ("Failure criteria for the rock mass", ["12", "E"]),
    5: ("Site investigation and RQD", ["5", "6"]),
    6: ("Empirical design underground", ["15", "13", "14", "24"]),
    7: ("Analytical methods: convergence-confinement", ["16", "18"]),
    8: ("Numerical modelling", ["17"]),
    9: ("Integrated design", ["21", "19", "20", "G"]),
    10: ("Sustainability, resilience and the digital twin", ["3", "2", "27"]),
    11: ("Stereonets and kinematic analysis", ["9", "C"]),
    12: ("Construction methods underground", ["22", "23", "25", "26", "28"]),
}

# Tasks per sheet, by set. The order of a sheet is shuffled with a fixed seed, so the set is not given away by
# position, and the same week always gives the same sheet.
SHEET = {"basic": 2, "trap": 3, "hard": 2, "judgement": 2}

APPENDICES = {"A": "Companion application", "B": "Glossary", "C": "Stereographic nets",
              "D": "Closed-form solutions", "E": "Material constants", "F": "Calculation sequences",
              "G": "Codes and standards"}
BOOK_CHAPTERS = ROOT / "Underground Design and Construction Book" / "chapters"

SHEETS = HERE / "sheets"
FROZEN = SHEETS / "tasks"      # the tasks of each sheet as generated, in the agent's task-file format
WORK = HERE / "work"
KEYS = HERE / "keys"
TASK_FIELDS = ("id", "chapter", "set", "source", "phrasings", "report", "expected", "traps", "scripted", "naive",
               "answer", "naive_answer")

ANSWER_BLOCK = re.compile(r"```json answer (\S+)[ \t]*\r?\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def chapter_titles() -> dict[str, str]:
    out = {k: f"Appendix {k}, {v}" for k, v in APPENDICES.items()}
    for f in sorted(BOOK_CHAPTERS.glob("c[0-9][0-9]-*.tex")):
        n = str(int(f.name[1:3]))
        m = re.search(r"\\chapter(?:\[[^\]]*\])?\{([^}]*)\}", f.read_text(encoding="utf-8", errors="replace"))
        out[n] = f"Chapter {n}, " + (m.group(1).replace("--", "\u2013") if m else "")
    return out


def week_of(chapter: str) -> int | None:
    return next((w for w, (_, chs) in WEEKS.items() if chapter in chs), None)


def select(week: int, tasks: list[bench.Task]) -> list[bench.Task]:
    """The sheet of a week: SHEET tasks per set, taken in turn from the week's chapters, then shuffled. A task whose
    reference plan does not reproduce its own answer with the current tools is skipped, so no sheet is frozen on a
    task the agent is part-way through changing."""
    chs = WEEKS[week][1]
    picked = []
    for s, n in SHEET.items():
        pool = {c: [t for t in tasks if t.set == s and t.chapter == c] for c in chs}
        got = 0
        while got < n and any(pool.values()):
            for c in chs:
                if got < n and pool[c]:
                    t = pool[c].pop(0)
                    if bench.score(t, bench.scripted_agent(t, 0))[0]:
                        picked.append(t)
                        got += 1
    random.Random(f"rse3010-week-{week}").shuffle(picked)
    return picked


def shown(path: Path) -> Path:
    """A path relative to the RSE3010 folder where it lies inside it, otherwise as it is."""
    try:
        return path.resolve().relative_to(ROOT)
    except ValueError:
        return path


def compact(x, width: int = 110) -> str:
    s = json.dumps(x, ensure_ascii=False, default=str)
    return s if len(s) <= width else s[: width - 3] + "..."


def parse_value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def number(v):
    """A reported value as a float: numbers, and numbers written as text ("41.7 mm"). Booleans are not numbers."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", v.replace(",", ""))
        return float(m.group()) if m else None
    return None


def decimals(v) -> int:
    s = v if isinstance(v, str) else repr(v)
    m = re.search(r"\d+\.(\d+)(?![\d.]*[eE])", s)
    return len(m.group(1)) if m else 0


def leaves(v, acc: list[float]) -> None:
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        acc.append(float(v))
    elif isinstance(v, dict):
        for x in v.values():
            leaves(x, acc)
    elif isinstance(v, list):
        for x in v:
            leaves(x, acc)


SCALES = (1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e6, 1e9)


def traced(v, raw, pool: list[float]) -> bool:
    """True if v is a tool value, or a power-of-ten unit change of one, rounded to the precision it is written in."""
    half_ulp = 0.5 * 10.0 ** -decimals(raw)
    for x in pool:
        for s in SCALES:
            y = x * s
            if abs(v - y) <= max(0.005 * abs(y), half_ulp) + 1e-12:
                return True
    return False


def audit_pool(path: Path) -> tuple[list[float], int, int]:
    """Re-run every successful call in an audit log (the tools are deterministic) and collect the numbers."""
    pool, calls, failed = [], 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not rec.get("ok"):
            continue
        calls += 1
        try:
            out = core.call(rec["tool"], rec.get("args") or {})
        except core.ToolError:
            failed += 1
            continue
        leaves(out, pool)
        leaves(rec.get("args"), pool)
    return pool, calls, failed


def load_from(folder: Path) -> list[bench.Task]:
    """bench.load_tasks over another folder of task files."""
    saved, bench.TASK_DIR = bench.TASK_DIR, folder
    try:
        return bench.load_tasks()
    finally:
        bench.TASK_DIR = saved


def frozen(week: int) -> list[bench.Task] | None:
    """The tasks of a week's sheet as they were when the sheet was generated, in sheet order."""
    f = FROZEN / f"week{week:02d}.json"
    if not f.exists():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(f, Path(tmp) / f.name)
        return load_from(Path(tmp))


def sheet_tasks(week: int) -> list[bench.Task]:
    return frozen(week) or select(week, bench.load_tasks())


def task_index() -> dict[str, bench.Task]:
    """Every task by id: the agent's, then the frozen sheet tasks, which win, so a sheet is always scored against
    the tasks it was generated from."""
    out = {t.id: t for t in bench.load_tasks()}
    if FROZEN.exists():
        out.update({t.id: t for t in load_from(FROZEN)})
    return out


def as_record(t: bench.Task) -> dict:
    rec = {"id": t.id, "chapter": t.chapter, "set": t.set, "source": t.source, "phrasings": t.phrasings,
           "report": t.report, "expected": t.expected, "traps": t.traps, "scripted": t.scripted,
           "naive": t.naive, "answer": t.answer, "naive_answer": t.naive_answer}
    return {k: rec[k] for k in TASK_FIELDS if rec[k] is not None}


def run_plan(plan: list) -> list:
    """Each call of a plan with its output or its refusal."""
    rows = []
    for step in plan:
        try:
            rows.append((step, core.call(step["tool"], step.get("args", {})), None))
        except core.ToolError as e:
            rows.append((step, None, str(e)))
            break
    return rows


# ---------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------


def sheet_text(week: int, picked: list[bench.Task], j: int = 0) -> str:
    topic, chs = WEEKS[week]
    titles = chapter_titles()
    ww = f"{week:02d}"
    lines = [
        f"# Agent lab, week {week}: {topic}",
        "",
        "Book: " + "; ".join(titles.get(c, c) for c in chs) + ".",
        "",
        "You are the agent. Each request below is one an engineer could send. Answer it as the book agent must:",
        "",
        "1. Every number you report comes from a tool call. You may convert units and copy values; you may not",
        "   compute anything else yourself.",
        "2. Read each request carefully. Some contain a trap that a literal reading falls into. Some cannot be",
        "   answered as asked: if the method does not apply or the request contradicts itself, the status is",
        "   `infeasible`; if a necessary input is missing, it is `needs_clarification`. Do not guess an input.",
        "3. Fill in the JSON block under each request: the status, the reported values (for `done`), and a one-line",
        "   note giving your reason. Leave the first line of each block as it is.",
        "",
        "Before you start, in PowerShell from the RSE3010 folder (macOS or Linux: `export GEO_AGENT_AUDIT=...`):",
        "",
        "```powershell",
        f'$env:GEO_AGENT_AUDIT = "Agent Lab\\work\\week{ww}-audit.jsonl"',
        f'python "Agent Lab\\lab.py" tools {week}',
        "```",
        "",
        "Find a tool, read its description, run it:",
        "",
        "```powershell",
        "python -m geo_platform.agent list --query \"plastic radius\"",
        "python -m geo_platform.agent describe ccm_ground_reaction",
        'python "Agent Lab\\lab.py" call ccm_ground_reaction p0_mpa=16.9 a_m=4.75 nu=0.25 em_gpa=5.5 phi_deg=32 c_mpa=1.2',
        "```",
        "",
        "Quote a list argument: `\"encountered_lengths_m=[60,90,80,70]\"`. When you finish:",
        "",
        "```powershell",
        f'python "Agent Lab\\lab.py" score "Agent Lab\\work\\week{ww}.md" --audit "Agent Lab\\work\\week{ww}-audit.jsonl"',
        "```",
        "",
    ]
    for i, t in enumerate(picked, 1):
        answer = {"status": "", "result": {k: None for k in t.report}, "note": ""}
        lines += [
            f"## Request {i}",
            "",
            "> " + t.phrasings[j % len(t.phrasings)].replace("\n", "\n> "),
            "",
            "Report (when the status is `done`):",
            "",
            *[f"- `{k}`: {v}" for k, v in t.report.items()],
            "",
            f"```json answer {t.id}",
            json.dumps(answer, indent=2, ensure_ascii=False),
            "```",
            "",
        ]
    return "\n".join(lines)


def write_sheet(week: int, j: int = 0) -> Path:
    picked = select(week, bench.load_tasks())
    FROZEN.mkdir(parents=True, exist_ok=True)
    path = SHEETS / f"week{week:02d}.md"
    path.write_text(sheet_text(week, picked, j), encoding="utf-8")
    (FROZEN / f"week{week:02d}.json").write_text(
        json.dumps({"week": week, "tasks": [as_record(t) for t in picked]}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return path


def drift(week: int) -> list[str]:
    """How the agent has moved since a week's sheet was frozen: tasks gone or changed, answers no longer reproduced."""
    tasks = frozen(week)
    if tasks is None:
        return ["no frozen sheet"]
    live = {t.id: t for t in bench.load_tasks()}
    out = []
    for t in tasks:
        lt = live.get(t.id)
        if lt is None:
            out.append(f"{t.id}: no longer in the agent's tasks")
        elif (lt.phrasings, lt.report, lt.expected) != (t.phrasings, t.report, t.expected):
            out.append(f"{t.id}: changed in the agent since the sheet was frozen")
    r = bench.run(bench.scripted_agent, tasks, k=1, name="scripted")
    out += [f"{f['id']}: the current tools no longer give the frozen answer ({'; '.join(f['why'])})"
            for f in r["failures"]]
    return out


def key_text(week: int) -> str:
    topic, chs = WEEKS[week]
    picked = sheet_tasks(week)
    lines = [f"# Answer key, agent lab week {week}: {topic}", "",
             f"Not for students. Generated from the sheet's frozen tasks (sheets/tasks/week{week:02d}.json), with the "
             "reference plans re-run on the current tools.", ""]
    for i, t in enumerate(picked, 1):
        exp = t.expected
        lines += [f"## Request {i}: `{t.id}` ({t.set}, chapter {t.chapter})", "",
                  f"Source: {t.source}", ""]
        if t.traps:
            lines += ["Traps: " + "; ".join(t.traps), ""]
        lines += [f"Expected status: `{exp['status']}`"]
        for k, spec in (exp.get("result") or {}).items():
            lines.append(f"- `{k}`: {compact(spec)}")
        lines += ["", "Reference plan:"]
        if not t.scripted:
            lines.append("- no tool call: the answer is the status and its reason")
        for step, out, err in run_plan(t.scripted):
            lines.append(f"- `{step['tool']}` {compact(step.get('args', {}))}")
            lines.append(f"  - {'refused: ' + err if err else compact(out)}")
        ok, why = bench.score(t, bench.naive_agent(t, 0))
        lines += ["", f"A literal reader: {'passes' if ok else 'fails, ' + why}.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_weeks(a) -> int:
    tasks = bench.load_tasks()
    core.load_all()
    titles = chapter_titles()
    per = Counter((t.chapter, t.set) for t in tasks)
    print("week  tools  basic trap hard judgement  topic and chapters")
    for w, (topic, chs) in WEEKS.items():
        tools = len(core.tools_for_chapters(chs))
        counts = [sum(per[(c, s)] for c in chs) for s in bench.SETS]
        print(f"{w:>4}  {tools:>5}  {counts[0]:>5} {counts[1]:>4} {counts[2]:>4} {counts[3]:>9}  {topic}")
        print(" " * 37 + "; ".join(titles.get(c, c) for c in chs))
    unmapped = sorted({t.chapter for t in tasks if week_of(t.chapter) is None})
    if unmapped:
        print("\nchapters with tasks but no week: " + ", ".join(unmapped))
    return 0


def cmd_tools(a) -> int:
    for c in WEEKS[a.week][1]:
        rows = core.listing(c)
        print(f"\n{chapter_titles().get(c, c)}  ({len(rows)} tools)")
        for r in rows:
            print(f"  {r['name']:<38} {r['summary']}")
    return 0


def cmd_call(a) -> int:
    if len(a.args) == 1 and a.args[0].lstrip().startswith("{"):
        args = json.loads(a.args[0])
    else:
        args = {}
        for kv in a.args:
            if "=" not in kv:
                print(json.dumps({"error": f"'{kv}' is not key=value"}))
                return 1
            k, v = kv.split("=", 1)
            args[k.strip()] = parse_value(v.strip())
    try:
        print(json.dumps(core.call(a.tool, args), indent=1, ensure_ascii=False))
    except core.ToolError as e:
        print(json.dumps({"error": str(e)}, indent=1, ensure_ascii=False))
        return 1
    return 0


def cmd_start(a) -> int:
    ww = f"{a.week:02d}"
    WORK.mkdir(exist_ok=True)
    dst = WORK / f"week{ww}.md"
    if dst.exists():
        print(f"{dst} already exists; it was left as it is")
    else:
        src = SHEETS / f"week{ww}.md"
        if not src.exists():
            src = write_sheet(a.week)
        shutil.copyfile(src, dst)
        print(f"wrote {dst}")
    print("\nNext, in PowerShell from the RSE3010 folder:\n"
          f'  $env:GEO_AGENT_AUDIT = "Agent Lab\\work\\week{ww}-audit.jsonl"\n'
          f'  python "Agent Lab\\lab.py" tools {a.week}\n'
          f"Open {shown(dst)} and answer each request in its JSON block.")
    return 0


def cmd_sheet(a) -> int:
    weeks = list(WEEKS) if a.week == "all" else [int(a.week)]
    if a.check:
        bad = 0
        for w in weeks:
            d = drift(w)
            bad += bool(d)
            print(f"week {w:>2}: " + ("frozen sheet still matches the agent" if not d else f"{len(d)} to look at"))
            for line in d:
                print(f"    {line}")
        if bad:
            print("\nRegenerate a week with  sheet N  to pick up the agent's changes, or keep the frozen sheet: it "
                  "is still scored against the tasks it was generated from.")
        return 1 if bad else 0
    for w in weeks:
        print(f"wrote {shown(write_sheet(w, a.phrasing))}")
    return 0


def cmd_key(a) -> int:
    KEYS.mkdir(exist_ok=True)
    path = Path(a.out) if a.out else KEYS / f"week{a.week:02d}-key.md"
    path.write_text(key_text(a.week), encoding="utf-8")
    print(f"wrote {shown(path)}")
    return 0


def cmd_score(a) -> int:
    sheet = Path(a.sheet)
    answers = {}
    for m in ANSWER_BLOCK.finditer(sheet.read_text(encoding="utf-8")):
        try:
            answers[m.group(1)] = json.loads(m.group(2))
        except ValueError as e:
            answers[m.group(1)] = {"_invalid": str(e)}
    if not answers:
        print(f"no answer blocks in {sheet}")
        return 1
    tasks = task_index()
    rows, mine, naive = [], 0, 0
    for i, (tid, ans) in enumerate(answers.items(), 1):
        t = tasks.get(tid)
        if t is None:
            rows.append((i, tid, False, "unknown task id (was the first line of the block changed?)", None))
            continue
        ok, why = (False, f"invalid JSON: {ans['_invalid']}") if "_invalid" in ans else bench.score(t, ans)
        nok, _ = bench.score(t, bench.naive_agent(t, 0))
        mine += ok
        naive += nok
        rows.append((i, tid, ok, why, nok))
    print(f"{'':3} {'request':<34} {'you':<44} literal reader")
    for i, tid, ok, why, nok in rows:
        you = "correct" if ok else why
        print(f"{i:>3} {tid:<34} {you[:44]:<44} {'-' if nok is None else ('correct' if nok else 'wrong')}")
    n = len(rows)
    print(f"\nYou: {mine} of {n}.  A literal reader of the same requests: {naive} of {n}.")
    if a.audit:
        log = Path(a.audit)
        if not log.exists():
            print(f"\nno audit log at {log}: set GEO_AGENT_AUDIT before calling the tools")
            return 0
        pool, calls, failed = audit_pool(log)
        reported, untraced = 0, []
        for tid, ans in answers.items():
            if not isinstance(ans, dict) or ans.get("status") != "done":
                continue
            for k, raw in (ans.get("result") or {}).items():
                v = number(raw)
                if v is None:
                    continue
                reported += 1
                if not traced(v, raw, pool):
                    untraced.append(f"{tid} {k} = {raw}")
        print(f"\nAudit log: {calls} tool calls" + (f" ({failed} no longer run)" if failed else "") +
              f". Reported numbers traced to a call: {reported - len(untraced)} of {reported}.")
        for u in untraced:
            print(f"  not traced: {u}")
    return 0


def cmd_review(a) -> int:
    t = task_index().get(a.task)
    if t is None:
        print(f"unknown task {a.task}")
        return 1
    print(f"{t.id}  (chapter {t.chapter})\n\n" + "\n".join(f"> {p}" for p in t.phrasings[:1]) + "\n")
    if t.naive is None:
        print("A literal reading follows the reference plan here: this request has no trap.")
    else:
        print("A literal reader made these calls:")
        for step, out, err in run_plan(t.naive):
            print(f"  {step['tool']} {compact(step.get('args', {}), 200)}")
            print(f"    -> {'refused: ' + err if err else compact(out, 200)}")
        ans = bench.naive_agent(t, 0)
        ok, why = bench.score(t, ans)
        print(f"and answered {compact(ans, 200)}\nwhich is {'correct' if ok else 'wrong: ' + why}.")
    if a.solution:
        print(f"\nExpected: {compact(t.expected, 300)}\nSource: {t.source}")
        if t.traps:
            print("Traps: " + "; ".join(t.traps))
        print("Reference plan:" + ("" if t.scripted else " no tool call; the answer is the status and its reason"))
        for step, out, err in run_plan(t.scripted):
            print(f"  {step['tool']} {compact(step.get('args', {}), 200)}")
            print(f"    -> {'refused: ' + err if err else compact(out, 200)}")
    return 0


def server_facts(base_url: str, model: str) -> dict:
    """Ollama's version, and the model's quantisation and context, for the run record (best effort)."""
    root = re.sub(r"/v1(/chat/completions)?/?$", "", base_url.rstrip("/"))
    facts = {}
    try:
        with urllib.request.urlopen(root + "/api/version", timeout=5) as r:
            facts["server_version"] = json.loads(r.read()).get("version")
        req = urllib.request.Request(root + "/api/show", data=json.dumps({"model": model}).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            show = json.loads(r.read())
        det = show.get("details") or {}
        num_ctx = re.search(r"^\s*num_ctx\s+(\d+)", show.get("parameters") or "", re.M)
        facts.update(parameter_size=det.get("parameter_size"), quantisation=det.get("quantization_level"),
                     base_model=det.get("parent_model") or None,
                     num_ctx=int(num_ctx.group(1)) if num_ctx else None,
                     model_context=next((v for k, v in (show.get("model_info") or {}).items()
                                         if k.endswith("context_length")), None))
    except (OSError, ValueError):
        pass
    return facts


def cmd_bench(a) -> int:
    week = a.week
    sets = [s.strip() for s in a.set.split(",")] if a.set else None
    if a.sheet:
        tasks = [t for t in sheet_tasks(week) if not sets or t.set in sets]
    else:
        tasks = bench.load_tasks(sets, WEEKS[week][1])
    meta = {"week": week, "tasks": "sheet" if a.sheet else "chapters", "k": a.k}
    if a.agent == "scripted":
        agent, name = bench.scripted_agent, "scripted"
    elif a.agent == "naive":
        agent, name = bench.naive_agent, "naive"
    elif a.agent in ("openai", "ollama"):
        from geo_platform.agent.llm import OpenAIAgent
        if not a.model:
            print("--model is required, for example --model qwen3:8b")
            return 2
        # a local model is offered list, describe and call (about 700 tokens) unless asked otherwise; the
        # chapter toolset puts some 32k tokens of schemas in front of the first question
        toolset = a.toolset or "search"
        agent = OpenAIAgent(a.model, a.base_url, toolset=toolset)
        name = agent.name
        meta.update(model=a.model, toolset=toolset, base_url=agent.url.removesuffix("/chat/completions"),
                    **server_facts(agent.url, a.model))
    elif a.agent == "anthropic":
        from geo_platform.agent.llm import AnthropicAgent
        toolset = a.toolset or "chapter"
        agent = AnthropicAgent(a.model, toolset)
        name = agent.name
        meta.update(model=agent.model, toolset=toolset)
    else:
        print(f"unknown agent {a.agent}: scripted, naive, ollama (or openai) or anthropic")
        return 2
    meta.update(python=platform.python_version(), machine=platform.machine(), system=platform.platform())

    total, count = len(tasks) * a.k, [0]

    def traced_agent(task, j):
        count[0] += 1
        t0 = time.time()
        try:
            ans = agent(task, j)
        except Exception as e:                      # bench.run records it as a failed trial
            print(f"[{count[0]}/{total}] {task.id} trial {j + 1}: error, {type(e).__name__}: {e}", flush=True)
            raise
        ok, why = bench.score(task, ans)
        print(f"[{count[0]}/{total}] {task.id} trial {j + 1}: {'correct' if ok else why[:70]} "
              f"({time.time() - t0:.0f} s)", flush=True)
        return ans

    print(f"{name}: {len(tasks)} tasks x {a.k} trials, week {week} ({meta['tasks']})", flush=True)
    t0 = time.time()
    r = bench.run(traced_agent if a.agent not in ("scripted", "naive") else agent, tasks, a.k, name)
    meta["minutes"] = round((time.time() - t0) / 60, 1)
    out = a.out
    if out is None and a.agent not in ("scripted", "naive"):
        tag = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{meta.get('model', name)}-{meta.get('toolset', '')}")
        out = HERE / "runs" / f"week{week:02d}-{meta['tasks']}-{tag}-k{a.k}-{time.strftime('%Y%m%d-%H%M')}.json"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"run": time.strftime("%Y-%m-%d %H:%M"), "meta": meta, **r}, indent=1,
                                        default=str, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"meta": meta, "overall": r["overall"], "by_set": r["by_set"],
                      "failures": r["failures"]}, indent=1, ensure_ascii=False, default=str))
    if out:
        print(f"\nwrote {shown(Path(out))}")
    return 0


def cmd_check(a) -> int:
    path = Path(a.file)
    problems = bench.validate_task_file(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    own = {t.id for t in bench.load_tasks()}
    dups = [t.get("id") for t in data.get("tasks", []) if t.get("id") in own]
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(path, Path(tmp) / path.name)
        saved, bench.TASK_DIR = bench.TASK_DIR, Path(tmp)
        try:
            tasks = bench.load_tasks()
        finally:
            bench.TASK_DIR = saved
    scripted = bench.run(bench.scripted_agent, tasks, k=1, name="scripted")
    naive = bench.run(bench.naive_agent, [t for t in tasks if t.set in ("trap", "hard")], k=1, name="naive")
    naive_pass = [r["id"] for r in naive["per_task"] if r["pass_k"]]
    sets = Counter(t.set for t in tasks)
    no_source = [t.id for t in tasks if len(t.source.strip()) < 10]
    print(f"{path.name}: {len(tasks)} tasks, " + ", ".join(f"{sets[s]} {s}" for s in bench.SETS))
    checks = [("task file is well formed", not problems, problems),
              ("no id already used by the book's tasks", not dups, dups),
              ("the reference plan solves every task", not scripted["failures"], scripted["failures"]),
              ("a literal reader fails every trap and hard task", not naive_pass, naive_pass),
              ("every task cites where the book prints its answer", not no_source, no_source)]
    for label, ok, detail in checks:
        print(f"  [{'x' if ok else ' '}] {label}" + ("" if ok else f": {compact(detail, 300)}"))
    print("The marker still reads each source against the book and each trap for whether it is one an "
          "engineer could fall into.")
    return 0 if all(ok for _, ok, _ in checks) else 1


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(prog='python "Agent Lab/lab.py"', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks-dir", help="read tasks from this folder (held-out tasks for an assessed sheet)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("weeks")
    p = sub.add_parser("tools"); p.add_argument("week", type=int, choices=list(WEEKS))
    p = sub.add_parser("call"); p.add_argument("tool"); p.add_argument("args", nargs="*")
    p = sub.add_parser("start"); p.add_argument("week", type=int, choices=list(WEEKS))
    p = sub.add_parser("sheet"); p.add_argument("week", help="a week number, or all")
    p.add_argument("--phrasing", type=int, default=0, help="which of the three phrasings to use (0, 1, 2)")
    p.add_argument("--check", action="store_true",
                   help="do not write: report how the agent has moved since the sheets were frozen")
    p = sub.add_parser("key"); p.add_argument("week", type=int, choices=list(WEEKS)); p.add_argument("--out")
    p = sub.add_parser("score"); p.add_argument("sheet"); p.add_argument("--audit")
    p = sub.add_parser("review"); p.add_argument("task"); p.add_argument("--solution", action="store_true")
    p = sub.add_parser("bench"); p.add_argument("week", type=int, choices=list(WEEKS))
    p.add_argument("--agent", default="naive", help="scripted, naive, ollama (same as openai) or anthropic")
    p.add_argument("--k", type=int, default=3); p.add_argument("--model"); p.add_argument("--base-url")
    p.add_argument("--toolset", choices=["search", "chapter", "all"],
                   help="tools offered to a model; default search for ollama, chapter for anthropic")
    p.add_argument("--sheet", action="store_true", help="only the nine requests of the week's sheet")
    p.add_argument("--set"); p.add_argument("--out")
    p = sub.add_parser("check"); p.add_argument("file")
    a = ap.parse_args(argv)

    try:
        import jsonschema  # noqa: F401
    except ImportError:
        print("warning: jsonschema is not installed, so the tools check only that the required arguments are "
              "present. Install it: python -m pip install jsonschema", file=sys.stderr)
    if a.tasks_dir:
        # held-out tasks: their sheets, frozen tasks and keys stay in the private folder, never in the repository
        global SHEETS, FROZEN, KEYS
        private = Path(a.tasks_dir).resolve()
        bench.TASK_DIR = private
        SHEETS, FROZEN, KEYS = private / "sheets", private / "sheets" / "tasks", private / "keys"
    if a.cmd in ("score", "review", "key", "check"):
        os.environ.pop("GEO_AGENT_AUDIT", None)   # re-running reference and logged calls must not log them again
    return {"weeks": cmd_weeks, "tools": cmd_tools, "call": cmd_call, "start": cmd_start, "sheet": cmd_sheet,
            "key": cmd_key, "score": cmd_score, "review": cmd_review, "bench": cmd_bench,
            "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
