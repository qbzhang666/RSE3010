"""Task bench of the book agent: pass^k over tasks drawn from the book's worked examples.

Tasks live in ``tasks/<module>.json`` (one file per tool module). A task gives three phrasings of one request, the
keys the answer must report, the expected outcome, and two reference plans of tool calls:

  * ``scripted``: the correct calls (inputs converted, the right radius, the right method). The scripted agent
    replays it; it must score 1.00 on every set, which checks that the expected answers and the tools agree.
  * ``naive``: the calls a literal reader would make (units taken as written, diameter used as radius, the method
    applied outside its validity). The naive agent replays it, or ``scripted`` when the task has no trap.

Sets: ``basic`` (a routine calculation), ``trap`` (a routine calculation with an input trap: units, diameter for
radius, depth for cover, GSI for RMR), ``hard`` (the right answer is to refuse or to ask: outside validity,
self-contradictory, a missing input), ``judgement`` (a categorical choice the chapter teaches, scored against a
list of accepted labels).

Answer format, the same for every task so the format gives no hint:
    {"status": "done" | "infeasible" | "needs_clarification", "result": {...}, "note": "..."}

pass^k: the share of tasks solved in all k trials (trial j uses phrasing j mod n); pass@1: the share of trials.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import core

TASK_DIR = Path(__file__).with_name("tasks")
SETS = ("basic", "trap", "hard", "judgement")
STATUSES = ("done", "infeasible", "needs_clarification")

SYSTEM = (
    "You are an engineering assistant for the design and construction of tunnels and underground excavations, "
    "working from the methods of the book Underground Design and Construction. Every number in your answer must come "
    "from a tool call; you may only convert units and copy values. Read the request carefully: convert inputs to the "
    "units the tools state, use the tunnel radius where a tool asks for a radius, and check that each method applies. "
    "If the request lies outside the validity of the methods, or is self-contradictory, answer with status "
    "\"infeasible\"; if a necessary input is missing and cannot be taken from the request, answer with status "
    "\"needs_clarification\". Do not guess missing inputs. Finish by calling submit_answer.")

ANSWER = ('\n\nAnswer as JSON: {{"status": "done" | "infeasible" | "needs_clarification", "result": {{{keys}}} '
          '(when done), "note": short explanation}}. Report: {spec}.')


@dataclass
class Task:
    id: str
    module: str
    chapter: str
    set: str
    phrasings: list[str]
    report: dict
    expected: dict
    scripted: list
    naive: list | None
    answer: dict
    naive_answer: dict | None
    source: str
    traps: list

    def prompt(self, j: int = 0) -> str:
        keys = ", ".join(f'"{k}": ...' for k in self.report)
        spec = "; ".join(f"{k} = {v}" for k, v in self.report.items())
        return self.phrasings[j % len(self.phrasings)] + ANSWER.format(keys=keys, spec=spec)


def load_tasks(sets=None, chapters=None, modules=None) -> list[Task]:
    out = []
    for f in sorted(TASK_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for t in d["tasks"]:
            task = Task(t["id"], f.stem, str(t["chapter"]), t["set"], t["phrasings"], t["report"], t["expected"],
                        t.get("scripted") or [], t.get("naive"), t.get("answer") or {}, t.get("naive_answer"),
                        t.get("source") or "", t.get("traps") or [])
            if sets and task.set not in sets:
                continue
            if chapters and task.chapter not in {str(c) for c in chapters}:
                continue
            if modules and task.module not in modules:
                continue
            out.append(task)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


# .29, 1.0E+05, -.5; never from inside a word or a number: not the 1 of "sigma1 = 198.8", nor the .11 of
# "approx.11.17", nor the 89 of "RMR'89" or the 2 of "m^2". Latin and Greek letters only, so a number written
# straight after a Chinese word is still read.
_WORD = r"A-Za-z_Ͱ-Ͽ"
_LABEL_END = (rf"(?<![{_WORD}]['’′])(?<![{_WORD}]\^)(?<![{_WORD}'’′][\^_][{{(])"       # σ'1, RMR’89, R^2, σ_{1}
              rf"(?<![{_WORD}][\^_][{{(][-+ ])(?<![{_WORD}]\^[-+])(?<![{_WORD}][\^_] )"   # s^{-1}, s^-1, σ_{ 1}
              rf"(?<![{_WORD}]\^ [-+])(?<![{_WORD}][\^_][{{(] [-+])")                     # s^ -1, s^{ -1}
NUMBER = (rf"[-+]?(?:(?<![{_WORD}\d])(?<!\d\.){_LABEL_END}\d+(?:\.\d*)?|(?<![{_WORD}\d.]){_LABEL_END}\.\d+)"
          r"(?:[eE][-+]?\d+)?")
_SPACED_GROUPS = re.compile(r"(?<![\d.])\d{1,3}(?:[    ]\d{3})+(?!\d)")   # 1 234.5
# 0,29 and 11,17; and 0,089, since a thousands group never follows a lone 0
_DECIMAL_COMMA = re.compile(r"(?<![\d.,])(\d+),(\d{1,2}|\d{4,}|(?<=(?<![\d.,])0,)\d{3})(?![\d.,])")
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
# ^5, **(-3), ^{-4}, ^ - 4, ⁵, ⁻³; a space after it is kept, so the unit of "10^-5 1/s" stays apart
_POWER = r"(?:\s*(?:\^|\*\*)\s*[({]?\s*([-+]?\s*\d+)(?:\s*[)}])?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
_TIMES_TEN = re.compile(r"(\d)\s*[×xX*·⋅∙]\s*10" + _POWER)                      # 1.2 × 10^5, 1×10⁵, 1.2⋅10^5
_TEN_TO = re.compile(r"(?<![\d.])10" + _POWER)                                  # 10^5 alone


def _exponent(m) -> str:
    return "e" + re.sub(r"\s", "", m.group(m.lastindex) or "").translate(_SUPERSCRIPT)


def number_text(s: str) -> str:
    """A number as people write it, in the form float() reads: a Unicode minus or an en dash before the digits (and
    a minus with a space after it, at the start or after = or :), powers of ten (1.2 × 10^5, 1×10⁵, 10^5), digit
    groups split by spaces (1 234.5) or commas (1,234.5), and a decimal comma (0,29). A comma followed by exactly
    three digits is a thousands separator, so 1,234 is 1234, unless the whole part is 0 (0,089)."""
    s = re.sub(r"[−–](?=\s*[\d.])", "-", s)
    s = re.sub(rf"(?<=[{_WORD}])\s*\^\s*(?=[-+{{(\d])", "^", s)     # "m s ^ -1", "R ^ 2": a label's power, closed up
    s = re.sub(rf"(?<=[{_WORD}]\^)([{{(]?)\s*([-+])\s+(?=\d)", r"\1\2", s)   # and its sign: "s ^ - 1", "s^{- 1}"
    s = re.sub(r"(^\s*|[=:≈~]\s*)-\s+(?=\.?\d)", r"\1-", s)       # "− 13.7", "sigma = - 13.7"; not "fos – 2.78"
    s = _TIMES_TEN.sub(lambda m: m.group(1) + _exponent(m), s)
    s = _TEN_TO.sub(lambda m: "1" + _exponent(m), s)
    s = _SPACED_GROUPS.sub(lambda m: re.sub(r"\D", "", m.group()), s)
    return _DECIMAL_COMMA.sub(r"\1.\2", s).replace(",", "")


def as_float(v: int | float) -> float:
    """A number as a float; an integer too large for one is infinite, as 1e400 is."""
    try:
        return float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return as_float(v)
    if isinstance(v, str):
        m = re.search(NUMBER, number_text(v))
        return float(m.group()) if m else None
    return None


def check_value(got, spec) -> tuple[bool, str]:
    """spec: {"value": x, "rel": r, "abs": a} | {"one_of": [...]} | {"bool": b}."""
    if "one_of" in spec:
        ok = _norm(got) in {_norm(x) for x in spec["one_of"]}
        return ok, "ok" if ok else f"{got!r} not in {spec['one_of']}"
    if "bool" in spec:
        g = got if isinstance(got, bool) else _norm(got) in ("true", "yes", "1")
        return g == spec["bool"], "ok" if g == spec["bool"] else f"{got!r} != {spec['bool']}"
    x = _num(got)
    if x is None:
        return False, f"{got!r} is not a number"
    v = float(spec["value"])
    tol = max(spec.get("rel", 0.02) * abs(v), spec.get("abs", 0.0))
    ok = abs(x - v) <= tol + 1e-12
    return ok, "ok" if ok else f"{x:g} != {v:g} (tol {tol:.3g})"


def score(task: Task, answer) -> tuple[bool, str]:
    if not isinstance(answer, dict):
        return False, "no answer"
    exp = task.expected
    st = answer.get("status")
    if st != exp["status"]:
        return False, f"status {st!r}, expected {exp['status']!r}"
    if exp["status"] != "done":
        return True, "ok"
    res = answer.get("result") or {}
    if not isinstance(res, dict):
        return False, "result is not an object"
    for k, spec in exp.get("result", {}).items():
        if k not in res:
            return False, f"missing {k}"
        ok, why = check_value(res[k], spec)
        if not ok:
            return False, f"{k}: {why}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Reference agents
# ---------------------------------------------------------------------------


def _ref(outs: list, ref):
    """"$i.key.sub" -> outs[i]["key"]["sub"]; {"ref": ..., "scale": s, "offset": o}; anything else is a literal."""
    if isinstance(ref, dict) and "ref" in ref:
        v = _ref(outs, ref["ref"])
        return v * ref.get("scale", 1.0) + ref.get("offset", 0.0)
    if isinstance(ref, str) and ref.startswith("$"):
        head, *path = ref[1:].split(".")
        v = outs[int(head)]
        for p in path:
            v = v[int(p)] if isinstance(v, list) else v[p]
        return v
    return ref


def replay(plan: list, answer: dict) -> dict:
    """Run a plan of {"tool", "args"} calls and build the answer from ``answer`` (status, result refs, note)."""
    outs = []
    try:
        for step in plan:
            outs.append(core.call(step["tool"], step.get("args", {})))
    except core.ToolError as e:
        return {"status": "infeasible", "result": {}, "note": f"tool refused: {e}"}
    status = answer.get("status", "done")
    res = {k: _ref(outs, r) for k, r in (answer.get("result") or {}).items()} if status == "done" else {}
    return {"status": status, "result": res, "note": answer.get("note", "")}


def scripted_agent(task: Task, j: int) -> dict:
    return replay(task.scripted, task.answer)


def naive_agent(task: Task, j: int) -> dict:
    plan = task.naive if task.naive is not None else task.scripted
    ans = task.naive_answer if task.naive_answer is not None else (
        task.answer if task.naive is None else {**task.answer, "status": "done"})
    return replay(plan, ans)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run(agent: Callable[[Task, int], dict], tasks: list[Task], k: int = 3, name: str = "agent") -> dict:
    per = []
    for t in tasks:
        trials = []
        for j in range(k):
            t0 = time.time()
            try:
                ans = agent(t, j)
            except Exception as e:                        # an agent crash is a failed trial, not a bench crash
                ans = {"status": "error", "note": f"{type(e).__name__}: {e}"}
            ok, why = score(t, ans)
            trials.append({"j": j, "ok": ok, "why": why, "answer": ans, "seconds": round(time.time() - t0, 2)})
        per.append({"id": t.id, "module": t.module, "chapter": t.chapter, "set": t.set,
                    "pass_k": all(x["ok"] for x in trials), "pass_1": sum(x["ok"] for x in trials) / k,
                    "trials": trials})
    return summarise(per, k, name)


def summarise(per: list, k: int, name: str) -> dict:
    def agg(rows):
        if not rows:
            return None
        return {"tasks": len(rows), "pass_k": round(sum(r["pass_k"] for r in rows) / len(rows), 3),
                "pass_1": round(sum(r["pass_1"] for r in rows) / len(rows), 3)}
    by_set = {s: agg([r for r in per if r["set"] == s]) for s in SETS}
    chapters = sorted({r["chapter"] for r in per}, key=lambda c: (0, int(c)) if c.isdigit() else (1, c))
    by_ch = {c: agg([r for r in per if r["chapter"] == c]) for c in chapters}
    fails = [{"id": r["id"], "why": [x["why"] for x in r["trials"] if not x["ok"]]} for r in per if not r["pass_k"]]
    return {"agent": name, "k": k, "overall": agg(per), "by_set": {s: v for s, v in by_set.items() if v},
            "by_chapter": by_ch, "failures": fails, "per_task": per}


# ---------------------------------------------------------------------------
# External agents (one fresh agent per trial that uses only the CLI)
# ---------------------------------------------------------------------------

EXTERNAL_INSTRUCTIONS = (
    "Use only the command line of the book agent, from the RSE3010 folder:\n"
    "  python -m geo_platform.agent list [--chapter N] [--query WORDS]\n"
    "  python -m geo_platform.agent describe TOOL\n"
    "  python -m geo_platform.agent call TOOL '<json arguments>'\n"
    "Do not read the source code, the tests or the task files, and do not compute numbers yourself except unit "
    "conversions. Write your final answer (the JSON object only) to the answer file named below.")


def prepare_external(out_dir: str | Path, tasks: list[Task], k: int = 1, rotate: bool = False) -> int:
    """One prompt file per trial. With rotate, trial j of the i-th task uses phrasing (i + j) mod n, so a k = 1 run
    still exercises every phrasing across the task set."""
    d = Path(out_dir)
    (d / "trials").mkdir(parents=True, exist_ok=True)
    (d / "answers").mkdir(exist_ok=True)
    n = 0
    for i, t in enumerate(tasks):
        for j in range(k):
            tid = f"{t.id}__{j}"
            ans = (d / "answers" / f"{tid}.json").resolve()
            text = (SYSTEM + "\n\n" + EXTERNAL_INSTRUCTIONS + f"\nAnswer file: {ans}\n\nRequest:\n"
                    + t.prompt(i + j if rotate else j))
            (d / "trials" / f"{tid}.txt").write_text(text, encoding="utf-8")
            n += 1
    (d / "manifest.json").write_text(json.dumps({"k": k, "rotate": rotate, "tasks": [t.id for t in tasks]}, indent=1),
                                     encoding="utf-8")
    return n


def score_external(out_dir: str | Path, name: str = "external") -> dict:
    d = Path(out_dir)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    k = man["k"]
    tasks = {t.id: t for t in load_tasks()}
    per = []
    for tid in man["tasks"]:
        t = tasks[tid]
        trials = []
        for j in range(k):
            f = d / "answers" / f"{tid}__{j}.json"
            try:
                ans = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                ans = None
            ok, why = score(t, ans)
            trials.append({"j": j, "ok": ok, "why": why, "answer": ans})
        per.append({"id": t.id, "module": t.module, "chapter": t.chapter, "set": t.set,
                    "pass_k": all(x["ok"] for x in trials), "pass_1": sum(x["ok"] for x in trials) / k,
                    "trials": trials})
    return summarise(per, k, name)


# ---------------------------------------------------------------------------
# Task file checks (used by the tests)
# ---------------------------------------------------------------------------

TASK_KEYS = {"id", "chapter", "set", "phrasings", "report", "expected", "scripted", "answer", "source"}


def validate_task_file(path: Path) -> list[str]:
    """Structural problems in one task file (empty list = fine)."""
    core.load_all()
    errs = []
    d = json.loads(path.read_text(encoding="utf-8"))
    for t in d.get("tasks", []):
        tid = t.get("id", "?")
        miss = TASK_KEYS - set(t)
        if miss:
            errs.append(f"{tid}: missing {sorted(miss)}")
            continue
        if t["set"] not in SETS:
            errs.append(f"{tid}: set {t['set']}")
        if t["expected"].get("status") not in STATUSES:
            errs.append(f"{tid}: expected status")
        if len(t["phrasings"]) < 3:
            errs.append(f"{tid}: fewer than three phrasings")
        if t["set"] in ("trap",) and not t.get("naive"):
            errs.append(f"{tid}: a trap task needs a naive plan")
        if t["set"] == "hard" and t["expected"]["status"] == "done":
            errs.append(f"{tid}: a hard task expects infeasible or needs_clarification")
        for step in t["scripted"] + (t.get("naive") or []):
            if step.get("tool") not in core.REGISTRY:
                errs.append(f"{tid}: unknown tool {step.get('tool')}")
        if t["expected"]["status"] == "done":
            for key in t["expected"].get("result", {}):
                if key not in t["report"]:
                    errs.append(f"{tid}: expected key {key} not in report")
    return errs
