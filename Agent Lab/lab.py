"""Agent Lab: the book agent of *Underground Design and Construction* as a weekly RSE3010 lab.

The book agent (geo_platform/agent) follows the agentic EPB paper (TBM-X-Twin-Models/paper_agentic_15p6): a reader
chooses tools and their arguments, every number comes from a tested tool, and a bench of tasks with seeded traps
scores the reading. In the lab the student is the reader. Each week's sheet holds requests drawn from that week's
chapters; some contain a trap, some cannot be answered as asked. The student answers through the agent's tools,
and the sheet is scored by the same scorer the bench applies to language models.

    python "Agent Lab/lab.py" weeks                       the week map
    python "Agent Lab/lab.py" start 7                     copy the week 7 sheet to Agent Lab/work/ to fill in
    python "Agent Lab/lab.py" start 7 --from FILE         an assessed sheet downloaded from Moodle
    python "Agent Lab/lab.py" tools 7                     the tools of the week's chapters
    python "Agent Lab/lab.py" call TOOL key=value ...     run a tool; logged to the sheet's audit file
    python "Agent Lab/lab.py" score SHEET [--reveal]      score a filled sheet; trace its numbers to the log
    python "Agent Lab/lab.py" review w07-r3 [--solution]  after the lab: the literal reading, and the reference
    python "Agent Lab/lab.py" sheet 7|all [--check]       (instructor) regenerate the sheets, or check them
    python "Agent Lab/lab.py" key 7                       (instructor) the answer key, written to keys/
    python "Agent Lab/lab.py" score-all DIR --csv OUT     (instructor) score a Moodle "download all submissions"
    python "Agent Lab/lab.py" bench 7 --agent ollama --model qwen3:8b --sheet    a local model on the week's sheet
    python "Agent Lab/lab.py" check FILE.json             (assignment) check a student-written task file

--tasks-dir DIR, given before the command, reads tasks from DIR instead of the agent's own task folder, so an
assessed sheet can use tasks that are not in the public repository. Its sheets, frozen tasks, keys, work and
benchmark runs are then written under DIR too.
"""

from __future__ import annotations

import argparse
import ast
import codecs
import csv
import difflib
import hashlib
import io
import itertools
import json
import math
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
from decimal import Decimal, InvalidOperation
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
# The chapter titles, so a copy of the lab without the book's sources still names the chapters. When the book's
# chapters are present their titles are read from them (the tests check the two agree).
CHAPTER_TITLES = {
    "1": "Challenges and Opportunities in Modern Practice",
    "2": "Digital Engineering and the Lifecycle Digital Twin",
    "3": "Sustainability, Carbon and Resilience",
    "4": "Engineering Geology",
    "5": "Site Investigation and Data Reliability",
    "6": "Three-Dimensional Ground Modelling",
    "7": "Groundwater and Hydrogeology",
    "8": "In-Situ Stress",
    "9": "Discontinuities and Structural Analysis",
    "10": "Rock Mass Classification",
    "11": "Stress, Strain and Intact Rock Behaviour",
    "12": "Rock Mass Strength and Design Parameters",
    "13": "Ground Behaviour and Face Stability",
    "14": "Squeezing, Swelling and High-Stress Ground",
    "15": "Empirical Design Methods",
    "16": "Analytical Methods and Ground\u2013Support Interaction",
    "17": "Numerical Modelling",
    "18": "Support and Reinforcement",
    "19": "Linings, Waterproofing and Durability",
    "20": "Seismic and Dynamic Design",
    "21": "Reliability, Optimisation and Integrated Design",
    "22": "Excavation Methods and Design Philosophies",
    "23": "Mechanised Tunnelling",
    "24": "Shafts, Caverns and Multiple Openings",
    "25": "Ground Improvement, Pre-Support and Construction Hazards",
    "26": "Ground Movement, Monitoring and the Observational Method",
    "27": "Operation and Asset Management",
    "28": "Risk, Contracts and Project Delivery",
}
BOOK_CHAPTERS = ROOT / "Underground Design and Construction Book" / "chapters"

SHEETS = HERE / "sheets"
FROZEN = SHEETS / "tasks"      # the tasks of each sheet as generated, in the agent's task-file format
WORK = HERE / "work"           # students' sheets and audit logs
KEYS = HERE / "keys"
RUNS = HERE / "runs"
CURRENT = ".current"           # in WORK: the sheet being worked on, set by start; call logs to its audit file
HELD_OUT = False               # --tasks-dir: an assessed sheet of held-out tasks
BOOK_TASK_DIR = bench.TASK_DIR  # the agent's own tasks, even under --tasks-dir
TASK_FIELDS = ("id", "chapter", "set", "source", "phrasings", "report", "expected", "traps", "scripted", "naive",
               "answer", "naive_answer")

# an answer block runs to its closing fence; one whose fence was deleted ends where the next block starts; the
# JSON may start on the label line ("```json answer w07-r3 {")
ANSWER_BLOCK = re.compile(r"```json answer ([^\s{]+)[ \t]*\r?\n?(.*?)(?:(?=```json answer )|```|\Z)", re.S)
LABEL = re.compile(r"^w(\d{2})(x?)-r(\d+)$")        # w07-r3: request 3 of week 7; w07x-r3: of an assessed sheet
SHEET_TAG = re.compile(r"<!-- agent lab sheet (w\d{2}x?) ([0-9a-f]{8}) -->")
MOODLE = re.compile(r"^(?P<name>.+?)[_ ](?P<pid>\d+)_assignsubmission_(?:file|onlinetext)_?(?P<rest>.*)$")
# the name start gives a sheet, also with Moodle's prefix for a file submitted alone and the number Moodle adds
# to a file uploaded again under the same name ("week07 (1).md")
COPY = re.compile(r" \(\d+\)$")
CANONICAL_SHEET = re.compile(r"^(?:.*_assignsubmission_file_?)?week(?P<week>\d{2})(?P<assessed>-assessed)?"
                             r"(?: \(\d+\))?\.md$", re.I)
LOG_OF = re.compile(r"(?:^|_)(week\d{2}(?:-assessed)?)-audit$", re.I)     # the sheet a log's name ties it to
MISMATCH = "made from other tasks than the frozen"   # a sheet whose tag does not match its frozen tasks
NUMBER = bench.NUMBER
LEADING_NUMBER = re.compile(r"\s*[~≈]?\s*(" + NUMBER + r")")   # "41.7 mm", "~0.29"; not "GC3" or "EN 1997-1"
CURLY = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
# a status written in as a key (quoted: after a brace, a comma, a value whose comma was left out, or at the start of a
# line, as after a comment; bare: after a brace or a comma), as an answer has it and the template does not
# ("status": "" or null); "status:" in a sentence is not one
ANSWER_KEY = re.compile(r"""(?:(?:^|[{,}\]"“”\d.]|\b(?:true|false|null))\s*["“”'‘’]status["“”'‘’]|[{,]\s*status)"""
                        r"""\s*[:：]\s*(?!["“”'‘’]\s*["“”'‘’]|null\b)[^\s,}]""", re.M)
# the same, a quoted key that starts a line (on text whose curly quotes are straightened)
LINE_KEY = re.compile(r"""^[ \t]*["']status["']\s*[:：]\s*(?!["']\s*["']|null\b)[^\s,}]""", re.M)
# braces outside one-line JSON strings; a string opens only where JSON can open one, so the inch mark of 9.5" is none
BRACE_OR_STRING = re.compile(r'(?<![^\s{\[,:])"(?:[^"\\\n]|\\.)*"|[{}]')


class SheetError(Exception):
    """A sheet that cannot be scored as it is (the reason is for the reader)."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def chapter_titles() -> dict[str, str]:
    out = {k: f"Appendix {k}, {v}" for k, v in APPENDICES.items()}
    out.update({n: f"Chapter {n}, {v}" for n, v in CHAPTER_TITLES.items()})
    for f in sorted(BOOK_CHAPTERS.glob("c[0-9][0-9]-*.tex")):
        n = str(int(f.name[1:3]))
        m = re.search(r"\\chapter(?:\[[^\]]*\])?\{([^}]*)\}", f.read_text(encoding="utf-8", errors="replace"))
        if m:
            out[n] = f"Chapter {n}, " + m.group(1).replace("--", "\u2013")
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
    """A key=value value: JSON, else a Python literal (single quotes survive every shell, so
    "domains=['weathered granite','fresh granite']" works in Windows PowerShell 5.1, which strips the inner double
    quotes), else a bracketed list of bare words, else the text itself."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        v = ast.literal_eval(text)
        if isinstance(v, tuple) and not text.lstrip().startswith("("):
            return text                                  # 16,9 or 1,234: a number with a comma, not a list
        if isinstance(v, (int, float, str, list, dict, tuple, bool)) or v is None:   # 'salencon' -> salencon
            return list(v) if isinstance(v, tuple) else v
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    inner = text[1:-1].strip() if text.startswith("[") and text.endswith("]") else None
    if inner is not None and "{" not in inner:       # [weathered granite,fresh granite]: the quotes were stripped
        return [parse_value(x.strip()) for x in inner.split(",")] if inner else []
    return text


def number(v):
    """A reported value as a float: numbers, and text that starts with a number ("41.7 mm", "1.0E+05", ".29",
    "−13.7", "0,29"). Booleans are not numbers, nor are labels with digits in them ("GC3", "EN 1997-1"). A value
    the scorer reads as a number (one with a "value" in its expected answer) is read as the scorer reads it."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return bench.as_float(v)
    if isinstance(v, str):
        m = LEADING_NUMBER.match(bench.number_text(v))
        return float(m.group(1)) if m else None
    return None


class Written(float):
    """A JSON number as the student wrote it, so that its last written digit is known: 3.7e3, 11.20."""
    def __new__(cls, s: str):
        x = super().__new__(cls, s)
        x.written = s
        return x


def decimals(v) -> int:
    """The decimal places a number is written to, from its own digits: 12.30 -> 2, 3e-05 -> 5, 40 -> 0, 0,29 -> 2.
    A number written with a power of ten keeps the place of its last digit, which may be left of the point:
    3.7 × 10^3 -> -2 (to the hundred), in text or as a JSON number."""
    written = bench.number_text(v) if isinstance(v, str) else getattr(v, "written", None)
    s = repr(v) if written is None else written
    m = re.search(NUMBER.removeprefix("[-+]?"), s)
    if not m:
        return 0
    try:
        places = -Decimal(m.group()).as_tuple().exponent
    except (InvalidOperation, TypeError):
        return 0
    return places if written is not None and re.search(r"[eE]", m.group()) else max(0, places)


def keyed(v, acc: dict[str, list[float]], key: str = "") -> None:
    """The numbers of a tool output by the key they sit under; a list's numbers count under the list's key."""
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        acc.setdefault(key, []).append(float(v))
    elif isinstance(v, dict):
        for k, x in v.items():
            keyed(x, acc, str(k))
    elif isinstance(v, list):
        for x in v:
            keyed(x, acc, key)


SCALES = (1e-6, 1e-3, 1e-2, 1.0, 1e2, 1e3, 1e6)    # unit changes: MPa and kPa, m and mm, a fraction and per cent


def traced(v: float, raw, pool: dict[str, list[float]], key: str = "") -> bool:
    """True if v is a tool output, or a unit change of one, rounded to the precision it is written in. A value is
    compared with the outputs under its own key when a call returned that key, otherwise with every output."""
    if not math.isfinite(v):                         # 1e309: no output is that
        return False
    xs = pool.get(key) or [x for vals in pool.values() for x in vals]
    half_ulp = 0.5 * 10.0 ** min(300, -decimals(raw))
    if v == 0:                                       # 0 is near every small number: only a zero, or its own key
        return any(x == 0 or (key in pool and abs(x) <= half_ulp) for x in xs)
    for x in xs:
        for s in SCALES:
            y = x * s
            if abs(v - y) <= max(0.005 * abs(y), half_ulp) + 1e-12:
                return True
    return False


def audit_pool(path: Path) -> tuple[dict[str, list[float]], int, int, int]:
    """Re-run every successful call in an audit log (the tools are deterministic) and collect the numbers of the
    outputs by key. The inputs are left out: a number typed into a tool's input is still a number typed in. A
    record lab.py call could not have written (edited by hand) counts as a call that no longer runs. Returned: the
    numbers, the successful calls that still run, the calls logged, and the successful ones that no longer run."""
    pool: dict[str, list[float]] = {}
    ok = logged = failed = 0
    for line in read_text(path).splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or "tool" not in rec:
            continue
        logged += 1
        if not rec.get("ok"):
            continue
        tool, args = rec.get("tool"), rec.get("args") or {}
        if not isinstance(tool, str) or not isinstance(args, dict):
            failed += 1
            continue
        try:
            out = core.call(tool, args)
        except Exception:                            # noqa: BLE001 - a ToolError, or a tool failing on edited input
            failed += 1
            continue
        ok += 1
        keyed(out, pool)
    return pool, ok, logged, failed


def read_text(path: Path) -> str:
    """A text file as a student's editor may have saved it: UTF-8 (with or without a BOM), UTF-16 (with or without
    a BOM), or ANSI."""
    b = path.read_bytes()
    if b.startswith(codecs.BOM_UTF8):
        return b[3:].decode("utf-8", errors="replace")
    if b.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return b.decode("utf-16", errors="replace")
    if b"\x00" in b[:200]:                           # UTF-16 without a BOM: every ASCII character has a zero byte
        return b.decode("utf-16-le" if b[1:2] == b"\x00" else "utf-16-be", errors="replace")
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace")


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


def prefix(week: int, held_out: bool | None = None) -> str:
    return f"w{week:02d}" + ("x" if (HELD_OUT if held_out is None else held_out) else "")


def fingerprint(tasks: list[bench.Task]) -> str:
    """A sheet's tasks in one short hash of what a student sees and is scored on: ids, phrasings, the values to
    report and the expected answers. Two task sets that share ids but differ in a number (one per lab class, say)
    are told apart; an edit to a task's source, traps or plans leaves the tag as it is."""
    body = json.dumps([{"id": t.id, "phrasings": t.phrasings, "report": t.report, "expected": t.expected}
                       for t in tasks], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]


def sheet_name(week: int) -> str:
    return f"week{week:02d}" + ("-assessed" if HELD_OUT else "")


def task_index() -> dict[str, bench.Task]:
    """Every task by id: the agent's, then the frozen sheet tasks, which win, so a sheet is always scored against
    the tasks it was generated from."""
    out = {t.id: t for t in bench.load_tasks()}
    if FROZEN.exists():
        out.update({t.id: t for t in load_from(FROZEN)})
    return out


def find_task(ref: str) -> tuple[bench.Task | None, str]:
    """A task by its sheet label (w07-r3) or its id; with the label it is known by."""
    m = LABEL.match(ref)
    if m:
        week, held, r = int(m.group(1)), bool(m.group(2)), int(m.group(3))
        if held != HELD_OUT:
            return None, ("an assessed sheet's request: give --tasks-dir" if held else
                          "a weekly sheet's request: leave out --tasks-dir")
        tasks = frozen(week) or []
        return (tasks[r - 1], ref) if 1 <= r <= len(tasks) else (None, f"week {week} has no request {r}")
    t = task_index().get(ref)
    return t, ref if t else f"unknown task {ref}"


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


def audit_path() -> Path:
    """Where call logs: GEO_AGENT_AUDIT if set (a relative path is taken from the RSE3010 folder), otherwise the
    audit file of the sheet that start last opened, otherwise work/audit.jsonl."""
    env = os.environ.get("GEO_AGENT_AUDIT")
    if env:
        p = Path(env)
        return p if p.is_absolute() else ROOT / p
    cur = WORK / CURRENT
    stem = cur.read_text(encoding="utf-8").strip() if cur.exists() else ""
    return WORK / (f"{stem}-audit.jsonl" if stem else "audit.jsonl")


# ---------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------


def sheet_text(week: int, picked: list[bench.Task], j: int = 0) -> str:
    topic, chs = WEEKS[week]
    titles = chapter_titles()
    name = sheet_name(week)
    work = f"Agent Lab\\work\\{name}"
    lines = [
        f"<!-- agent lab sheet {prefix(week)} {fingerprint(picked)} -->",
        f"# Agent lab, week {week}: {topic}" + (" (assessed)" if HELD_OUT else ""),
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
        "   note giving your reason. Leave the first line of each block as it is, and the first line of this file",
        "   (`<!-- agent lab sheet ... -->`): it tells your TA which sheet this is.",
        "",
        "In PowerShell, from the RSE3010 folder (macOS or Linux: use / in the paths):",
        "",
        "```powershell",
        (f'python "Agent Lab\\lab.py" start {week} --from <the file you downloaded>' if HELD_OUT else
         f'python "Agent Lab\\lab.py" start {week}'),
        f'python "Agent Lab\\lab.py" tools {week}',
        "```",
        "",
        f"`start` puts this sheet in `{work}.md`. Every tool call you make with `lab.py call` is logged to",
        f"`{work}-audit.jsonl`; "
        + (f"`start {week} --from <the file you downloaded>`" if HELD_OUT else f"`start {week}`")
        + " again switches the log back to this sheet (your answers are kept).",
        "Each command takes a few seconds. Find a tool, read its description, run it:",
        "",
        "```powershell",
        "python -m geo_platform.agent list --query \"plastic radius\"",
        "python -m geo_platform.agent describe ccm_ground_reaction",
        'python "Agent Lab\\lab.py" call ccm_ground_reaction p0_mpa=10 a_m=3 nu=0.25 em_gpa=5 phi_deg=30 c_mpa=1',
        "```",
        "",
        "A list or a text value goes in double quotes as a whole, with single quotes around any text inside it:",
        "`\"u_mm=[0,20,40]\"`, `\"domains=['weathered granite','fresh granite']\"`.",
        "",
    ]
    if HELD_OUT:
        lines += ["Your TA scores this sheet.", ""]
    else:
        lines += ["When you finish, check your sheet:", "", "```powershell",
                  f'python "Agent Lab\\lab.py" score "{work}.md"', "```", ""]
    lines += [f"Submit two files, not renamed: `{name}.md` and `{name}-audit.jsonl` (in `Agent Lab\\work`).", ""]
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
            f"```json answer {prefix(week)}-r{i}",
            json.dumps(answer, indent=2, ensure_ascii=False),
            "```",
            "",
        ]
    return "\n".join(lines)


def write_sheet(week: int, j: int | None = None, force: bool = False) -> Path:
    """Write a week's sheet and freeze its tasks. The phrasing is the frozen sheet's unless another is given, so a
    sheet regenerated after a correction shows the wording already handed out."""
    tasks = bench.load_tasks()
    picked = select(week, tasks)
    old = frozen(week)
    accepts = accepted_tags(week) if old is not None else []
    was = frozen_phrasing(week) if old is not None else None
    j = (was or 0) if j is None else j
    reworded = was is not None and j != was         # another of the three phrasings: every request reads anew
    if old is not None and (fingerprint(old) != fingerprint(picked) or reworded):
        # When only expected answers changed (a wrong answer corrected after release), the copies already handed
        # out hold the same requests: their tag stays accepted, and they are scored against the corrected answers.
        # Any other change makes them another sheet.
        same = same_requests(old, picked) and not reworded
        again = f"sheet {week}" + (f" --phrasing {j}" if reworded else "") + " --force"
        if not force:
            raise SheetError(
                f"week {week}: " + (
                    f"only expected answers differ from the frozen sheet's. Nothing was written. To score every copy, "
                    f"those already handed out included, against the new answers:  {again}"
                    if same else
                    f"the frozen sheet uses phrasing {was}; phrasing {j} rewords every request, so copies already "
                    f"handed out would no longer match the sheet. Nothing was written. Before the sheet is released, "
                    f"replace it with  {again}; after, keep it."
                    if reworded and fingerprint(old) == fingerprint(picked) else
                    f"the requests differ from the frozen sheet's (its tag would change from {fingerprint(old)} to "
                    f"{fingerprint(picked)}), so copies already handed out could no longer be scored. Nothing was "
                    f"written. Before the sheet is released, replace it with  {again}; after, keep it."))
        accepts = [x for x in accepts + [fingerprint(old)] if x != fingerprint(picked)] if same else []
    if HELD_OUT:                                     # an assessed sheet is never written short
        short = {s: n - sum(t.set == s for t in picked) for s, n in SHEET.items()}
        if any(v > 0 for v in short.values()):
            skipped = [t.id for t in tasks if t.chapter in WEEKS[week][1]
                       and not bench.score(t, bench.scripted_agent(t, 0))[0]]
            raise SheetError(f"week {week}: the held-out tasks are short of "
                             + ", ".join(f"{v} {s}" for s, v in short.items() if v > 0)
                             + f" for a sheet of {sum(SHEET.values())}"
                             + (f"; skipped because the reference plan does not give the expected answer: "
                                f"{', '.join(skipped)}" if skipped else "") + ". No sheet was written.")
    FROZEN.mkdir(parents=True, exist_ok=True)
    path = SHEETS / f"{sheet_name(week)}.md"
    path.write_text(sheet_text(week, picked, j), encoding="utf-8")
    (FROZEN / f"week{week:02d}.json").write_text(
        json.dumps({"week": week, "sheet": prefix(week), "fingerprint": fingerprint(picked), "phrasing": j,
                    **({"accepts": list(dict.fromkeys(accepts))} if accepts else {}),
                    "tasks": [as_record(t) for t in picked]}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return path


def same_requests(a: list[bench.Task], b: list[bench.Task]) -> bool:
    """Two task sets a student cannot tell apart: the same ids, wording and values to report, in the same order."""
    return [(t.id, t.phrasings, t.report) for t in a] == [(t.id, t.phrasings, t.report) for t in b]


def frozen_phrasing(week: int) -> int | None:
    """Which of its tasks' phrasings a week's frozen sheet was written in."""
    try:
        return int(json.loads((FROZEN / f"week{week:02d}.json").read_text(encoding="utf-8")).get("phrasing", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def accepted_tags(week: int) -> list[str]:
    """Earlier tags of a week's sheet whose copies are still scored: sheets regenerated after release because only
    an expected answer was corrected."""
    try:
        x = json.loads((FROZEN / f"week{week:02d}.json").read_text(encoding="utf-8")).get("accepts") or []
    except (OSError, ValueError, AttributeError):
        return []
    return [str(t) for t in x] if isinstance(x, list) else []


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
            out.append(f"{t.id}: its wording or expected answer changed in the agent since the sheet was frozen")
    r = bench.run(bench.scripted_agent, tasks, k=1, name="scripted")
    out += [f"{f['id']}: the current tools no longer give the frozen answer ({'; '.join(f['why'])})"
            for f in r["failures"]]
    return out


def key_text(week: int) -> str:
    topic, chs = WEEKS[week]
    picked = sheet_tasks(week)
    lines = [f"# Answer key, agent lab week {week}: {topic}" + (" (assessed)" if HELD_OUT else ""), "",
             f"Not for students. Generated from the sheet's frozen tasks (sheets/tasks/week{week:02d}.json), with the "
             "reference plans re-run on the current tools.", ""]
    for i, t in enumerate(picked, 1):
        exp = t.expected
        lines += [f"## Request {i} ({prefix(week)}-r{i}): `{t.id}` ({t.set}, chapter {t.chapter})", "",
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
# Scoring
# ---------------------------------------------------------------------------


def plain(why: str) -> str:
    """The scorer's reason without the expected answer."""
    if why.startswith("status"):
        return "wrong status"
    if why.startswith("missing ") or why in ("no answer", "result is not an object"):
        return why
    return f"wrong {why.split(':', 1)[0]}"


def norm_status(s):
    """A status as the scorer reads it: case, spaces, hyphens, quotes and a final full stop do not count
    ("Needs clarification." is needs_clarification)."""
    if not isinstance(s, str):
        return s
    return re.sub(r"[\s\-]+", "_", s.strip().strip("`'\"").strip().rstrip(".").strip().lower())


def read_block(body: str) -> tuple[dict, str | None]:
    """One answer block's JSON, and a note when it had to be read leniently. The common slips of a block edited by
    hand are forgiven: curly quotes from a word processor, a number written with a comma and no quotes (11,17), a
    trailing comma, a deleted closing fence (the next request's text then follows the JSON). Each repair is tried
    alone before they are combined, so a curly quote inside a note survives the removal of a trailing comma. Of
    several JSON objects in one block (the template left above the answer), the last with a status is read, as of
    several blocks for one request; text between them ("My answer:") and fragments that are not an answer (a stray
    brace, a half-deleted template) are passed over and noted. An answer below the first object that cannot be read
    gives way to a repair that reads it; when none does, the block cannot be read."""
    text = body.strip()

    def quote_comma_numbers(s):                      # outside strings only: a note's "FoS: 2,78, so" stays
        return re.sub(r'"(?:[^"\\]|\\.)*"|(:\s*)(-?\d+(?:,\d+)+(?:\.\d+)?)(?=\s*[,}\]])',
                      lambda m: m.group(0) if m.group(1) is None else f'{m.group(1)}"{m.group(2)}"', s)

    repairs = [("straightening its quotes", lambda s: s.translate(CURLY)),
               ("quoting a number written with a comma", quote_comma_numbers),   # then 11,17 reads as 11.17
               ("removing a trailing comma", lambda s: re.sub(r",(\s*[}\]])", r"\1", s))]
    attempts = []
    for n in range(len(repairs) + 1):
        for chosen in itertools.combinations(repairs, n):
            s = text
            for _, fix in chosen:
                s = fix(s)
            names = [name for name, _ in chosen]
            attempts.append((s, ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else
                             names[0] if names else None))
    decoder = json.JSONDecoder(parse_float=Written)  # a number keeps its written digits for the trace

    def closes(s: str) -> dict[int, int]:            # each brace's matching close (the index after it)
        out, stack = {}, []
        for m in BRACE_OR_STRING.finditer(s):
            if m.group() == "{":
                stack.append(m.start())
            elif m.group() == "}" and stack:
                out[stack.pop()] = m.end()
        return out

    def reached(e: Exception) -> tuple[int, int]:
        return getattr(e, "lineno", 0), getattr(e, "colno", 0)

    def own_status(s: str, i: int, close: dict[int, int]) -> bool:
        """The fragment opened at i has a status among its own keys, not only in an object nested in it (a pair of
        braces around a pasted answer has none of its own); s has its curly quotes straightened, as for closes."""
        upto, a, pos = close.get(i, len(s)), i, i + 1   # a: where the stretch at the fragment's own level starts
        while (m := BRACE_OR_STRING.search(s, pos, upto)) is not None:
            if m.group() != "{":
                pos = m.end()
                continue
            if ANSWER_KEY.search(s, a, m.start() + 1):   # with the brace: a status whose value is an object
                return True
            if m.start() not in close:               # a nested brace that never closes: the rest is inside it
                return False
            a, pos = close[m.start()] - 1, close[m.start()]   # on from the nested object's closing brace
        return bool(ANSWER_KEY.search(s, a, upto))

    err: Exception | None = None                     # the first object's error, in the text as written
    tail_err: Exception | None = None                # an answer below the first object that could not be read
    fallback = None
    tried = set()
    for attempt, repair in attempts:
        if attempt in tried:
            continue
        tried.add(attempt)
        try:
            ans, end = decoder.raw_decode(attempt)
        except ValueError as e:
            err = err or e
            continue
        if not isinstance(ans, dict):
            return {"_invalid": "the block is not a JSON object"}, None
        # more objects below it (the template and the answer), also with text between them ("My answer:"). A
        # fragment that cannot be read is an answer that cannot be read when a status is written in as one of its own
        # keys (also after a comment): it is passed over whole (to its matching brace, or the brace alone when it
        # never closes), and it stops the reading unless a readable answer follows it. Any other fragment (a stray
        # brace, a pair of braces around a pasted answer) is passed over by its brace alone. In doubt, the block is
        # one that cannot be read, with the line to look at, rather than read from an answer above a correction.
        paired = attempt.translate(CURLY)            # braces are paired with curly quotes as quotes (one for one)
        close = closes(paired)
        objs, pos, between, skipped = [ans], end, False, False
        answered_at, broken = (0 if has_status(ans) else -1), []
        answered_end, covered = end, []              # the end of the last answer read; the objects and fragments
        i = attempt.find("{", pos)
        while i >= 0:
            try:
                nxt, end = decoder.raw_decode(attempt, i)
            except ValueError as e:
                answer = own_status(paired, i, close)
                if answer:
                    broken.append((i, e))
                    covered.append((i, close.get(i, len(attempt))))
                skipped, i = True, attempt.find("{", close[i] if answer and i in close else i + 1)
                continue
            covered.append((i, end))
            if skipped and not (isinstance(nxt, dict) and has_status(nxt)):
                i = attempt.find("{", end)           # left over from a fragment passed over: part of it
                continue
            between = between or bool(attempt[pos:i].strip())
            objs.append(nxt)
            if isinstance(nxt, dict) and has_status(nxt):
                answered_at, answered_end = i, end
            pos, i = end, attempt.find("{", end)
        # a status key at the start of a line below the last answer read, in no object: a correction whose opening
        # brace was lost
        for m in LINE_KEY.finditer(paired, answered_end):
            if not any(a <= m.start() < b for a, b in covered):
                broken.append((m.start(), json.JSONDecodeError("Expecting '{' before its status key", attempt,
                                                                m.start() + len(m.group()) - len(m.group().lstrip()))))
                break
        late = [e for j, e in sorted(broken, key=lambda x: x[0]) if j > answered_at]
        if late:                                     # an answer below the last one read, which this reading misses
            # of the readings, the one that got furthest names the slip no repair forgives (repairs keep lines)
            if tail_err is None or reached(late[0]) > reached(tail_err):
                tail_err = late[0]
            continue                                 # a later repair may read it
        rest = attempt[pos:].strip()
        done = [i for i, x in enumerate(objs) if isinstance(x, dict) and has_status(x)]
        pick = done[-1] if done else 0
        count = {2: "two", 3: "three"}.get(len(objs), str(len(objs)))
        notes = ([f"read after {repair}"] if repair else []) + (
            [f"{count} JSON objects in the block: " + ("the first was read" if not done else
                                                       "the one with a status was read" if len(done) == 1 else
                                                       "the last with a status was read")]
            if len(objs) > 1 else []) + (["text between its JSON objects was ignored"] if between else []) + (
            [] if not rest else
            ["text after its JSON (is its closing ``` missing?)"] if re.search(r"^(?:## Request|Report \()", rest, re.M)
            else ["text after its JSON was ignored"])
        if done:
            return objs[pick], "; ".join(notes) or None
        fallback = fallback or (objs[pick], "; ".join(notes) or None)   # read whole, but nothing has a status
    if tail_err is not None and not fallback:        # an answer below the first object, which no repair reads
        where = f"{tail_err.msg} on line {tail_err.lineno}" if isinstance(tail_err, json.JSONDecodeError) else tail_err
        return {"_invalid": f"{where} (in a JSON object below the first one in the block)"}, None
    return fallback or ({"_invalid": str(err)}, None)


def blocks_of(text: str) -> list[tuple[str, dict, str | None]]:
    """Each answer block of a sheet: its label, its JSON (or {"_invalid": reason}) and a note on how it was read."""
    return [(m.group(1), *read_block(m.group(2))) for m in ANSWER_BLOCK.finditer(text)]


def has_status(ans: dict) -> bool:
    """A block with a status written in it: what "answered" counts."""
    st = ans.get("status")
    return "_invalid" not in ans and st is not None and not (isinstance(st, str) and not st.strip())


def expected_requests(labels: list[str], text: str) -> tuple[int | None, dict[str, bench.Task], list[str]]:
    """The requests a sheet should hold, by label, from the frozen sheet its labels name; and any flags."""
    flags = []
    weeks = Counter((int(m.group(1)), bool(m.group(2))) for m in map(LABEL.match, labels) if m)
    if weeks:
        (week, held), _ = weeks.most_common(1)[0]
        if held and not HELD_OUT:
            raise SheetError("an assessed sheet: your TA scores it (with --tasks-dir)")
        if HELD_OUT and not held:
            raise SheetError("a weekly sheet, not an assessed one: score it without --tasks-dir")
        tasks = frozen(week)
        if tasks is None:
            raise SheetError(f"no frozen sheet for week {week}" + (" in the tasks folder" if HELD_OUT else ""))
        tag = SHEET_TAG.search(text)
        if tag is None:
            if HELD_OUT:                             # without its tag the task set cannot be checked
                raise SheetError("its first line, the sheet's tag, was deleted, so the task set it was made from "
                                 "cannot be checked")
            flags.append("its first line, the sheet's tag, was deleted")
        elif tag.group(1) != prefix(week, held):     # another sheet's first line pasted in: no lab class's sheet
            changed = (f"its first line names sheet {tag.group(1)} ({tag.group(2)}), but its blocks are labelled "
                       f"{prefix(week, held)}: the first line was changed")
            if HELD_OUT:
                raise SheetError(changed + " (ask the student to copy it back from the sheet handed out)")
            flags.append(changed)
        elif tag.group(2) != fingerprint(tasks) and tag.group(2) not in accepted_tags(week):
            if HELD_OUT:                             # another lab class's set: its labels name other requests
                raise SheetError(f"{MISMATCH} week {week} sheet of this tasks folder (sheet {tag.group(2)}, folder "
                                 f"{fingerprint(tasks)}): another lab class's sheet? Score it with that class's "
                                 "--tasks-dir")
            flags.append(f"{MISMATCH} week {week} sheet; it may be scored against the wrong requests")
        return week, {f"{prefix(week, held)}-r{i}": t for i, t in enumerate(tasks, 1)}, flags
    # an older sheet whose blocks carry task ids: score it against the frozen week holding most of them
    best = None
    for w in WEEKS:
        tasks = frozen(w) or []
        n = len({t.id for t in tasks} & set(labels))
        if n and (best is None or n > best[1]):
            best = (w, n, tasks)
    if best and best[1] * 2 >= len(set(labels)):
        flags.append("an older sheet: its blocks name task ids")
        return best[0], {t.id: t for t in best[2]}, flags
    idx = task_index()
    flags.append("not a weekly sheet: scored out of its own blocks")
    return None, {x: idx[x] for x in dict.fromkeys(labels) if x in idx}, flags


def score_request(t: bench.Task, ans: dict | None) -> dict:
    """One request: correct or not, the scorer's reason, every wrong value (for --reveal) and the reason in plain
    words, which gives no expected value away."""
    bad: list[str] = []
    answered = ans is not None and "_invalid" not in ans      # a block that cannot be read has no status either
    if ans is None:
        ok, why = False, "no answer block"
    elif "_invalid" in ans:
        ok, why = False, f"invalid JSON: {ans['_invalid']}"
    elif not has_status(ans):
        res, note = ans.get("result"), ans.get("note")
        filled = (isinstance(res, dict) and any(v not in (None, "") for v in res.values())) or (
            isinstance(note, str) and bool(note.strip()))
        ok, why, answered = False, ("no status" if filled else "not answered"), False
    else:
        ans = {**ans, "status": norm_status(ans["status"])}
        ok, why = bench.score(t, ans)
        res = ans.get("result")
        if not ok and ans.get("status") == t.expected["status"] == "done" and isinstance(res, dict):
            for k, spec in (t.expected.get("result") or {}).items():
                if k not in res:
                    bad.append(f"missing {k}")
                else:
                    good, w = bench.check_value(res[k], spec)
                    if not good:
                        bad.append(f"{k}: {w}")
    if ok:
        words = "correct"
    elif bad:
        words = ", ".join(b if b.startswith("missing ") else "wrong " + b.split(":", 1)[0] for b in bad)
    elif why == "no status":
        words = "no status given (values are scored only with one)"
    elif why.startswith(("no answer block", "invalid JSON", "not answered")):
        words = why
    else:
        words = plain(why)
    return {"ok": ok, "why": why, "bad": bad, "plain": words, "answered": answered}


def score_sheet(sheet: Path, audit: Path | None = None) -> dict:
    """Score a filled sheet against the requests of the sheet it came from, and trace its numbers to the log."""
    text = read_text(sheet)
    blocks = blocks_of(text)
    if not blocks:
        raise SheetError(f"no answer blocks in {sheet.name}")
    labels = [lab for lab, _, _ in blocks]
    week, expected, flags = expected_requests(labels, text)
    answers: dict[str, dict] = {}
    by_label: dict[str, list[tuple[dict, str | None]]] = {}
    for lab, ans, note in blocks:
        by_label.setdefault(lab, []).append((ans, note))
    for lab, got in by_label.items():
        done = [g for g in got if has_status(g[0])]
        ans, note = (done or got)[-1]                # an answered block over a blank copy of the template
        if len(got) > 1:
            flags.append(f"{lab} has {len(got)} blocks: " + ("the answered one counts" if len(done) == 1 else
                                                             "the last answered one counts" if done else
                                                             "the last one counts"))
        if note:
            flags.append(f"{lab}: {note}")
        answers[lab] = ans
    extra = [lab for lab in answers if lab not in expected]
    if extra:
        flags.append("not on this sheet, no credit: " + ", ".join(extra))
    rows = []
    for lab, t in expected.items():
        r = score_request(t, answers.get(lab))
        rows.append({"label": lab, "task": t.id, **r,
                     "literal_reader_ok": bench.score(t, bench.naive_agent(t, 0))[0]})
    rec = {"sheet": str(sheet), "week": week, "held_out": HELD_OUT, "correct": sum(r["ok"] for r in rows),
           "out_of": len(rows), "answered": sum(r["answered"] for r in rows),
           "literal_reader": sum(r["literal_reader_ok"] for r in rows), "requests": rows, "flags": flags,
           "audit": None}
    log = audit if audit is not None else sheet.with_name(sheet.stem + "-audit.jsonl")
    a = {"log": str(log), "found": log.is_file(), "successful_calls": 0, "logged": 0, "rerun_failed": 0,
         "reported": 0, "traced": 0, "untraced": []}
    if a["found"]:
        pool, a["successful_calls"], a["logged"], a["rerun_failed"] = audit_pool(log)
        for lab, ans in answers.items():
            if norm_status(ans.get("status")) != "done":
                continue
            t = expected.get(lab)
            specs = (t.expected.get("result") or {}) if t else {}
            res = ans.get("result")
            for k, raw in (res.items() if isinstance(res, dict) else []):
                spec = specs.get(k)
                if isinstance(spec, dict) and ("one_of" in spec or "bool" in spec):
                    continue                         # a label or a yes or no, copied rather than computed
                # a value the scorer reads as a number is traced as it reads it, "u = 11.17" included
                v = bench._num(raw) if isinstance(spec, dict) and "value" in spec else number(raw)
                if v is None:
                    continue
                a["reported"] += 1
                if traced(v, raw, pool, k):
                    a["traced"] += 1
                else:
                    a["untraced"].append(f"{lab} {k} = {raw}")
    rec["audit"] = a
    return rec


def print_score(rec: dict, reveal: bool) -> None:
    week = f"week {rec['week']}" if rec["week"] else "sheet"
    print(f"{Path(rec['sheet']).name}: {week}, {rec['out_of']} requests" + (" (assessed)" if rec["held_out"] else ""))
    w = max(len(r["label"]) for r in rec["requests"]) if rec["requests"] else 6
    for r in rec["requests"]:
        if reveal:
            detail = "correct" if r["ok"] else ("; ".join(r["bad"]) if r["bad"] else r["why"])
            print(f"  {r['label']:<{w}}  {r['task']:<44} literal reader "
                  f"{'correct' if r['literal_reader_ok'] else 'wrong'}{'':<2}  {detail}")
        else:
            print(f"  {r['label']:<{w}}  {r['plain']}")
    print(f"\n{'Score' if rec['held_out'] else 'You'}: {rec['correct']} of {rec['out_of']}.  "
          f"A literal reader of the same requests: {rec['literal_reader']} of {rec['out_of']}.")
    for f in rec["flags"]:
        print(f"  note: {f}")
    a = rec["audit"]
    if not a["found"]:
        print(f"\nNo audit log at {shown(Path(a['log']))}. lab.py call logs each call to the audit log of the sheet "
              "that start opened last (weekNN-audit.jsonl beside weekNN.md in Agent Lab\\work); give a log kept "
              "elsewhere with --audit LOG.")
        here = Path(a["log"]).resolve()
        for p in dict.fromkeys((audit_path(), WORK / "audit.jsonl")):     # where this computer's calls went
            if p.is_file() and p.resolve() != here:
                print(f"Calls were logged to {shown(p)}. If they were made for this sheet:  "
                      f"python \"Agent Lab\\lab.py\" score \"{shown(Path(rec['sheet']))}\" --audit \"{shown(p)}\"")
        return
    n, m = a["successful_calls"], a["rerun_failed"]
    print(f"\nAudit log: {n} successful call{'' if n == 1 else 's'} of {a['logged']} logged"
          + (f" ({m} more {'no longer runs' if m == 1 else 'no longer run'})" if m else "")
          + f". Reported numbers traced to a tool output: {a['traced']} of {a['reported']}.")
    for u in a["untraced"]:
        print(f"  not traced: {u}")


def format_check(text: str) -> list[str]:
    """For a sheet that cannot be scored here (an assessed one): whether each block can be read, without scores;
    a request whose block is not found is listed too. Of several blocks for one request, the one the TA's scorer
    reads is shown."""
    by_label: dict[str, list[tuple[dict, str | None]]] = {}
    for lab, ans, note in blocks_of(text):
        by_label.setdefault(lab, []).append((ans, note))
    found: dict[str, str] = {}
    for lab, got in by_label.items():
        done = [g for g in got if has_status(g[0])]
        ans, note = (done or got)[-1]                # as score_sheet picks it
        state = ("cannot be read: " + ans["_invalid"]) if "_invalid" in ans else (
            "read" if has_status(ans) else "not answered (no status)")
        notes = ([f"{len(got)} blocks: " + ("the answered one counts" if len(done) == 1 else
                                            "the last answered one counts" if done else "the last one counts")]
                 if len(got) > 1 else []) + ([note] if note else [])
        found[lab] = f"  {lab}  {state}" + (f"  ({'; '.join(notes)})" if notes else "")
    tag = SHEET_TAG.search(text)
    heads = Counter()                                # every block counts, as the TA's scorer counts them
    for lab, got in by_label.items():
        m = LABEL.match(lab)
        if m:
            heads[f"w{m.group(1)}{m.group(2)}"] += len(got)
    labelled = heads.most_common(1)[0][0] if heads else None
    out = []
    if not tag:                                      # the TA's scorer refuses an assessed sheet without its tag
        out.append("  WARNING: the sheet's first line, <!-- agent lab sheet ... -->, is missing. Copy it back from "
                   "the sheet you downloaded, or your TA cannot score this sheet.")
    elif labelled and tag.group(1) != labelled:     # another sheet's first line (the weekly one, say)
        out.append(f"  WARNING: the sheet's first line names sheet {tag.group(1)}, but its blocks are labelled "
                   f"{labelled}. Copy the first line back from the sheet you downloaded, or your TA cannot score "
                   "this sheet.")
    pre = tag.group(1) if tag and (not labelled or tag.group(1) == labelled) else labelled
    # every request of the sheet, also one whose heading went with its block: an assessed sheet always has a full
    # set (a short held-out set writes no sheet); a weekly one has as many as its highest heading says
    n = sum(SHEET.values()) if pre and pre.endswith("x") else \
        max(map(int, re.findall(r"^## Request (\d+)", text, re.M)), default=0)
    for i in range(1, n + 1) if pre else []:
        lab = f"{pre}-r{i}"
        out.append(found.pop(lab, f"  {lab}  no answer block (was its first line changed or deleted?)"))
    # what is left was labelled for no request of this sheet: the TA's run gives it no credit
    return out + ([f"  {lab}  not on this sheet, no credit" for lab in found] if pre else list(found.values()))


def submissions(folder: Path) -> list[dict]:
    """The submissions in a Moodle "download all submissions" folder: one per student, from folders named
    "Full Name_123456_assignsubmission_file_" or files named "Full Name_123456_assignsubmission_file_week07.md";
    any other folder counts as one submission. Files other than .md and .jsonl are kept to be reported."""
    subs: dict[tuple[str, str], dict] = {}
    for f in sorted(folder.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(folder)
        key = None
        for part in rel.parts[:-1]:
            m = MOODLE.match(part)
            if m:
                key = (m.group("name"), m.group("pid"))
        kind = f.suffix.lower()[1:] if f.suffix.lower() in (".md", ".jsonl") else "other"
        if key is None:
            m = MOODLE.match(f.name)
            if m:
                key = (m.group("name"), m.group("pid"))
            elif len(rel.parts) > 1:
                key = (rel.parent.as_posix(), "")    # the path, so same-named subfolders stay apart
            elif kind == "other":
                continue                             # a loose file at the top: a worksheet, the marker's notes
            else:
                key = (folder.name, "")
        s = subs.setdefault(key, {"name": key[0], "participant": key[1], "md": [], "jsonl": [], "other": []})
        s[kind].append(f)
    return list(subs.values())


def for_marker(msg: str) -> str:
    """A SheetError as the marker needs it: what was submitted, and that it was not scored."""
    if msg.startswith("an assessed sheet"):
        return "an assessed sheet, in a marking run without --tasks-dir: not scored"
    if msg.startswith("a weekly sheet"):
        return "submitted the weekly (formative) sheet, not the assessed one: not scored"
    return f"{msg}: not scored"


def is_submitted_name(f: Path, week: int | None = None) -> bool:
    """The name start gives the sheet this marking run scores: weekNN.md, or weekNN-assessed.md under --tasks-dir;
    of the marked week when it is known."""
    m = CANONICAL_SHEET.match(f.name)
    return bool(m) and bool(m.group("assessed")) == HELD_OUT and (week is None or int(m.group("week")) == week)


def weeks_named(s: dict) -> set[int]:
    """The weeks a submission holds a sheet of, by the names start gives the sheets this marking run scores."""
    out = set()
    for f in s["md"]:
        m = CANONICAL_SHEET.match(f.name)
        if m and bool(m.group("assessed")) == HELD_OUT:
            out.add(int(m.group("week")))
    return out


def named_week(subs: list[dict]) -> int | None:
    """The week most submissions hold a sheet of, by the names start gives, counting first the submissions that
    name one week only (a student who uploads the whole work folder names them all); None on a tie."""
    named = [weeks_named(s) for s in subs]
    single = [w for w in named if len(w) == 1]
    votes = Counter(x for w in (single or named) for x in w)
    top = votes.most_common(2)
    return top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None


def other_tasks(files: list[Path], week: int | None) -> list[str]:
    """A note for sheets not scored, when every one of them is the marked week's sheet made from other tasks than its
    frozen sheet (another lab class's): a grade the worksheet holds for the student is then kept (fill_worksheet).
    Sheets of another week, or the weekly sheet in an assessed run, are left out of the judgement; a sheet of the
    marked week without its tag line leaves it open."""
    found = []                                       # (the sheet each file is, by its tag or its labels; its tag)
    for f in files:
        text = read_text(f)
        tag = SHEET_TAG.search(text)
        heads = Counter(f"w{m.group(1)}{m.group(2)}" for m in (LABEL.match(lab) for lab, _, _ in blocks_of(text)) if m)
        found.append((tag.group(1) if tag else heads.most_common(1)[0][0] if heads else None, tag))
    kinds = Counter(pre for pre, _ in found if pre and pre.endswith("x") == HELD_OUT)
    want = prefix(week) if week else kinds.most_common(1)[0][0] if kinds else None
    mine = [tag for pre, tag in found if pre == want]
    tasks = frozen(int(want[1:3])) if want else None
    if not mine or not all(mine) or tasks is None:
        return []
    seen = sorted({t.group(2) for t in mine})
    ours = {fingerprint(tasks), *accepted_tags(int(want[1:3]))}
    return [] if ours & set(seen) else [
        f"{MISMATCH} week {int(want[1:3])} sheet of this tasks folder (sheet {', '.join(seen)}, folder "
        f"{fingerprint(tasks)}): another lab class's sheet?"]


def score_submission(s: dict, week: int | None = None) -> dict:
    """One student's submission: the sheet (the one with the name start gave it, when there are several) scored
    against its own audit log."""
    flags = []
    other = s.get("other") or []
    sheets = [f for f in s["md"] if ANSWER_BLOCK.search(read_text(f))]
    if not sheets:
        return {**s, "rec": None, "flags": ["no sheet with answer blocks"
                                            + (f" (submitted: {', '.join(f.name for f in other)})" if other else "")]}
    sheets.sort(key=lambda f: (not is_submitted_name(f, week), len(f.parts), f.name))
    if len(sheets) > 1:
        files = s["md"] + s["jsonl"] + other
        base = Path(os.path.commonpath([str(f.parent) for f in files]))

        def rel(f):                                  # week07.md and work/week07.md, not week07.md twice
            return f.relative_to(base).as_posix()
        flags.append("several sheets: " + ", ".join(rel(f) for f in sheets))
        seen: dict[str, Path] = {}                   # the same sheet twice (the file and the work folder) is one
        named = [f for f in sheets if is_submitted_name(f, week) and seen.setdefault(read_text(f), f) is f]
        sheets = [f for f in sheets if f in named or not is_submitted_name(f, week)]
        want = (f"week{week:02d}" if week else "weekNN") + ("-assessed.md" if HELD_OUT else ".md")
        if len(named) > 1:
            why = ("Moodle numbers a file uploaded again under the same name" if any(COPY.search(f.stem) for f in named)
                   else "different copies")
            return {**s, "rec": None, "flags": flags + [
                f"{len(named)} are named {want} ({why}): not scored; ask the student which counts, or keep that one "
                "alone in the folder and run again"] + other_tasks(named, week)}
        if not named and len(sheets) > 1:
            return {**s, "rec": None, "flags": flags + [f"none is named {want}: not scored"]
                    + other_tasks(sheets, week)}
        answered = {f: sum(has_status(ans) for _, ans, _ in blocks_of(read_text(f))) for f in sheets}
        busy = [f for f in sheets[1:] if answered[f]]
        if not answered[sheets[0]] and busy:
            return {**s, "rec": None, "flags": flags + [
                f"{sheets[0].name} is unanswered but {busy[0].name} is answered: not scored"]
                    + other_tasks(sheets, week)}
        flags.append(f"chose {sheets[0].name}")
    sheet = sheets[0]
    # its own log: named for it, also when Moodle numbered either file; of two copies the larger, since a log only
    # grows. A log named for another week's sheet is never used for this one; the sheet's week is the one its labels
    # name (an assessed sheet saved as week07.md is still week07-assessed), or failing labels, its name's.
    own = (COPY.sub("", sheet.stem) + "-audit").lower()
    heads = Counter((int(x.group(1)), bool(x.group(2)))
                    for x in (LABEL.match(lab) for lab, _, _ in blocks_of(read_text(sheet))) if x)
    m = CANONICAL_SHEET.match(sheet.name)
    if heads:
        (w, held), _ = heads.most_common(1)[0]
        mine = f"week{w:02d}" + ("-assessed" if held else "")
    else:
        mine = f"week{m.group('week')}{m.group('assessed') or ''}".lower() if m else None
    logs, others = [], []
    for f in s["jsonl"]:
        tie = LOG_OF.search(COPY.sub("", f.stem))
        (others if mine and tie and tie.group(1).lower() != mine else logs).append(f)

    def stem(f):
        return COPY.sub("", f.stem).lower()

    def tied(f):                                     # named for this week's sheet, whatever the sheet is called
        t = LOG_OF.search(stem(f))
        return bool(t) and t.group(1).lower() == mine
    logs.sort(key=lambda f: (stem(f) != own, not tied(f), not stem(f).endswith("-audit"), -f.stat().st_size, f.name))
    if not logs:
        flags.append("no audit log" + (f" (submitted: {', '.join(f.name for f in others + other)})"
                                       if others or other else ""))
    elif len(logs) > 1:
        flags.append("several audit logs: " + ", ".join(f.name for f in logs) + f"; used {logs[0].name}")
    try:
        rec = score_sheet(sheet, logs[0] if logs else sheet.with_name(sheet.stem + "-no-audit-log.jsonl"))
    except SheetError as e:
        return {**s, "rec": None, "flags": flags + [for_marker(str(e))]}
    n = rec["audit"]["rerun_failed"]
    if n:
        flags.append(f"{n} logged call{'s' if n > 1 else ''} no longer run{'' if n > 1 else 's'} (an edited log?)")
    # what the student's own score would show, for the marker to read: blocks that cannot be read or were not found
    blocks = [f"{r['label']}: " + ("values given but no status" if r["why"] == "no status" else r["why"])
              for r in rec["requests"] if r["why"] == "no status" or r["why"].startswith(("invalid JSON",
                                                                                          "no answer block"))]
    return {**s, "rec": rec, "flags": flags + rec["flags"] + blocks}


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


def error(msg: str) -> int:
    print(json.dumps({"error": msg}, indent=1, ensure_ascii=False))
    return 1


def current_week() -> int | None:
    """The week of the sheet start last opened, if any."""
    cur = WORK / CURRENT
    try:
        m = re.match(r"week(\d{2})", cur.read_text(encoding="utf-8").strip()) if cur.exists() else None
    except OSError:
        m = None
    return int(m.group(1)) if m else None


def cmd_call(a) -> int:
    if len(a.args) == 1 and a.args[0].lstrip().startswith("{"):
        try:
            args = json.loads(a.args[0])
        except ValueError as e:
            return error(f"the arguments are not valid JSON ({e}). Windows PowerShell 5.1 removes the double "
                         "quotes inside an argument: give the arguments as key=value, for example a_m=4.75")
        if not isinstance(args, dict):
            return error("the JSON arguments must be an object, {...}")
    else:
        args = {}
        for kv in a.args:
            if "=" not in kv:                        # plain text, so the form can be copied as printed
                print(f"'{kv}' is not key=value: put a value with spaces in double quotes as a whole: \"key=a value\"")
                return 1
            k, v = kv.split("=", 1)
            k = k.strip()
            if k in args:
                return error(f"{k} is given twice")
            args[k] = parse_value(v.strip())
    core.load_all()
    if a.tool not in core.REGISTRY:              # plain text, so the commands can be copied as they are
        close = difflib.get_close_matches(a.tool, list(core.REGISTRY), n=3)
        week = current_week()
        print(f"unknown tool {a.tool}" + (f"; did you mean {', '.join(close)}?" if close else ".")
              + f"\nThe week's tools:  python \"Agent Lab\\lab.py\" tools {week or 'N'}"
              + "\nA search:  python -m geo_platform.agent list --query WORDS")
        return 1
    props = core.REGISTRY[a.tool].params.get("properties", {})
    for k, v in args.items():
        if isinstance(v, str) and "," in v and (props.get(k) or {}).get("type") == "array" \
                and not v.strip().startswith("["):   # 0.5,1.5,2.5 or "45, 60, 72": plain text, to be copied
            print(f"{k}={v}: a list goes in square brackets, the whole argument in double quotes: "
                  f"\"{k}=[{v.strip()}]\"")
            return 1
        if isinstance(v, str) and re.fullmatch(r"[-+]?\d+(?:,\d+)+(?:\.\d+)?", v.strip()):
            return error(f"{k}={v}: write a number with a decimal point and no thousands separator, "
                         "for example 16.9 or 1234.5")
    log = audit_path()
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        size = log.stat().st_size if log.is_file() else -1
    except OSError:
        size = -1
    try:
        out = core.call(a.tool, args, audit=str(log))
        rc = 0
    except core.ToolError as e:
        out, rc = {"error": str(e)}, 1
    except Exception as e:                           # noqa: BLE001 - a tool's own bug: logged as failed, then said
        out, rc = {"error": f"{a.tool} failed ({type(e).__name__}: {e}). This is a fault in the tool, not in your "
                            "arguments: tell your TA"}, 1
    print(json.dumps(out, indent=1, ensure_ascii=False))
    try:
        logged = log.is_file() and log.stat().st_size > size
    except OSError:
        logged = False
    print(f"(logged to {shown(log)})" if logged else
          f"(NOT logged: {shown(log)} cannot be written; close it if another program has it open)")
    return rc


def requests_of(text: str) -> list[str]:
    """What a sheet asks, without its answers or its tag: each request's heading, wording and values to report. The
    lines are picked by how they start, which no line of an answer block does, so a block whose closing fence was
    deleted takes nothing with it."""
    return [line.rstrip() for line in text.splitlines()
            if line.startswith(("## Request", "> ", "- `")) or line.rstrip() == ">"]


def request_sections(text: str) -> dict[str, tuple[list[tuple[str, ...]], list[str]]]:
    """Each request of a sheet by its heading: its quoted passages (each a run of consecutive "> " lines: the
    wording, and any quoted note of the student's own) and the values to report. Of a section pasted again, the
    first copy counts."""
    out: dict[str, tuple[list[tuple[str, ...]], list[str]]] = {}
    cur, quote = None, []
    for raw in text.splitlines() + [""]:
        line = raw.rstrip()
        if line.startswith("> ") or line == ">":
            quote.append(line)
            continue
        if quote and cur is not None:
            cur[0].append(tuple(quote))
        quote = []
        if line.startswith("## Request"):
            cur = None if line in out else out.setdefault(line, ([], []))
        elif cur is not None and line.startswith("- `"):
            cur[1].append(line)
    return out


def label_counts(text: str) -> Counter:
    """How many of a copy's answer blocks are labelled for each sheet (w07; w07x for an assessed sheet)."""
    return Counter(f"w{m.group(1)}{m.group(2)}" for m in (LABEL.match(b.group(1)) for b in ANSWER_BLOCK.finditer(text))
                   if m)


def labels_sheet(text: str) -> str | None:
    """The sheet a copy's answer blocks are labelled for, by the most of them (the first of a tie, as score-all)."""
    heads = label_counts(text)
    return heads.most_common(1)[0][0] if heads else None


def holds_requests(mine: str, issued: str) -> bool:
    """A student's copy holds the requests of an issued sheet: the same requests, each asking the same thing in the
    same words, a whole quoted passage, for the same values (a quoted note of the student's own set apart beside a
    request does not count)."""
    have, want = request_sections(mine), request_sections(issued)
    return list(have) == list(want) and all(
        have[head][1] == report and all(q in have[head][0] for q in quotes) for head, (quotes, report) in want.items())


def cmd_start(a) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    held = HELD_OUT
    if a.src:
        src = Path(a.src)
        if not src.is_file():
            print(f"no file {src}")
            return 1
        text = read_text(src)
        tag = SHEET_TAG.search(text)
        if not tag:
            print(f"{src.name}: its first line, the sheet's tag <!-- agent lab sheet ... -->, is missing. Copy it "
                  "back from the sheet you downloaded, then run this again." if ANSWER_BLOCK.search(text) else
                  f"{src.name} is not an Agent Lab sheet: its first line is not the sheet's tag")
            return 1
        labelled, heads = labels_sheet(text), label_counts(text)
        if labelled and labelled != tag.group(1):   # another sheet's first line (the weekly one pasted in, say)
            print(f"{src.name}: its first line names sheet {tag.group(1)}, but {heads[labelled]} of its "
                  f"{sum(heads.values())} answer blocks are labelled {labelled}. If its first line was changed, copy it back from the sheet you downloaded; if blocks "
                  f"were pasted from another sheet, take them from the sheet you downloaded (each labelled "
                  f"{tag.group(1)}-rN). Then run this again. Nothing was changed.")
            return 1
        week, held = int(tag.group(1)[1:3]), tag.group(1).endswith("x")
        if week != a.week:
            print(f"{src.name} is the week {week} sheet, not week {a.week}'s:  "
                  f"python \"Agent Lab\\lab.py\" start {week} --from \"{src}\"")
            return 1
        dst = WORK / (f"week{week:02d}" + ("-assessed" if held else "") + ".md")   # the name the sheet asks for
    else:
        src = SHEETS / f"{sheet_name(a.week)}.md"
        if not src.exists():
            try:
                src = write_sheet(a.week)
            except SheetError as e:
                print(e)
                return 1
        dst = WORK / src.name
    if dst.exists():
        mine = read_text(dst) if a.src else ""
        old = SHEET_TAG.search(mine) if a.src else None
        log = WORK / f"{dst.stem}-audit.jsonl"
        # the TA's run refuses an assessed sheet without its own first line; a weekly one it scores, with a note.
        # Blocks labelled for another sheet get no credit; when most are, the TA's run takes the copy for that sheet
        unless = ", or your TA cannot score it" if held else " (your TA's score notes it otherwise)"
        own, heads = (labels_sheet(mine), label_counts(mine)) if a.src else (None, Counter())
        odd = sorted({b.group(1) for b in ANSWER_BLOCK.finditer(mine) if (m := LABEL.match(b.group(1)))
                      and f"w{m.group(1)}{m.group(2)}" != tag.group(1)}) if a.src else []
        rest = [lab for lab in odd if not lab.startswith(f"{own}-")]           # labelled for a third sheet
        relabel = (f"{heads[own]} of its {sum(heads.values())} answer blocks are labelled {own}"
                   + (f" ({', '.join(rest)} for another sheet still)" if rest else "")
                   + f", not {tag.group(1)}: take those blocks from the sheet you downloaded (each labelled "
                   f"{tag.group(1)}-rN), or your TA cannot score it" if own and own != tag.group(1) else "")
        if old and old.group(1) != tag.group(1) and holds_requests(mine, text):
            # the downloaded sheet's requests under another sheet's first line (the weekly one pasted in, say)
            print(f"note: {shown(dst)}, with your answers, was kept, but its first line names sheet {old.group(1)}, "
                  f"not {tag.group(1)}: copy the first line back from the sheet you downloaded"
                  + (f"; also, {relabel}" if relabel else unless))
        elif old and old.group(0) != tag.group(0) and holds_requests(mine, text):
            # the same requests under another tag: the sheet reissued after an expected answer was corrected (or
            # the earlier issue of it); which is the newer, a student's run cannot tell
            print(f"note: the sheet you downloaded ({tag.group(2)}) and {shown(dst)} ({old.group(2)}) are issues of "
                  "the same sheet (the same requests); yours, with your answers, was kept"
                  + (f"; but {relabel}" if relabel else ""))
        elif old and old.group(0) != tag.group(0):   # another assessed sheet (another class's) is there
            print(f"{shown(dst)} holds another sheet ({old.group(1)} {old.group(2)}; the one you downloaded is "
                  f"{tag.group(1)} {tag.group(2)}). If it is not yours to keep, move {dst.name} and {log.name} out "
                  f"of {shown(WORK)}, then run this again; to go on with the one there:  python \"Agent Lab\\lab.py\" "
                  f"start {a.week} --from \"{shown(dst)}\". Nothing was changed. (If it is yours: a request whose "
                  "wording was changed makes it another sheet, also a note quoted straight under the wording; put a "
                  "blank line before such a note.)")
            return 1
        elif a.src and not old and holds_requests(mine, text):
            print(f"note: {shown(dst)}, with your answers, was kept, but its first line, the sheet's tag "
                  f"<!-- agent lab sheet ... -->, was deleted: copy it back from the sheet you downloaded"
                  + (f"; also, {relabel}" if relabel else unless))
        elif a.src and not old and ANSWER_BLOCK.search(mine):   # no first line, and other requests: another sheet
            print(f"{shown(dst)} has no first line (the sheet's tag) and does not hold the requests of the sheet you "
                  f"downloaded ({tag.group(1)} {tag.group(2)}). If it is not yours to keep, move {dst.name} and "
                  f"{log.name} out of {shown(WORK)}, then run this again. If it is yours, copy the first line back "
                  "from the sheet you downloaded (a request whose wording was changed makes it another sheet, also a "
                  "note quoted straight under the wording; put a blank line before such a note). Nothing was changed.")
            return 1
        elif relabel:
            print(f"note: {shown(dst)} was kept, but {relabel}")
        else:
            print(f"{shown(dst)} already exists; it was left as it is")
        if odd and not relabel:                      # a few blocks labelled for another sheet
            print(f"note: in {shown(dst)}, " + (f"{odd[0]} is labelled for another sheet and gets" if len(odd) == 1
                                                 else f"{', '.join(odd)} are labelled for another sheet and get")
                  + f" no credit: label each block of this sheet {tag.group(1)}-rN")
    else:
        shutil.copyfile(src, dst)
        print(f"wrote {shown(dst)}")
    assessed = WORK / f"week{a.week:02d}-assessed.md"
    if dst != assessed and assessed.exists():                 # plain start N after an assessed sheet
        print(f"note: {shown(assessed)} is here too. To log to it instead:  "
              f"python \"Agent Lab\\lab.py\" start {a.week} --from \"{shown(assessed)}\"")
    early = WORK / "audit.jsonl"
    if early.is_file() and not (WORK / CURRENT).exists():   # calls made before the first start: said once
        print(f"note: calls made before start are in {shown(early)}. If they were for this sheet, redo them, or "
              f"score with  --audit \"{shown(early)}\"")
    (WORK / CURRENT).write_text(dst.stem, encoding="utf-8")
    log = WORK / f"{dst.stem}-audit.jsonl"
    print(f"Tool calls made with lab.py call are now logged to {shown(log)}.\n"
          f"Next, from the RSE3010 folder:\n"
          f'  python "Agent Lab\\lab.py" tools {a.week}\n'
          f"Open {shown(dst)} and answer each request in its JSON block.\n"
          + ("" if held else f'Check it with: python "Agent Lab\\lab.py" score "{shown(dst)}"\n')
          + f"Submit {dst.name} and {log.name}.")
    return 0


def cmd_sheet(a) -> int:
    weeks = list(WEEKS) if a.week == "all" else [a.week]
    if a.check:
        bad = 0
        for w in weeks:
            d = drift(w)
            bad += bool(d)
            print(f"week {w:>2}: " + ("frozen sheet still matches the agent" if not d else f"{len(d)} to look at"))
            for line in d:
                print(f"    {line}")
        if bad:
            print("\nBefore a sheet is released, regenerate it with  sheet N --force  to pick up the agent's changes "
                  "(its tag changes when a wording or an expected answer does). After release, keep the frozen "
                  "sheet: it is still scored against the tasks it was generated from. The one exception is a wrong "
                  "expected answer: once the task is corrected, sheet N --force  scores every copy, those already "
                  "handed out included, against the corrected answer, as long as nothing else changed.")
        return 1 if bad else 0
    failed = 0
    for w in weeks:                                  # a private folder may hold tasks for some weeks only
        try:
            print(f"wrote {shown(write_sheet(w, a.phrasing, a.force))}")
        except SheetError as e:
            print(e)
            failed += 1
    return 1 if failed else 0


def cmd_key(a) -> int:
    if HELD_OUT and frozen(a.week) is None:          # a key must match a sheet that exists
        print(f"no assessed sheet for week {a.week} in this tasks folder: run  sheet {a.week}  first")
        return 1
    name = f"week{a.week:02d}-key.md"
    if a.out:
        path = Path(a.out)
        if path.is_dir() or path.suffix.lower() != ".md":         # a folder, made if need be
            path = path / name
    else:
        path = KEYS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key_text(a.week), encoding="utf-8")
    print(f"wrote {shown(path)}")
    return 0


def cmd_score(a) -> int:
    sheet = Path(a.sheet)
    if not sheet.is_file():
        print(f"no file {sheet}")
        return 1
    try:
        rec = score_sheet(sheet, Path(a.audit) if a.audit else None)
    except SheetError as e:
        print(f"{sheet.name}: {e}")
        if str(e).startswith("an assessed sheet"):       # the student can still check that each block reads
            print("Whether each block can be read (not whether it is right):")
            print("\n".join(format_check(read_text(sheet))))
        return 1
    if a.json:
        if not a.reveal:      # as the text output: no task ids, expected values or literal reader per request
            rec = {**rec, "requests": [{k: v for k, v in r.items() if k not in ("task", "why", "bad",
                                                                                "literal_reader_ok")}
                                       for r in rec["requests"]]}
        print(json.dumps(rec, indent=1, ensure_ascii=False))
    else:
        print_score(rec, a.reveal)
    return 0


def can_write(path: Path) -> str | None:
    """None if path can be written now, else why not: on Windows a file open in Excel is locked."""
    existed = path.exists()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8"):
            pass
    except OSError as e:
        return f"cannot write {path} ({e.strerror or e}): close it if Excel has it open, and run again"
    if not existed:
        path.unlink(missing_ok=True)
    return None


def write_whole(path: Path, encoding: str, write) -> str | None:
    """Write a file through a temporary copy beside it, so a failure (the file opened in Excel meanwhile) never
    leaves it half written; None, or why it could not be written."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", newline="", encoding=encoding) as fh:
            write(fh)
        os.replace(tmp, path)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return f"cannot write {path} ({e.strerror or e}): close it if Excel has it open, and run again"
    return None


def same_file(p: Path, q: Path) -> bool:
    """Two names of one file: also a short 8.3 name (GRADES~1.CSV) or a link, when both exist."""
    try:
        if os.path.exists(p) and os.path.exists(q):
            return os.path.samefile(p, q)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(q))


def filled_name(path: Path) -> Path:
    """Where the filled worksheet goes: beside it as NAME-filled.csv, or over it when it is a filled copy already
    (a second lab class's run, adding to the first run's grades)."""
    return path if path.stem.endswith("-filled") else path.with_name(path.stem + "-filled.csv")


EXTRA = "\x00extra"                                  # the cells of a worksheet row beyond its header


def read_worksheet(path: Path) -> tuple[list[str], list[dict]] | str:
    """Moodle's offline grading worksheet: its columns and rows; or why it cannot be one. A copy Excel saved with
    semicolons (where the decimal mark is a comma) is read too."""
    try:
        text = read_text(path)
    except OSError as e:
        return f"cannot read {path} ({e.strerror or e}): close it if another program has it open"
    first = text.split("\n", 1)[0]
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=";" if first.count(";") > first.count(",")
                            else ",", restkey=EXTRA)
    fields, rows = reader.fieldnames or [], list(reader)
    if "Identifier" not in fields or "Grade" not in fields:
        return f"{path.name} has no Identifier and Grade columns: is it Moodle's grading worksheet?"
    return fields, rows


def tasks_tag() -> str:
    """Under --tasks-dir, the part of a scores file's name that names the tasks folder: its name and a short hash
    of its path, so the runs for two lab classes keep their own files even when the folders share a name."""
    if not HELD_OUT:
        return ""
    d = os.path.normcase(os.path.abspath(SHEETS.parent))
    return f"-{SHEETS.parent.name}-{hashlib.sha1(d.encode('utf-8')).hexdigest()[:4]}"


def cmd_score_all(a) -> int:
    folder = Path(os.path.abspath(a.folder))         # "." has a name too
    if not folder.is_dir():
        print(f"no folder {folder}")
        return 1
    worksheet = Path(a.worksheet) if a.worksheet else None
    if worksheet and not worksheet.is_file():
        print(f"no file {worksheet}")
        return 1
    ws = read_worksheet(worksheet) if worksheet else None
    if isinstance(ws, str):                          # before the scoring, which takes a second a student
        print(ws)
        return 1
    name = f"{folder.name}{tasks_tag()}-scores.csv"  # one file per tasks folder: a run per lab class keeps its own
    if a.csv:
        out = Path(a.csv)
        if out.is_dir() or a.csv.endswith(("/", "\\")):
            out = out / name
    else:
        out = folder.parent / name
    if worksheet and (same_file(out, worksheet) or same_file(out, filled_name(worksheet))):
        print(f"--csv {out} is the worksheet or its filled copy: give the scores a file of their own")
        return 1
    for p in [out] + ([filled_name(worksheet)] if worksheet else []):
        why = can_write(p)
        if why:
            print(why)
            return 1
    subs = submissions(folder)
    if not subs:
        print(f"no submissions under {folder}")
        return 1
    hint = a.week or named_week(subs)                # which weekNN.md counts as the submitted sheet
    if hint is None and any(len(weeks_named(s)) > 1 for s in subs):
        print("a submission holds sheets of several weeks (a whole work folder uploaded?) and no other submission "
              "names one week only, so the week marked cannot be told from the names: give --week N")
        return 1
    results = []
    for s in subs:
        try:
            results.append(score_submission(s, hint))
        except Exception as e:                       # noqa: BLE001 - one bad submission must not stop the class
            results.append({**s, "rec": None, "flags": [f"could not be scored ({type(e).__name__}: {e})"]})
    # every sheet of an assignment belongs to one week; a sheet of another week is not marked
    weeks = Counter(r["rec"]["week"] for r in results if r["rec"] and r["rec"]["week"])
    week = a.week
    if not week and weeks:
        top = weeks.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            print(f"as many week {top[0][0]} sheets as week {top[1][0]} sheets: give --week to say which week the "
                  "assignment is")
            return 1
        week = top[0][0]
        if len(top) > 1:
            print(f"sheets of weeks {', '.join(str(w) for w in sorted(weeks))}: marking week {week}, the week most "
                  "sheets belong to (give --week to choose)")
    rows = []
    for i, r in enumerate(results, 1):
        rec, flags = r["rec"], list(r["flags"])
        if rec and week and rec["week"] != week:
            flags.append(f"a week {rec['week']} sheet, not week {week}: not scored" if rec["week"] else
                         "not a weekly sheet: not scored")
            rec = None
        elif rec and any(MISMATCH in f for f in rec["flags"]):
            flags.append("its requests may not be the frozen sheet's: not scored")
            rec = None
        au = rec["audit"] if rec else None
        row = {"participant": r["participant"], "name": r["name"],
               "sheet": rec and Path(rec["sheet"]).name, "week": rec and rec["week"],
               "correct": rec and rec["correct"], "out_of": rec and rec["out_of"],
               "answered": rec and rec["answered"],
               "successful_calls": au and au["successful_calls"], "reported": au and au["reported"],
               "traced": au and au["traced"], "untraced": au and "; ".join(au["untraced"]),
               # not scored: blank for the marker, as the correct count is; a log whose calls no longer run is no log
               "complete": None if rec is None else int(au["found"] and au["successful_calls"] > 0),
               "flags": "; ".join(flags)}
        rows.append(row)
        print(f"[{i}/{len(results)}] {r['name']}" + (f" ({r['participant']})" if r["participant"] else "") + ": "
              + (f"{row['correct']} of {row['out_of']}, answered {row['answered']}, "
                 f"traced {row['traced']} of {row['reported']}" if rec else "not scored")
              + (f"  ({row['flags']})" if row["flags"] else ""), flush=True)
    replaced = out.exists() and out.stat().st_size > 0

    def put(fh):
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    failed = write_whole(out, "utf-8-sig", put)
    print("\n" + (failed or f"wrote {out}" + (" (replacing an earlier copy)" if replaced else "")))
    if worksheet:
        failed = fill_worksheet(worksheet, rows, a.grade, ws) or failed
    return 1 if failed else 0


def max_grade(text: str | None) -> float | None:
    """The worksheet's Maximum Grade: 9.00, or 9,00 where Moodle writes a decimal comma."""
    s = (text or "").strip()
    s = s.replace(",", ".") if ("," in s and "." not in s) else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def fill_worksheet(path: Path, rows: list[dict], grade: str, ws=None) -> int:
    """Fill the Grade column of a Moodle offline grading worksheet, matching "Participant N" to the folder names.
    The copy is written as Moodle writes the worksheet, in UTF-8 with commas, whatever it was saved in. A submission
    not scored keeps a grade the worksheet already holds (from a run for another lab class), and is otherwise left
    blank."""
    ws = ws or read_worksheet(path)
    if isinstance(ws, str):
        print(ws)
        return 1
    fields, sheet = ws
    out = filled_name(path)
    # the filled copy an earlier run wrote, when this run was given the original worksheet again (class A marked
    # anew after class B): the grades of students this run does not mark (not in its download, or another lab
    # class's sheet) are carried over, not replaced by the original's blanks. One of this class's own students who
    # can no longer be scored is left blank: an earlier grade of theirs may be the one being corrected.
    earlier = read_worksheet(out) if out != path and out.is_file() else None
    before = {re.sub(r"\D", "", x.get("Identifier") or ""): (x.get("Grade") or "").strip()
              for x in earlier[1]} if isinstance(earlier, tuple) else {}
    by_pid = {r["participant"]: r for r in rows if r["participant"]}
    filled, kept, missing, carried, maxima = 0, [], [], [], set()
    for line in sheet:
        pid = re.sub(r"\D", "", line.get("Identifier") or "")
        r = by_pid.pop(pid, None)
        value = None if r is None else r["complete"] if grade == "complete" else r["correct"]
        if value is None:
            blank = (line.get("Grade") or "").strip() in ("", "-")
            if blank and before.get(pid, "") not in ("", "-") and (r is None or MISMATCH in r["flags"]):
                line["Grade"] = before[pid]
                carried.append(r["name"] if r else line.get("Full name") or line.get("Identifier") or pid)
            elif r is not None:
                (missing if blank else kept).append(r["name"])
            continue
        want = 1 if grade == "complete" else r["out_of"]
        top = max_grade(line.get("Maximum Grade"))
        if top is not None and want is not None and abs(top - want) > 1e-9:
            maxima.add((top, want))
        line["Grade"] = str(value)
        filled += 1
    nopid = [r["name"] for r in rows
             if not r["participant"] and (r["complete"] if grade == "complete" else r["correct"]) is not None]
    replaced = out != path and out.exists()

    def put(fh):                                     # every cell kept, also those of a row longer than the header
        w = csv.writer(fh)
        w.writerow(fields)
        w.writerows([["" if line.get(f) is None else line[f] for f in fields] + (line.get(EXTRA) or [])
                     for line in sheet])

    why = write_whole(out, "utf-8", put)
    if why:
        print(why)
        return 1
    print(f"{'updated' if out == path else 'wrote'} {out}" + (" (replacing an earlier copy)" if replaced else "")
          + f": {filled} grades ({grade})"
          + (f"; kept {len(carried)} grade{'' if len(carried) == 1 else 's'} from the earlier {out.name} (students "
             f"of another lab class, or not in this download): {', '.join(carried)}" if carried else "")
          + (f"; not scored, left blank: {', '.join(missing)}" if missing else "")
          + (f"; not scored in this run, kept the grade already in the worksheet: {', '.join(kept)}" if kept else "")
          + (f"; submissions with no row in the worksheet: {', '.join(r['name'] for r in by_pid.values())}"
             if by_pid else "")
          + (f"; scored, but no participant number in the folder name, so not filled: {', '.join(nopid)}"
             if nopid else ""))
    if maxima:
        print("WARNING: the worksheet's Maximum Grade is "
              + "; ".join(f"{t:g} where the grades are out of {w}" for t, w in sorted(maxima))
              + ". Set the assignment's maximum grade to " + " or ".join(str(w) for w in sorted({w for _, w in maxima}))
              + ", download the worksheet again and rerun: Moodle reads each grade against the assignment's maximum.")
    return 0


def cmd_review(a) -> int:
    t, label = find_task(a.task)
    if t is None:
        print(label)
        return 1
    m = LABEL.match(a.task)
    j = (frozen_phrasing(int(m.group(1))) or 0) if m else 0   # the wording the sheet was generated with
    head = f"{label}: {t.id}" if (a.solution and label != t.id) else label
    print(f"{head}  (chapter {t.chapter})\n\n> " + t.phrasings[j % len(t.phrasings)].replace("\n", "\n> ") + "\n")
    if t.naive is None and a.solution:
        print("A literal reading follows the reference plan here: this request has no trap.")
    else:
        plan = t.naive if t.naive is not None else t.scripted
        print("A literal reader made these calls:" if plan else "A literal reader made no tool call.")
        for step, out, err in run_plan(plan or []):
            print(f"  {step['tool']} {compact(step.get('args', {}), 200)}")
            print(f"    -> {'refused: ' + err if err else compact(out, 200)}")
        ans = bench.naive_agent(t, 0)
        ok, why = bench.score(t, ans)
        print(f"and answered {compact(ans, 200)}\nwhich is "
              + ("correct" if ok else "wrong: " + (why if a.solution else score_request(t, ans)["plain"])) + ".")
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
        out = RUNS / f"week{week:02d}-{meta['tasks']}-{tag}-k{a.k}-{time.strftime('%Y%m%d-%H%M')}.json"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"run": time.strftime("%Y-%m-%d %H:%M"), "meta": meta, **r}, indent=1,
                                        default=str, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"meta": meta, "overall": r["overall"], "by_set": r["by_set"],
                      "failures": r["failures"]}, indent=1, ensure_ascii=False, default=str))
    if out:
        print(f"\nwrote {shown(Path(out))}")
    return 0


def close_text(a: str, b: str, cutoff: float = 0.8) -> bool:
    """Two phrasings at least 80 per cent the same. autojunk is off: with it, difflib ignores the common characters
    of a text over 200 characters and misses a long phrasing copied with new numbers."""
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return m.real_quick_ratio() >= cutoff and m.quick_ratio() >= cutoff and m.ratio() >= cutoff


def plan_key(plan: list) -> str:
    return json.dumps([(s.get("tool"), s.get("args", {})) for s in plan or []], sort_keys=True)


def shape_problems(tasks: list[dict]) -> list[str]:
    """The fields of a student's task file that have the wrong type, in words, before anything runs on them."""
    def strs(x):
        return isinstance(x, list) and all(isinstance(s, str) for s in x)

    def plan(x):
        return isinstance(x, list) and all(isinstance(s, dict) and isinstance(s.get("tool"), str)
                                           and isinstance(s.get("args", {}), dict) for s in x)

    out = []
    for i, t in enumerate(tasks, 1):
        tid = t.get("id") if isinstance(t.get("id"), str) else f"task {i}"
        need = [("id", isinstance(t.get("id"), str), "a text"),
                ("phrasings", strs(t.get("phrasings")) and bool(t.get("phrasings")), "a list of texts"),
                ("source", isinstance(t.get("source"), str), "a text"),
                ("report", isinstance(t.get("report"), dict), "an object, key: description"),
                ("expected", isinstance(t.get("expected"), dict), "an object with a status"),
                ("scripted", plan(t.get("scripted")), 'a list of {"tool": ..., "args": {...}}'),
                ("answer", isinstance(t.get("answer"), dict), "an object")]
        if "traps" in t:
            need.append(("traps", strs(t["traps"]), "a list of texts"))
        if t.get("naive") is not None:
            need.append(("naive", plan(t["naive"]), 'a list of {"tool": ..., "args": {...}}'))
        out += [f"{tid}: {k} must be {what}" for k, ok, what in need if k in t and not ok]
        exp = t.get("expected")
        res = exp.get("result", {}) if isinstance(exp, dict) else {}
        if not isinstance(res, dict):
            out.append(f"{tid}: expected.result must be an object, key: value")
            continue
        def num(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool)

        for k, spec in res.items():
            if not (isinstance(spec, dict) and (("value" in spec and num(spec["value"]))
                                                or isinstance(spec.get("one_of"), list)
                                                or isinstance(spec.get("bool"), bool))):
                out.append(f'{tid}: expected.result.{k} must be {{"value": number, "rel": 0.02}}, {{"one_of": [...]}}'
                           f' or {{"bool": true}}, as in the book\'s task files')
            else:
                out += [f"{tid}: expected.result.{k}.{tol} must be a number, without quotes (0.02, not \"0.02\")"
                        for tol in ("rel", "abs") if tol in spec and not num(spec[tol])]
    return out


def cmd_check(a) -> int:
    path = Path(a.file)
    if not path.is_file():
        print(f"no file {path}")
        return 1
    text = read_text(path)                          # UTF-8, with or without a BOM, UTF-16 or ANSI
    try:
        data = json.loads(text)
    except ValueError as e:
        print(f"{path.name}: not valid JSON: {e}")
        return 1
    tasks: list[bench.Task] = []
    if not (isinstance(data, dict) and isinstance(data.get("tasks"), list)
            and all(isinstance(t, dict) for t in data["tasks"])):
        problems = ['the file must be {"tasks": [ {...}, {...} ]}: an object holding a list of task objects']
    elif shape_problems(data["tasks"]):
        problems = shape_problems(data["tasks"])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "student.json"           # the agent's loader reads UTF-8 only
            copy.write_text(text, encoding="utf-8")
            try:
                problems = bench.validate_task_file(copy)
                tasks = load_from(Path(tmp)) if not problems else []
            except (AttributeError, TypeError, KeyError, ValueError, IndexError) as e:
                problems = [f"a field has the wrong type or is missing ({type(e).__name__}: {e})"]
    if problems:
        print(f"{path.name}: the task file is not well formed:")
        for p in problems:
            print(f"  - {p}")
        return 1
    # compared with the book's tasks and the public sheets, never with a private --tasks-dir folder, whose own
    # tasks would otherwise be reported as copies of themselves
    public = HERE / "sheets" / "tasks"
    book = load_from(BOOK_TASK_DIR) + (load_from(public) if public.is_dir() else [])
    book_ids = {t.id for t in book}
    dups = [t.id for t in tasks if t.id in book_ids]
    book_plans = {plan_key(t.scripted): t.id for t in book if t.scripted}
    book_phr = [(p.lower(), t.id) for t in book for p in t.phrasings]
    copies = []
    for t in tasks:
        if t.scripted and plan_key(t.scripted) in book_plans:
            copies.append(f"{t.id}: the same reference plan as {book_plans[plan_key(t.scripted)]}")
            continue
        for p in t.phrasings:
            hit = next((i for x, i in book_phr if close_text(p.lower(), x)), None)
            if hit:
                copies.append(f"{t.id}: a phrasing close to {hit}")
                break
    try:
        scripted = bench.run(bench.scripted_agent, tasks, k=1, name="scripted")
        naive = bench.run(bench.naive_agent, [t for t in tasks if t.set in ("trap", "hard")], k=1, name="naive")
    except Exception as e:                          # noqa: BLE001 - a student's file must give a message, not a trace
        print(f"{path.name}: the reference plans could not be run ({type(e).__name__}: {e}). Check the answer and "
              "naive_answer objects against a task in the book's task files.")
        return 1
    naive_pass = [r["id"] for r in naive["per_task"] if r["pass_k"]]
    by_id = {t.id: t for t in tasks}
    for f in scripted["failures"]:                   # a tool that refused the plan: its reason names the argument
        try:
            note = str(bench.scripted_agent(by_id[f["id"]], 0).get("note", ""))
        except Exception:                            # noqa: BLE001 - already reported as a failure above
            note = ""
        if note.startswith("tool refused"):
            f["why"] = f["why"] + [note]
    sets = Counter(t.set for t in tasks)
    no_source = [t.id for t in tasks if len(t.source.strip()) < 10]
    makeup = [s for s in ("basic", "trap", "hard") if not sets[s]]
    print(f"{path.name}: {len(tasks)} tasks, " + ", ".join(f"{sets[s]} {s}" for s in bench.SETS))
    checks = [("task file is well formed", True, None),
              ("no id already used by the book's tasks", not dups, dups),
              ("not a copy of a book task (same plan, or a phrasing 80 per cent the same)", not copies, copies),
              ("a routine, a trap and a refusal task (basic, trap, hard)", not makeup, makeup and
               ["missing: " + ", ".join(makeup)]),
              ("the reference plan solves every task", not scripted["failures"], scripted["failures"]),
              ("a literal reader fails every trap and hard task", not naive_pass, naive_pass),
              ("every task cites where the book prints its answer", not no_source, no_source)]
    for label, ok, detail in checks:
        print(f"  [{'x' if ok else ' '}] {label}" + ("" if ok else f": {compact(detail, 300)}"))
    print("The marker still reads each source against the book and each trap for whether it is one an "
          "engineer could fall into.")
    return 0 if all(ok for _, ok, _ in checks) else 1


def week_or_all(s: str):
    """sheet's week: a number as the other commands take it (7 or 07), or all."""
    if s.strip().lower() == "all":
        return "all"
    try:
        return int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r} is not a week number (1 to 12) or all") from None


def powershell_paths(argv: list[str]) -> list[str] | str:
    """Windows PowerShell 5.1 passes a quoted path that ends in a backslash, "D:\\marking\\week 07\\", with the
    backslash taken as escaping the closing quote: D:\\marking\\week 07" , and anything after it joined on. A lone
    trailing quote is put back as the backslash it was; options joined on cannot be told apart reliably, so that
    case is said in plain words. Tool arguments (call) may hold quotes of their own and are left alone."""
    if os.name != "nt" or "call" in argv[:3]:
        return argv
    out = []
    for x in argv:
        head, quote, tail = x.partition('"')
        if quote and not tail.strip():
            out.append(head + "\\")
        elif quote:
            return (f"Windows PowerShell 5.1 read the closing quote of \"{head}\\\" as part of the path and joined "
                    f"what follows to it ({tail.strip()}). Type the path without its last backslash, \"{head}\", "
                    "and run again.")
        else:
            out.append(x)
    return out


def main(argv=None) -> int:
    global SHEETS, FROZEN, KEYS, WORK, RUNS, HELD_OUT
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    argv = powershell_paths(list(sys.argv[1:] if argv is None else argv))
    if isinstance(argv, str):
        print(argv)
        return 1
    ap = argparse.ArgumentParser(prog='python "Agent Lab/lab.py"', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks-dir", help="read tasks from this folder (held-out tasks for an assessed sheet)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("weeks")
    p = sub.add_parser("tools"); p.add_argument("week", type=int, choices=list(WEEKS))
    p = sub.add_parser("call"); p.add_argument("tool"); p.add_argument("args", nargs="*")
    p = sub.add_parser("start"); p.add_argument("week", type=int, choices=list(WEEKS))
    p.add_argument("--from", dest="src", help="a sheet downloaded from Moodle (an assessed sheet)")
    p = sub.add_parser("sheet")
    p.add_argument("week", type=week_or_all, choices=list(WEEKS) + ["all"], help="a week number, or all")
    p.add_argument("--phrasing", type=int, default=None,
                   help="which of the three phrasings to use (0, 1, 2); by default the frozen sheet's, or 0")
    p.add_argument("--check", action="store_true",
                   help="do not write: report how the agent has moved since the sheets were frozen")
    p.add_argument("--force", action="store_true",
                   help="replace a frozen sheet whose requests changed (before release only: its tag changes)")
    p = sub.add_parser("key"); p.add_argument("week", type=int, choices=list(WEEKS))
    p.add_argument("--out", help="a file, or a folder for weekNN-key.md")
    p = sub.add_parser("score"); p.add_argument("sheet")
    p.add_argument("--audit", help="the audit log; default: the sheet's name with -audit.jsonl, beside it")
    p.add_argument("--reveal", action="store_true", help="show the expected answers and the literal reader")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p = sub.add_parser("score-all"); p.add_argument("folder", help="the unzipped Moodle download")
    p.add_argument("--csv", help="where to write the scores (default: beside the folder)")
    p.add_argument("--worksheet", help="Moodle's offline grading worksheet to fill in (a copy is written)")
    p.add_argument("--week", type=int, choices=list(WEEKS),
                   help="the assignment's week (default: the week most sheets belong to)")
    p.add_argument("--grade", choices=["correct", "complete"], default="correct",
                   help="the Grade written: requests correct, or 1 for a sheet and a log with calls")
    p = sub.add_parser("review"); p.add_argument("task", help="a request label (w07-r3) or a task id")
    p.add_argument("--solution", action="store_true")
    p = sub.add_parser("bench"); p.add_argument("week", type=int, choices=list(WEEKS))
    p.add_argument("--agent", default="naive", help="scripted, naive, ollama (same as openai) or anthropic")
    p.add_argument("--k", type=int, default=3); p.add_argument("--model"); p.add_argument("--base-url")
    p.add_argument("--toolset", choices=["search", "chapter", "all"],
                   help="tools offered to a model; default search for ollama, chapter for anthropic")
    p.add_argument("--sheet", action="store_true", help="only the nine requests of the week's sheet")
    p.add_argument("--set"); p.add_argument("--out")
    p = sub.add_parser("check"); p.add_argument("file")
    a = ap.parse_args(argv)

    if a.tasks_dir:
        # held-out tasks: their sheets, frozen tasks, keys, work and runs stay in the private folder
        private = Path(a.tasks_dir).resolve()
        bench.TASK_DIR = private
        SHEETS, FROZEN, KEYS = private / "sheets", private / "sheets" / "tasks", private / "keys"
        WORK, RUNS, HELD_OUT = private / "work", private / "runs", True
    if a.cmd != "call":
        os.environ.pop("GEO_AGENT_AUDIT", None)   # re-running reference and logged calls must not log them again
    return {"weeks": cmd_weeks, "tools": cmd_tools, "call": cmd_call, "start": cmd_start, "sheet": cmd_sheet,
            "key": cmd_key, "score": cmd_score, "score-all": cmd_score_all, "review": cmd_review,
            "bench": cmd_bench, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
