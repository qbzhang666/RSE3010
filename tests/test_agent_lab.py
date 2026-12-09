"""Agent Lab (Agent Lab/lab.py): the student's commands, scoring, marking a Moodle download, held-out sheets.

Nothing here writes into the repository: the work, sheet and key folders are pointed at pytest's tmp_path.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("agent_lab", ROOT / "Agent Lab" / "lab.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

from geo_platform.agent import bench, core  # noqa: E402

NEUTRAL = ["p0_mpa=10", "a_m=3", "nu=0.25", "em_gpa=5", "phi_deg=30", "c_mpa=1"]


@pytest.fixture
def work(tmp_path, monkeypatch):
    """lab.py with its work folder in tmp_path, its globals restored afterwards, and no audit variable."""
    for name in ("SHEETS", "FROZEN", "KEYS", "WORK", "RUNS", "HELD_OUT"):
        monkeypatch.setattr(lab, name, getattr(lab, name))
    monkeypatch.setattr(bench, "TASK_DIR", bench.TASK_DIR)
    monkeypatch.setattr(lab, "WORK", tmp_path / "work")
    monkeypatch.delenv("GEO_AGENT_AUDIT", raising=False)
    return tmp_path


def fill(sheet_text: str, answers: dict[str, dict]) -> str:
    """The sheet with the JSON blocks of the given labels replaced."""
    def sub(m):
        lab_ = m.group(1)
        return (f"```json answer {lab_}\n{json.dumps(answers[lab_])}\n```" if lab_ in answers else m.group(0))
    return lab.ANSWER_BLOCK.sub(sub, sheet_text)


# ---------------------------------------------------------------------------
# call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text, value", [
    ("4.75", 4.75), ("1e3", 1000.0), ("true", True), ("salencon", "salencon"), ("[60,90,80]", [60, 90, 80]),
    ("['weathered granite','fresh granite']", ["weathered granite", "fresh granite"]),
    ("[weathered granite,fresh granite]", ["weathered granite", "fresh granite"]),   # 5.1 stripped the quotes
    ("{'name': 'relining', 'cost': 3}", {"name": "relining", "cost": 3}),
    ("[{'psm_mpa': 0.5, 'ks_mpa_per_m': 20}]", [{"psm_mpa": 0.5, "ks_mpa_per_m": 20}]),
    ('["A1-A3","A4"]', ["A1-A3", "A4"]), ("[]", []), ("weathered granite", "weathered granite"),
    ("'salencon'", "salencon"), ("None", None), ("(1,2)", [1, 2]),
])
def test_parse_value(text, value):
    assert lab.parse_value(text) == value


def test_call_logs_to_the_sheet_start_opened(work, capsys):
    assert lab.main(["start", "7"]) == 0
    assert (work / "work" / "week07.md").exists()
    assert lab.main(["call", "ccm_ground_reaction", *NEUTRAL]) == 0
    out = capsys.readouterr().out
    assert "logged to" in out and "week07-audit.jsonl" in out
    log = (work / "work" / "week07-audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 1 and json.loads(log[0])["ok"] is True
    # a refused call is logged too, and the exit code says so
    assert lab.main(["call", "ccm_ground_reaction", *[x for x in NEUTRAL if not x.startswith("nu=")], "nu=0.7"]) == 1
    assert len((work / "work" / "week07-audit.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_call_messages(work, capsys):
    assert lab.main(["call", "ccm_ground_reaction", '{p0_mpa: 16.9}']) == 1        # what 5.1 leaves of JSON
    assert "key=value" in capsys.readouterr().out
    assert lab.main(["call", "ccm_ground_reaction", "a_m=3", "a_m=4"]) == 1
    assert "given twice" in capsys.readouterr().out
    assert lab.main(["call", "ccm_ground_reacton", *NEUTRAL]) == 1
    assert "ccm_ground_reaction" in capsys.readouterr().out                         # did you mean
    assert lab.main(["call", "ccm_ground_reaction", "a_m"]) == 1
    assert "not key=value" in capsys.readouterr().out


def test_relative_audit_variable_is_taken_from_the_repository(work, monkeypatch):
    monkeypatch.setenv("GEO_AGENT_AUDIT", str(Path("Agent Lab") / "work-test-tmp" / "x.jsonl"))
    assert lab.audit_path() == lab.ROOT / "Agent Lab" / "work-test-tmp" / "x.jsonl"


# ---------------------------------------------------------------------------
# Sheets and score
# ---------------------------------------------------------------------------


def test_sheets_are_labelled_and_hide_the_task_ids():
    for w in lab.WEEKS:
        text = (lab.SHEETS / f"week{w:02d}.md").read_text(encoding="utf-8")
        tasks = lab.frozen(w)
        tag = lab.SHEET_TAG.search(text)
        assert tag and tag.group(1) == f"w{w:02d}" and tag.group(2) == lab.fingerprint(tasks)
        labels = [m.group(1) for m in lab.ANSWER_BLOCK.finditer(text)]
        assert labels == [f"w{w:02d}-r{i}" for i in range(1, len(tasks) + 1)]
        for t in tasks:
            assert t.id not in text, f"week {w} shows {t.id}"
        assert "p0_mpa=16.9 a_m=4.75" not in text                                   # no worked answer as example


def test_score_marks_the_whole_sheet(work):
    tasks = lab.frozen(7)
    log = work / "w7-audit.jsonl"
    answers = {}
    for i, t in enumerate(tasks, 1):
        if i == 9:
            continue                                     # left unanswered
        for step in t.scripted:                          # the student's calls, logged
            try:
                core.call(step["tool"], step.get("args", {}), audit=str(log))
            except core.ToolError:
                pass
        ans = bench.scripted_agent(t, 0)
        answers[f"w07-r{i}"] = {**ans, "status": " " + ans["status"].capitalize()}   # case and spaces do not count
    text = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), answers)
    text = text.replace("```json answer w07-r9", "```json answer w07-r9-removed")   # a block deleted
    text += '\n```json answer w03-r1\n{"status": "infeasible", "result": {}, "note": ""}\n```\n'
    sheet = work / "w7.md"
    sheet.write_text(text, encoding="utf-8")
    rec = lab.score_sheet(sheet, log)
    assert (rec["week"], rec["out_of"], rec["correct"]) == (7, 9, 8)
    assert rec["requests"][8]["why"] == "no answer block"
    assert any("not on this sheet" in f and "w03-r1" in f for f in rec["flags"])
    a = rec["audit"]
    assert a["found"] and a["reported"] > 0 and a["traced"] == a["reported"]
    # the plain reasons never show an expected value
    wrong = dict(answers)
    t1 = tasks[0]
    wrong["w07-r1"] = {"status": "infeasible" if t1.expected["status"] == "done" else "done", "result": {}}
    sheet.write_text(fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), wrong), encoding="utf-8")
    r1 = lab.score_sheet(sheet, log)["requests"][0]
    assert r1["plain"] == "wrong status" and "expected" in r1["why"]


def test_score_reads_utf16_and_flags_a_typed_number(work):
    tasks = lab.frozen(7)
    i, t = next((i, t) for i, t in enumerate(tasks, 1) if t.expected["status"] == "done")
    k = next(iter(t.report))
    sheet = work / "w7.md"
    text = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"),
                {f"w07-r{i}": {"status": "done", "result": {k: 12.345}, "note": ""}})
    sheet.write_bytes(text.encode("utf-16"))                       # Notepad's "Unicode"
    log = work / "w7-audit.jsonl"
    # psi, not kPa: a power-of-ten factor would let the output read back as the input (a unit change)
    core.call("constants_convert", {"value": 12.345, "from_unit": "mpa", "to_unit": "psi"}, audit=str(log))
    rec = lab.score_sheet(sheet, log)                              # the log is found beside the sheet too
    assert rec["out_of"] == 9 and rec["audit"]["reported"] == 1
    assert rec["audit"]["traced"] == 0                             # an input is not an output


def held_out_folder(work: Path, files=("c16_analytical.json", "c18_support.json"), name="private",
                    mark="x-", tweak=None) -> Path:
    """A TA's folder of held-out tasks: copies of book tasks under new ids (enough of each set for a sheet of 9)."""
    priv = work / name
    priv.mkdir()
    src = [t for f in files for t in json.loads((lab.BOOK_TASK_DIR / f).read_text(encoding="utf-8"))["tasks"]]
    keep = [dict(t, id=mark + t["id"]) for t in src]
    if tweak:
        keep = [tweak(t) for t in keep]
    (priv / "held_out.json").write_text(json.dumps({"tasks": keep}), encoding="utf-8")
    return priv


def as_student(work: Path | None = None):
    """Back to the public sheets after a --tasks-dir run (main sets the globals; the fixture restores them later)."""
    lab.SHEETS, lab.FROZEN, lab.HELD_OUT = (lab.ROOT / "Agent Lab" / "sheets",
                                            lab.ROOT / "Agent Lab" / "sheets" / "tasks", False)
    bench.TASK_DIR = lab.BOOK_TASK_DIR
    if work is not None:
        lab.WORK = work / "work"


def test_assessed_sheet_needs_the_tasks_folder(work, capsys):
    priv = held_out_folder(work)
    before = sorted(p.name for p in lab.SHEETS.iterdir())
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    sheet = priv / "sheets" / "week07-assessed.md"
    text = sheet.read_text(encoding="utf-8")
    assert "```json answer w07x-r1" in text and "Your TA scores this sheet" in text and "start 7 --from" in text
    assert sorted(p.name for p in (lab.ROOT / "Agent Lab" / "sheets").iterdir()) == before
    assert lab.main(["--tasks-dir", str(priv), "key", "7", "--out", str(priv / "keys")]) == 0
    assert (priv / "keys" / "week07-key.md").exists()
    # a student without the folder is told the TA scores it; the TA with it gets a score
    as_student()
    capsys.readouterr()
    assert lab.main(["score", str(sheet)]) == 1
    assert "TA" in capsys.readouterr().out
    assert lab.main(["--tasks-dir", str(priv), "score", str(sheet)]) == 0
    assert f"of {len(lab.frozen(7))}" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# score-all on a Moodle download
# ---------------------------------------------------------------------------


def test_score_all_and_grading_worksheet(work, capsys):
    tasks = lab.frozen(7)
    blank = (lab.SHEETS / "week07.md").read_text(encoding="utf-8")
    dl = work / "download"
    good = {f"w07-r{i}": bench.scripted_agent(t, 0) for i, t in enumerate(tasks, 1)}
    for name, pid, answers in [("Student One", "1000001", good), ("Student Two", "1000002", {})]:
        d = dl / f"{name}_{pid}_assignsubmission_file_"
        d.mkdir(parents=True)
        (d / "week07.md").write_text(fill(blank, answers), encoding="utf-8")
        if answers:
            for t in tasks:
                for step in t.scripted:
                    try:
                        core.call(step["tool"], step.get("args", {}), audit=str(d / "week07-audit.jsonl"))
                    except core.ToolError:
                        pass
    (dl / "Student Three_1000003_assignsubmission_file_week07.md").write_text(blank, encoding="utf-8")
    ws = work / "Grades.csv"
    with open(ws, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["Identifier", "Full name", "Status", "Grade", "Maximum Grade"])
        for pid, n in [("1000001", "Student One"), ("1000002", "Student Two"), ("1000003", "Student Three"),
                       ("1000004", "Student Four")]:
            w.writerow([f"Participant {pid}", n, "", "", "9.00"])
    out = work / "scores.csv"
    assert lab.main(["score-all", str(dl), "--csv", str(out), "--worksheet", str(ws)]) == 0
    rows = {r["participant"]: r for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert rows["1000001"]["correct"] == "9" and rows["1000001"]["complete"] == "1"
    assert rows["1000002"]["correct"] == "0" and "no audit log" in rows["1000002"]["flags"]
    assert rows["1000003"]["out_of"] == "9"
    filled = {r["Identifier"]: r["Grade"] for r in csv.DictReader(open(work / "Grades-filled.csv", encoding="utf-8"))}
    assert filled == {"Participant 1000001": "9", "Participant 1000002": "0", "Participant 1000003": "0",
                      "Participant 1000004": ""}


# ---------------------------------------------------------------------------
# review, key, check, titles
# ---------------------------------------------------------------------------


def test_review_takes_a_sheet_label(capsys):
    assert lab.main(["review", "w07-r1", "--solution"]) == 0
    assert lab.frozen(7)[0].id in capsys.readouterr().out
    assert lab.main(["review", "w07-r99"]) == 1


def test_check_catches_a_copied_book_task_and_bad_json(work, capsys):
    src = json.loads((lab.BOOK_TASK_DIR / "c16_analytical.json").read_text(encoding="utf-8"))
    f = work / "mine.json"
    f.write_text(json.dumps({"tasks": [dict(t, id="s-" + t["id"]) for t in src["tasks"]]}), encoding="utf-8")
    assert lab.main(["check", str(f)]) == 1
    assert "[ ] not a copy of a book task" in capsys.readouterr().out
    f.write_text('{"tasks": [', encoding="utf-8")
    assert lab.main(["check", str(f)]) == 1
    assert "not valid JSON" in capsys.readouterr().out
    f.write_text('{"tasks": [{"id": "s-1"}]}', encoding="utf-8")
    assert lab.main(["check", str(f)]) == 1
    assert "not well formed" in capsys.readouterr().out


def test_chapter_titles_match_the_book():
    if not lab.BOOK_CHAPTERS.exists():
        pytest.skip("the book's chapters are not in this copy")
    for f in sorted(lab.BOOK_CHAPTERS.glob("c[0-9][0-9]-*.tex")):
        n = str(int(f.name[1:3]))
        m = re.search(r"\\chapter(?:\[[^\]]*\])?\{([^}]*)\}", f.read_text(encoding="utf-8"))
        assert lab.CHAPTER_TITLES[n] == m.group(1).replace("--", "\u2013"), n


# ---------------------------------------------------------------------------
# Tracing reported numbers to the log
# ---------------------------------------------------------------------------


def logged_answers(week: int, log: Path, skip=()) -> dict[str, dict]:
    """The reference answers of a week's sheet, with the reference plans' calls logged as a student's would be."""
    answers = {}
    for i, t in enumerate(lab.frozen(week), 1):
        if i in skip:
            continue
        for step in t.scripted:
            try:
                core.call(step["tool"], step.get("args", {}), audit=str(log))
            except core.ToolError:
                pass
        answers[f"{lab.prefix(week)}-r{i}"] = bench.scripted_agent(t, 0)
    return answers


@pytest.mark.parametrize("week", list(lab.WEEKS))
def test_reference_answers_trace_to_their_calls(work, week):
    log = work / f"w{week}-audit.jsonl"
    sheet = work / f"w{week}.md"
    sheet.write_text(fill((lab.SHEETS / f"week{week:02d}.md").read_text(encoding="utf-8"),
                          logged_answers(week, log)), encoding="utf-8")
    rec = lab.score_sheet(sheet, log)
    assert rec["correct"] == rec["out_of"] == rec["answered"]
    assert rec["audit"]["traced"] == rec["audit"]["reported"], rec["audit"]["untraced"]


def test_trace_compares_a_value_with_outputs_under_its_own_key():
    pool = {"fos": [2.84], "pi_mpa": [0.35, 1.7], "zero": [0.0]}
    assert lab.traced(2.8, "2.8", pool, "fos")                   # the output rounded to the digits written
    assert lab.traced(350, 350, pool, "pi_mpa")                  # MPa written as kPa
    assert lab.traced(3, 3, pool, "fos")                         # 2.84 rounds to 3 ...
    assert not lab.traced(3, 3, pool, "pi_mpa")                  # ... but pi_mpa was never near 3
    assert lab.traced(1.7, 1.7, pool, "pressure")                # a key no call returned: any output
    assert not lab.traced(0, 0, {"fos": [0.3]}, "pi")            # zero is not near every small number
    assert lab.traced(0, 0, pool, "pi")                          # a zero output
    assert not lab.traced(41.7, "41.7", pool, "fos")


def test_a_malformed_audit_log_is_read_without_failing(work):
    log = work / "w7-audit.jsonl"
    core.call("constants_convert", {"value": 2, "from_unit": "mpa", "to_unit": "psi"}, audit=str(log))
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("not json\n[1, 2]\n" + json.dumps({"tool": 5, "ok": True}) + "\n"
                 + json.dumps({"tool": "constants_convert", "ok": True, "args": "value=2"}) + "\n"
                 + json.dumps({"tool": "ccm_ground_reaction", "ok": True, "args": {"p0_mpa": "x"}}) + "\n"
                 + json.dumps({"tool": "constants_convert", "ok": False, "args": {}}) + "\n")
    pool, ok, logged, failed = lab.audit_pool(log)
    assert (ok, logged, failed) == (1, 5, 3) and pool       # ok: the calls that still run


# ---------------------------------------------------------------------------
# What the student sees
# ---------------------------------------------------------------------------


def test_an_untouched_block_is_not_answered(work, capsys):
    sheet = work / "week07.md"
    shutil.copyfile(lab.SHEETS / "week07.md", sheet)
    rec = lab.score_sheet(sheet)
    assert (rec["correct"], rec["answered"]) == (0, 0)
    assert {r["plain"] for r in rec["requests"]} == {"not answered"}
    # UTF-16 without a byte-order mark (some editors) reads the same
    sheet.write_bytes(sheet.read_text(encoding="utf-8").encode("utf-16-le"))
    assert lab.score_sheet(sheet)["out_of"] == 9


def test_score_names_every_wrong_value_only_with_reveal(work, capsys):
    tasks = lab.frozen(7)
    i, t = next((i, t) for i, t in enumerate(tasks, 1)
                if t.expected["status"] == "done" and len(t.expected.get("result") or {}) >= 2)
    keys = list(t.expected["result"])
    wrong = {keys[0]: -12345.0}                                     # one wrong, the others missing
    sheet = work / "week07.md"
    sheet.write_text(fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"),
                          {f"w07-r{i}": {"status": "done", "result": wrong, "note": ""}}), encoding="utf-8")
    r = lab.score_sheet(sheet)["requests"][i - 1]
    assert r["plain"].startswith(f"wrong {keys[0]}") and all(f"missing {k}" in r["plain"] for k in keys[1:])
    assert len(r["bad"]) == len(keys)
    capsys.readouterr()
    assert lab.main(["score", str(sheet), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["requests"]
    assert all(not ({"task", "why", "bad", "literal_reader_ok"} & set(x)) for x in rows)
    assert not any(t.id in json.dumps(rows) for t in tasks)
    assert lab.main(["score", str(sheet), "--json", "--reveal"]) == 0
    assert json.loads(capsys.readouterr().out)["requests"][i - 1]["task"] == t.id


def test_review_without_solution_gives_no_answer_away(capsys):
    for i, t in enumerate(lab.frozen(7), 1):
        assert lab.main(["review", f"w07-r{i}"]) == 0
        out = capsys.readouterr().out
        assert t.id not in out and "Expected:" not in out and "Reference plan" not in out and "no trap" not in out
        assert "expected" not in out.rsplit("which is", 1)[-1]          # the reason, in plain words


def test_start_from_a_downloaded_sheet(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    dl = work / "Downloads"
    dl.mkdir()
    got = dl / "week07-assessed (1).md"                       # a browser's name for a second download
    shutil.copyfile(priv / "sheets" / "week07-assessed.md", got)
    as_student(work)
    capsys.readouterr()
    assert lab.main(["start", "6", "--from", str(got)]) == 1
    assert "week 7 sheet" in capsys.readouterr().out
    assert lab.main(["start", "7", "--from", str(got)]) == 0
    out = capsys.readouterr().out
    assert (work / "work" / "week07-assessed.md").exists() and "Check it with" not in out
    assert (work / "work" / ".current").read_text(encoding="utf-8") == "week07-assessed"
    other = dl / "notes.md"
    other.write_text("# my notes\n", encoding="utf-8")
    assert lab.main(["start", "7", "--from", str(other)]) == 1
    assert "not an Agent Lab sheet" in capsys.readouterr().out


def test_call_says_what_it_logged(work, capsys):
    assert lab.main(["call", "ccm_ground_reacton", *NEUTRAL]) == 1
    out = capsys.readouterr().out
    assert out.startswith("unknown tool ccm_ground_reacton; did you mean ccm_ground_reaction")
    assert 'lab.py" tools N' in out and "{" not in out                 # plain text, no JSON
    assert lab.main(["start", "7"]) == 0
    capsys.readouterr()
    assert lab.main(["call", "ccm_ground_reacton"]) == 1
    assert 'lab.py" tools 7' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Marking a class: what is scored, and what is not
# ---------------------------------------------------------------------------


def test_score_all_scores_the_submitted_sheet_of_the_assignment_week(work, capsys):
    dl = work / "download"
    blank7 = (lab.SHEETS / "week07.md").read_text(encoding="utf-8")
    blank6 = (lab.SHEETS / "week06.md").read_text(encoding="utf-8")
    log7 = work / "log7.jsonl"
    good = fill(blank7, logged_answers(7, log7))
    tag = lab.SHEET_TAG.search(blank7).group(0)

    def submit(name, pid, files):
        d = dl / f"{name}_{pid}_assignsubmission_file_"
        d.mkdir(parents=True)
        for fname, text in files.items():
            (d / fname).write_text(text, encoding="utf-8")

    submit("A One", "1", {"week07.md": good, "week07-audit.jsonl": log7.read_text(encoding="utf-8"),
                          "draft.md": blank7})
    submit("B Two", "2", {"draft.md": good, "copy.md": good})          # neither has the name start gave it
    submit("C Three", "3", {"week06.md": blank6})                       # another week's sheet
    submit("D Four", "4", {"week07.md": blank7})
    submit("E Five", "5", {"week07.md": good.replace(tag, tag[:-12] + "deadbeef -->")})   # not the frozen sheet
    submit("F Six", "6", {"week07-audit.jsonl": "not json\n"})
    out = work / "scores.csv"
    assert lab.main(["score-all", str(dl), "--csv", str(out)]) == 0
    assert "marking week 7" in capsys.readouterr().out
    rows = {r["participant"]: r for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert rows["1"]["correct"] == "9" and "chose week07.md" in rows["1"]["flags"]
    assert rows["1"]["traced"] == rows["1"]["reported"] != "0"
    assert rows["2"]["correct"] == "" and "none is named week07.md: not scored" in rows["2"]["flags"]
    assert rows["3"]["correct"] == "" and "a week 6 sheet, not week 7: not scored" in rows["3"]["flags"]
    assert (rows["4"]["correct"], rows["4"]["answered"]) == ("0", "0")
    assert rows["5"]["correct"] == "" and "not scored" in rows["5"]["flags"]
    assert rows["6"]["correct"] == "" and "no sheet with answer blocks" in rows["6"]["flags"]
    # the week can be given: then the week 7 sheets are the ones not scored
    assert lab.main(["score-all", str(dl), "--csv", str(out), "--week", "6"]) == 0
    rows = {r["participant"]: r for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert rows["3"]["correct"] == "0" and "not week 6" in rows["4"]["flags"]
    assert "none is named week06.md" in rows["1"]["flags"]             # two sheets, neither week 6's


def test_assessed_sheet_of_another_class_is_not_scored(work, capsys):
    a, b = held_out_folder(work, name="class_a"), held_out_folder(work, name="class_b", mark="y-")
    assert lab.main(["--tasks-dir", str(b), "sheet", "7"]) == 0
    assert lab.main(["--tasks-dir", str(a), "sheet", "7"]) == 0
    sheet = a / "sheets" / "week07-assessed.md"
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(b), "score", str(sheet)]) == 1
    assert "another lab class" in capsys.readouterr().out
    assert lab.main(["--tasks-dir", str(a), "score", str(sheet)]) == 0
    dl = work / "download" / "A One_1_assignsubmission_file_"
    dl.mkdir(parents=True)
    shutil.copyfile(sheet, dl / "week07-assessed.md")
    out = work / "scores.csv"
    assert lab.main(["--tasks-dir", str(b), "score-all", str(dl.parent), "--csv", str(out)]) == 0
    row = next(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert row["correct"] == "" and "another lab class" in row["flags"] and "not scored" in row["flags"]


def test_a_short_held_out_set_writes_no_sheet(work, capsys):
    priv = held_out_folder(work, files=("c16_analytical.json",))
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 1
    assert "short of" in capsys.readouterr().out
    assert not (priv / "sheets" / "week07-assessed.md").exists()


@pytest.mark.parametrize("maximum, warned", [("9.00", False), ("100.00", True)])
def test_worksheet_maximum_grade_and_an_excel_saved_worksheet(work, capsys, maximum, warned):
    dl = work / "download"
    d = dl / "Zoë Ångström_1000001_assignsubmission_file_"
    d.mkdir(parents=True)
    (d / "week07.md").write_text((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), encoding="utf-8")
    ws = work / "Grades.csv"
    with open(ws, "w", newline="", encoding="cp1252") as fh:      # Excel's "CSV (Comma delimited)" on Windows
        w = csv.writer(fh)
        w.writerow(["Identifier", "Full name", "Status", "Grade", "Maximum Grade"])
        w.writerow(["Participant 1000001", "Zoë Ångström", "", "", maximum])
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv"), "--worksheet", str(ws)]) == 0
    out = capsys.readouterr().out
    assert ("WARNING" in out) == warned
    filled = list(csv.DictReader(open(work / "Grades-filled.csv", encoding="utf-8")))
    assert filled[0]["Full name"] == "Zoë Ångström" and filled[0]["Grade"] == "0"
    assert lab.main(["score-all", str(dl), "--worksheet", str(work / "missing.csv")]) == 1


# ---------------------------------------------------------------------------
# check (a student's own tasks)
# ---------------------------------------------------------------------------


def test_check_reads_a_bom_and_survives_malformed_tasks(work, capsys):
    src = json.loads((lab.BOOK_TASK_DIR / "c16_analytical.json").read_text(encoding="utf-8"))
    f = work / "mine.json"
    f.write_text(json.dumps({"tasks": [dict(t, id="s-" + t["id"]) for t in src["tasks"]]}), encoding="utf-8-sig")
    assert lab.main(["check", str(f)]) == 1
    assert "[ ] not a copy of a book task" in capsys.readouterr().out                # read past the BOM
    for bad in ('{"tasks": [1, 2]}', '[]', '{"tasks": [{"id": 5, "phrasings": "one", "expected": [],'
                                           ' "scripted": {"tool": 1}, "set": ["basic"]}]}'):
        f.write_text(bad, encoding="utf-8")
        assert lab.main(["check", str(f)]) == 1
        out = capsys.readouterr().out
        assert "not well formed" in out or "must be" in out, bad


def test_check_with_the_tasks_folder_compares_with_the_book_only(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "check", str(priv / "held_out.json")]) == 1
    out = capsys.readouterr().out
    assert "as x-" not in out and "to x-" not in out                  # not a copy of itself
    assert "[x] no id already used by the book's tasks" in out          # its own ids are not taken for book ids
    assert "[ ] not a copy of a book task" in out                       # but it is a copy of the book's c16


def test_a_long_phrasing_with_new_numbers_is_still_a_copy():
    t = max((t for t in bench.load_tasks()), key=lambda t: max(len(p) for p in t.phrasings))
    p = max(t.phrasings, key=len)
    assert len(p) > 200
    q = re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), p)
    assert lab.close_text(p.lower(), q.lower())
    assert not lab.close_text(p.lower(), "an entirely different request about a shaft lining in clay")


# ---------------------------------------------------------------------------
# Second review: reading what students write, and marking per class
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw, value", [("41.7 mm", 41.7), ("~0.29", 0.29), (".29", 0.29), ("1.0E+05", 1e5),
                                        ("-3e-2", -0.03), ("1,234.5", 1234.5), ("GC3", None), ("EN 1997-1", None),
                                        ("Hoek-Diederichs (2006)", None), (True, None), (12, 12.0)])
def test_number_reads_a_value_not_a_label(raw, value):
    assert lab.number(raw) == value


def test_hand_edited_blocks_are_read_and_noted(work):
    tasks = lab.frozen(7)
    log = work / "w7-audit.jsonl"
    answers = logged_answers(7, log)
    text = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), answers)
    j = {lab_: json.dumps(answers[lab_]) for lab_ in answers}
    text = text.replace(f"```json answer w07-r1\n{j['w07-r1']}\n```",
                        f"```json answer w07-r1\n{j['w07-r1'][:-1]},}}\n```")               # a trailing comma
    text = text.replace(j["w07-r3"], j["w07-r3"].replace('"status"', "\u201cstatus\u201d"))  # curly quotes
    text = text.replace(f"```json answer w07-r5\n{j['w07-r5']}\n```", f"```json answer w07-r5\n{j['w07-r5']}\n")
    i8, t8 = 8, tasks[7]                                                     # a refusal, written loosely
    loose = {"infeasible": "Infeasible.", "needs_clarification": "Needs clarification"}[t8.expected["status"]]
    text = text.replace(j["w07-r8"], json.dumps({**answers["w07-r8"], "status": loose}))
    sheet = work / "w7.md"
    sheet.write_text(text, encoding="utf-8")
    rec = lab.score_sheet(sheet, log)
    assert rec["correct"] == 9, [(r["label"], r["why"]) for r in rec["requests"] if not r["ok"]]
    notes = " | ".join(rec["flags"])
    assert "w07-r1: read after removing a trailing comma" in notes
    assert "w07-r3: read after straightening its quotes" in notes
    assert "w07-r5: text after its JSON" in notes and "w07-r6" not in notes
    assert rec["audit"]["traced"] == rec["audit"]["reported"]


def test_a_block_with_values_but_no_status(work):
    t = lab.frozen(7)[0]
    sheet = work / "week07.md"
    sheet.write_text(fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"),
                          {"w07-r1": {"status": "", "result": {k: 1.0 for k in t.report}, "note": "x"}}),
                     encoding="utf-8")
    r = lab.score_sheet(sheet)["requests"][0]
    assert (r["ok"], r["answered"], r["plain"]) == (False, False, "no status given (values are scored only with one)")


def test_another_class_with_the_same_ids_but_other_numbers_is_told_apart(work, capsys):
    def tweak(t):                                    # class B: the same ids, one request's numbers changed
        if t["id"] == "x-c16-gsi30-plastic-radius-units":
            t = {**t, "phrasings": [p.replace("4.75", "5.25") for p in t["phrasings"]]}
        return t
    a = held_out_folder(work, name="class_a")
    b = held_out_folder(work, name="class_b", tweak=tweak)
    assert lab.main(["--tasks-dir", str(a), "sheet", "7"]) == 0
    assert lab.main(["--tasks-dir", str(b), "sheet", "7"]) == 0
    ids = lambda p: [t["id"] for t in json.loads((p / "sheets" / "tasks" / "week07.json").read_text("utf-8"))["tasks"]]
    assert ids(a) == ids(b)                                                   # the case the old check missed
    sheet = a / "sheets" / "week07-assessed.md"
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(b), "score", str(sheet)]) == 1
    assert "another lab class" in capsys.readouterr().out
    # and an assessed sheet whose tag line was deleted cannot be checked, so it is not scored
    cut = work / "cut.md"
    cut.write_text(sheet.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    assert lab.main(["--tasks-dir", str(a), "score", str(cut)]) == 1
    assert "tag, was deleted" in capsys.readouterr().out


def test_an_assessed_sheet_can_be_checked_for_format_by_the_student(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    text = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    text = text.replace('"status": ""', '"status": "done",', 1)                # a block that cannot be read
    mine = work / "week07-assessed.md"
    mine.write_text(text, encoding="utf-8")
    as_student(work)
    capsys.readouterr()
    assert lab.main(["score", str(mine)]) == 1
    out = capsys.readouterr().out
    assert "TA" in out and "w07x-r1  cannot be read" in out and "w07x-r2  not answered" in out
    assert "x-c16" not in out and "expected" not in out


def make_submission(dl: Path, name: str, pid: str, files: dict[str, str]) -> Path:
    d = dl / f"{name}_{pid}_assignsubmission_file_"
    d.mkdir(parents=True)
    for fname, text in files.items():
        (d / fname).write_text(text, encoding="utf-8")
    return d


def worksheet(path: Path, people, maximum="9.00", grades=None):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["Identifier", "Full name", "Status", "Grade", "Maximum Grade"])
        for pid, n in people:
            w.writerow([f"Participant {pid}", n, "", (grades or {}).get(pid, ""), maximum])


def grades_of(path: Path) -> dict[str, str]:
    return {r["Identifier"]: r["Grade"] for r in csv.DictReader(open(path, encoding="utf-8"))}


def test_score_all_leaves_what_it_did_not_score_blank_and_reads_the_submission(work, capsys):
    dl = work / "download"
    blank7 = (lab.SHEETS / "week07.md").read_text(encoding="utf-8")
    log7 = work / "log7.jsonl"
    good = fill(blank7, logged_answers(7, log7))
    logtext = log7.read_text(encoding="utf-8")
    make_submission(dl, "A One", "1", {"week07.md": good, "week07-audit.jsonl": logtext})
    make_submission(dl, "B Two", "2", {"week06.md": (lab.SHEETS / "week06.md").read_text(encoding="utf-8"),
                                       "week06-audit.jsonl": logtext})                  # another week
    make_submission(dl, "C Three", "3", {"week07.md": blank7, "draft.md": good,           # the answers in a copy
                                         "week07-audit.jsonl": logtext})
    make_submission(dl, "D Four", "4", {"week07.md": good, "week07-audit.jsonl":         # a log edited by hand
                                        json.dumps({"tool": "ccm_ground_reaction", "ok": True, "args": {"a_m": -1}})})
    make_submission(dl, "E Five", "5", {"week07.zip": "PK"})                              # not a sheet at all
    for cls in ("Lab 1", "Lab 2"):                                                      # same-named subfolders
        d = dl / cls / "sheets"
        d.mkdir(parents=True)
        (d / "week07.md").write_text(good, encoding="utf-8")
    ws = work / "Grades.csv"
    worksheet(ws, [(str(i), n) for i, n in enumerate(["A One", "B Two", "C Three", "D Four", "E Five"], 1)],
              maximum="1,00")                                                           # a decimal comma
    out = work / "out"
    out.mkdir()                                                                         # --csv given a folder
    assert lab.main(["score-all", str(dl), "--csv", str(out), "--worksheet", str(ws), "--grade", "complete"]) == 0
    printed = capsys.readouterr().out
    assert "WARNING" not in printed
    rows = {r["name"]: r for r in csv.DictReader(open(out / "download-scores.csv", encoding="utf-8-sig"))}
    assert rows["A One"]["complete"] == "1"
    assert rows["B Two"]["complete"] == "" and "not week 7: not scored" in rows["B Two"]["flags"]
    assert rows["C Three"]["complete"] == "" and "week07.md is unanswered but draft.md is answered" in \
        rows["C Three"]["flags"]
    assert rows["D Four"]["complete"] == "0" and "no longer run" in rows["D Four"]["flags"]
    assert "week07.zip" in rows["E Five"]["flags"]
    assert {"Lab 1/sheets", "Lab 2/sheets"} <= set(rows)
    assert grades_of(work / "Grades-filled.csv") == {"Participant 1": "1", "Participant 2": "", "Participant 3": "",
                                                    "Participant 4": "0", "Participant 5": ""}


def test_score_all_asks_for_the_week_on_a_tie(work, capsys):
    dl = work / "download"
    make_submission(dl, "A One", "1", {"week07.md": (lab.SHEETS / "week07.md").read_text(encoding="utf-8")})
    make_submission(dl, "B Two", "2", {"week06.md": (lab.SHEETS / "week06.md").read_text(encoding="utf-8")})
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv")]) == 1
    assert "give --week" in capsys.readouterr().out
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv"), "--week", "6"]) == 0


def test_score_all_refuses_to_start_when_it_cannot_write(work, capsys):
    dl = work / "download"
    make_submission(dl, "A One", "1", {"week07.md": (lab.SHEETS / "week07.md").read_text(encoding="utf-8")})
    ws = work / "Grades.csv"
    worksheet(ws, [("1", "A One")])
    (work / "Grades-filled.csv").mkdir()                     # stands in for a file Excel holds open
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv"), "--worksheet", str(ws)]) == 1
    out = capsys.readouterr().out
    assert "cannot write" in out and "[1/1]" not in out      # before any scoring


def test_two_lab_classes_marked_into_one_worksheet(work, capsys):
    def tweak(t):
        return {**t, "phrasings": [p + " " for p in t["phrasings"]]}         # class B: its own task set
    a, b = held_out_folder(work, name="class_a"), held_out_folder(work, name="class_b", tweak=tweak)
    for p in (a, b):
        assert lab.main(["--tasks-dir", str(p), "sheet", "7"]) == 0
    dl = work / "download"
    make_submission(dl, "A One", "1", {"week07-assessed.md": (a / "sheets" / "week07-assessed.md").read_text("utf-8")})
    make_submission(dl, "B Two", "2", {"week07-assessed.md": (b / "sheets" / "week07-assessed.md").read_text("utf-8"),
                                       "week07.md": (lab.ROOT / "Agent Lab" / "sheets" / "week07.md").read_text("utf-8")})
    ws = work / "Grades.csv"
    worksheet(ws, [("1", "A One"), ("2", "B Two")], grades={"2": "-"})
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0
    assert grades_of(work / "Grades-filled.csv") == {"Participant 1": "0", "Participant 2": "-"}
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(b), "score-all", str(dl), "--worksheet", str(work / "Grades-filled.csv")]) == 0
    out = capsys.readouterr().out
    assert "kept the grade already in the worksheet: A One" in out and "updated" in out
    assert grades_of(work / "Grades-filled.csv") == {"Participant 1": "0", "Participant 2": "0"}   # B: the assessed one
    assert len(list(work.glob("download-class_a-????-scores.csv"))) == 1
    assert len(list(work.glob("download-class_b-????-scores.csv"))) == 1


def test_held_out_key_and_sheet_all(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "key", "7"]) == 1
    assert "run  sheet 7  first" in capsys.readouterr().out
    assert lab.main(["--tasks-dir", str(priv), "sheet", "all"]) == 1         # only week 7 can be made
    out = capsys.readouterr().out
    assert "week 1: the held-out tasks are short" in out and "week07-assessed.md" in out
    assert (priv / "sheets" / "week07-assessed.md").exists()


def test_start_points_to_an_assessed_sheet_already_there(work, capsys):
    (work / "work").mkdir()
    (work / "work" / "week07-assessed.md").write_text("x", encoding="utf-8")
    assert lab.main(["start", "7"]) == 0
    assert 'start 7 --from "' in capsys.readouterr().out


def test_call_messages_for_slips(work, capsys, monkeypatch):
    assert lab.main(["call", "ccm_ground_reaction", "p0_mpa=16,9"]) == 1
    assert "decimal point" in capsys.readouterr().out
    # a log that cannot be written is said so
    blocker = work / "afile"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("GEO_AGENT_AUDIT", str(blocker / "x.jsonl"))
    assert lab.main(["call", "ccm_ground_reaction", *NEUTRAL]) == 0
    assert "(NOT logged:" in capsys.readouterr().out


def test_check_names_fields_of_the_wrong_type(work, capsys):
    src = json.loads((lab.BOOK_TASK_DIR / "c16_analytical.json").read_text(encoding="utf-8"))["tasks"][0]
    t = dict(src, id="s-1", source=None)
    t["expected"] = {**t["expected"], "result": {k: 11.17 for k in (t["expected"].get("result") or {"rp_m": 0})}}
    f = work / "mine.json"
    f.write_text(json.dumps({"tasks": [t]}), encoding="utf-8")
    assert lab.main(["check", str(f)]) == 1
    out = capsys.readouterr().out
    assert "s-1: source must be a text" in out and 'must be {"value": number' in out and "Traceback" not in out


# ---------------------------------------------------------------------------
# Third review: what the second round's fixes left or caused
# ---------------------------------------------------------------------------


def test_the_trace_reads_a_value_as_the_scorer_does(work):
    log = work / "w7-audit.jsonl"
    answers = logged_answers(7, log)
    rp = answers["w07-r1"]["result"]["rp_m"]
    answers["w07-r1"]["result"]["rp_m"] = f"rp = {rp}"                # credited by the scorer, so traced too
    answers["w07-r3"]["result"]["usm_mm"] = "approx. 987.65"            # typed by hand: wrong, and not traced
    sheet = work / "w7.md"
    sheet.write_text(fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), answers), encoding="utf-8")
    rec = lab.score_sheet(sheet, log)
    a = rec["audit"]
    assert rec["requests"][0]["ok"] and a["reported"] == 12 and a["traced"] == 11
    assert a["untraced"] == ["w07-r3 usm_mm = approx. 987.65"]
    assert lab.number("−13.7") == -13.7 and lab.number("0,29") == 0.29 and lab.decimals("0,29") == 2


def test_lenient_reading_keeps_what_the_student_wrote():
    ans, note = lab.read_block('{"status": "done", "result": {}, "note": "the “retention” role",}')
    assert ans["note"] == "the “retention” role" and note == "read after removing a trailing comma"
    ans, note = lab.read_block('{"status": "done"}\n{"status": "infeasible"}')
    assert ans["status"] == "infeasible" and note == "two JSON objects in the block: the last with a status was read"
    assert lab.norm_status(" Needs-Clarification. ") == lab.norm_status("needs clarification") == "needs_clarification"


def test_two_blocks_for_one_request_and_a_brace_on_the_label_line(work):
    log = work / "w7-audit.jsonl"
    answers = logged_answers(7, log)
    blank = (lab.SHEETS / "week07.md").read_text(encoding="utf-8")
    text = fill(blank, answers)
    template = re.search(r"```json answer w07-r3\n.*?```", blank, re.S).group(0)
    mine = f"```json answer w07-r3\n{json.dumps(answers['w07-r3'])}\n```"
    text = text.replace(mine, mine + "\n\n" + template)                 # the template pasted again after it
    text = text.replace("```json answer w07-r6\n", "```json answer w07-r6 ")   # the JSON on the label line
    sheet = work / "w7.md"
    sheet.write_text(text, encoding="utf-8")
    rec = lab.score_sheet(sheet, log)
    assert rec["correct"] == 9, [(r["label"], r["why"]) for r in rec["requests"] if not r["ok"]]
    assert "w07-r3 has 2 blocks: the answered one counts" in rec["flags"]


def test_unreadable_and_missing_blocks_reach_the_marker(work, capsys):
    log7 = work / "log7.jsonl"
    answers = logged_answers(7, log7)
    text = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), answers)
    text = text.replace(json.dumps(answers["w07-r4"]), json.dumps(answers["w07-r4"])[:-1])   # its closing brace
    text = re.sub(r"```json answer w07-r5\n.*?```\n", "", text, flags=re.S)                  # the block deleted
    lines = lab.format_check(text)
    assert any("w07-r5  no answer block" in x for x in lines) and any("w07-r4  cannot be read" in x for x in lines)
    dl = work / "download"
    make_submission(dl, "A One", "1", {"week07.md": text, "week07-audit.jsonl": log7.read_text(encoding="utf-8")})
    out = work / "s.csv"
    assert lab.main(["score-all", str(dl), "--csv", str(out), "--week", "7"]) == 0
    (row,) = csv.DictReader(open(out, encoding="utf-8-sig"))
    assert (row["correct"], row["answered"]) == ("7", "7")
    assert "w07-r4: invalid JSON" in row["flags"] and "w07-r5: no answer block" in row["flags"]


def test_rebuilding_a_released_sheet_needs_force(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    sheet = priv / "sheets" / "week07-assessed.md"

    def tag():
        return lab.SHEET_TAG.search(sheet.read_text(encoding="utf-8")).group(0)
    first = tag()
    f = priv / "held_out.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    for t in data["tasks"]:
        t["source"] = t["source"] + " (checked)"                       # not shown to students: the tag stays
    f.write_text(json.dumps(data), encoding="utf-8")
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0 and tag() == first
    for t in data["tasks"]:
        t["phrasings"] = [p + " Please." for p in t["phrasings"]]      # shown to students: the tag would change
    f.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 1
    assert "--force" in capsys.readouterr().out and tag() == first
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--force"]) == 0 and tag() != first


def test_score_all_takes_the_marked_weeks_sheet_from_a_whole_work_folder(work, capsys):
    dl = work / "download"
    log7, log6 = work / "log7.jsonl", work / "log6.jsonl"
    good7 = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), logged_answers(7, log7))
    good6 = fill((lab.SHEETS / "week06.md").read_text(encoding="utf-8"), logged_answers(6, log6))
    make_submission(dl, "A One", "1", {"week06.md": good6, "week06-audit.jsonl": log6.read_text(encoding="utf-8"),
                                       "week07.md": good7, "week07-audit.jsonl": log7.read_text(encoding="utf-8")})
    make_submission(dl, "B Two", "2", {"week06.md": good6, "week07 (1).md": good7})   # Moodle renamed a re-upload
    make_submission(dl, "C Three", "3", {"week07.md": good7})
    make_submission(dl, "D Four", "4", {"week07.md": good7})
    out = work / "s.csv"
    for extra in ([], ["--week", "7"]):
        assert lab.main(["score-all", str(dl), "--csv", str(out), *extra]) == 0
        rows = {r["participant"]: r for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
        assert rows["1"]["correct"] == "9" and "chose week07.md" in rows["1"]["flags"]
        assert rows["2"]["correct"] == "9" and "chose week07 (1).md" in rows["2"]["flags"]


def test_score_all_keeps_the_worksheet_safe(work, capsys, monkeypatch):
    dl = work / "download"
    log7 = work / "log7.jsonl"
    good7 = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), logged_answers(7, log7))
    make_submission(dl, "A One", "1", {"week07.md": good7, "week07-audit.jsonl": log7.read_text(encoding="utf-8")})
    ws = work / "Grades.csv"
    worksheet(ws, [("1", "A One")])
    before = ws.read_bytes()
    capsys.readouterr()
    assert lab.main(["score-all", str(dl), "--csv", str(ws), "--worksheet", str(ws)]) == 1
    assert "a file of their own" in capsys.readouterr().out and ws.read_bytes() == before
    # a copy Excel saved with semicolons and a decimal comma, with a row longer than its header
    ws2 = work / "Grades2.csv"
    ws2.write_text("Identifier;Full name;Grade;Maximum Grade\nParticipant 1;A One;;9,00;stray\n", encoding="cp1252")
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv"), "--worksheet", str(ws2)]) == 0
    assert "WARNING" not in capsys.readouterr().out
    rows = list(csv.reader(open(work / "Grades2-filled.csv", encoding="utf-8")))
    assert rows[1] == ["Participant 1", "A One", "9", "9,00", "stray"]
    # run inside the download folder, and --csv naming a folder not made yet
    monkeypatch.chdir(dl)
    assert lab.main(["score-all", ".", "--csv", str(work / "newdir") + os.sep]) == 0
    assert (work / "newdir" / "download-scores.csv").is_file()
    assert lab.main(["score-all", "."]) == 0 and (work / "download-scores.csv").is_file()


def test_start_from_another_assessed_sheet_is_refused(work, capsys):
    def tweak(t):
        return {**t, "phrasings": [p + " (class B)" for p in t["phrasings"]]}
    a, b = held_out_folder(work, name="class_a"), held_out_folder(work, name="class_b", tweak=tweak)
    for p in (a, b):
        assert lab.main(["--tasks-dir", str(p), "sheet", "7"]) == 0
    as_student(work)
    assert lab.main(["start", "7", "--from", str(a / "sheets" / "week07-assessed.md")]) == 0
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(b / "sheets" / "week07-assessed.md")]) == 1
    assert "holds another sheet" in capsys.readouterr().out
    assert lab.main(["start", "7", "--from", str(a / "sheets" / "week07-assessed.md")]) == 0   # the same one: kept


def test_calls_made_before_start_are_pointed_to(work, capsys):
    assert lab.main(["call", "ccm_ground_reaction", *NEUTRAL]) == 0
    assert (work / "work" / "audit.jsonl").is_file()
    capsys.readouterr()
    assert lab.main(["start", "7"]) == 0
    assert "calls made before start" in capsys.readouterr().out
    assert lab.main(["score", str(work / "work" / "week07.md")]) == 0
    out = capsys.readouterr().out
    assert "No audit log" in out and "Calls were logged to" in out and "--audit" in out


def test_a_list_without_brackets_is_told_to_use_them(work, capsys):
    assert lab.main(["call", "rqd_core_run", "pieces_mm=300,80,150", "run_length_m=1"]) == 1
    out = capsys.readouterr().out
    assert "square brackets" in out and '"pieces_mm=[300,80,150]"' in out


def test_check_shows_why_a_tool_refused_the_plan(work, capsys):
    src = json.loads((lab.BOOK_TASK_DIR / "c16_analytical.json").read_text(encoding="utf-8"))["tasks"]
    t = json.loads(json.dumps(next(x for x in src if x["id"] == "c16-gsi30-plastic-radius-units")))
    t["id"] = "s-2"
    for s in t["scripted"]:
        if s["tool"] == "ccm_ground_reaction":
            s["args"]["nu"] = 0.7
    f = work / "mine.json"
    f.write_text(json.dumps({"tasks": [t]}), encoding="utf-8")
    assert lab.main(["check", str(f)]) == 1
    assert "tool refused" in capsys.readouterr().out
    k = next(iter(t["expected"]["result"]))
    t["expected"]["result"][k]["rel"] = "0.03"
    f.write_text(json.dumps({"tasks": [t]}), encoding="utf-8")
    assert lab.main(["check", str(f)]) == 1
    assert f"expected.result.{k}.rel must be a number" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Fourth review: re-uploads, corrections after release, and blocks as students leave them
# ---------------------------------------------------------------------------


def test_a_file_moodle_renamed_on_upload(work, capsys):
    dl = work / "download"
    log7 = work / "log7.jsonl"
    answers = logged_answers(7, log7)
    blank = (lab.SHEETS / "week07.md").read_text(encoding="utf-8")
    half = fill(blank, dict(list(answers.items())[:4]))
    good = fill(blank, answers)
    full_log = log7.read_text(encoding="utf-8")
    make_submission(dl, "A One", "1", {"week07.md": half, "week07 (1).md": good, "week07-audit.jsonl": full_log})
    make_submission(dl, "B Two", "2", {"week07.md": good, "week07-audit.jsonl": full_log.splitlines()[0] + "\n",
                                       "week07-audit (1).jsonl": full_log})            # the log uploaded again
    make_submission(dl, "C Three", "3", {"week07.md": good, "week06-audit.jsonl": full_log})   # another week's log
    out = work / "s.csv"
    assert lab.main(["score-all", str(dl), "--csv", str(out), "--week", "7", "--grade", "complete"]) == 0
    rows = {r["participant"]: r for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert rows["1"]["correct"] == "" and "Moodle numbers a file uploaded again" in rows["1"]["flags"]
    assert rows["2"]["correct"] == "9" and rows["2"]["traced"] == rows["2"]["reported"]
    assert "used week07-audit (1).jsonl" in rows["2"]["flags"]
    assert rows["3"]["complete"] == "0" and "no audit log (submitted: week06-audit.jsonl)" in rows["3"]["flags"]


def test_format_check_shows_the_block_the_ta_scores_and_a_missing_tag(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    blank = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    assert "the first line of this file" in blank
    template = re.search(r"```json answer w07x-r2\n.*?```", blank, re.S).group(0)
    text = blank.replace(template, template + "\n\n" + template.replace('"status": ""', '"status": "infeasible"'))
    assert "  w07x-r2  read  (2 blocks: the answered one counts)" in lab.format_check(text)
    cut = re.sub(r"```json answer w07x-r5\n.*?```\n", "", text.split("\n", 1)[1], flags=re.S)
    lines = lab.format_check(cut)
    assert "WARNING" in lines[0] and "first line" in lines[0]
    assert any("w07x-r5  no answer block" in x for x in lines) and any("w07x-r2  read" in x for x in lines)
    mine = work / "mine.md"
    mine.write_text(cut, encoding="utf-8")
    as_student(work)
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(mine)]) == 1
    assert "Copy it back from the sheet you downloaded" in capsys.readouterr().out


def test_the_template_and_the_answer_in_one_block_and_an_unquoted_decimal_comma():
    ans, note = lab.read_block('{"status": "", "result": {"rp_m": null}, "note": ""}\n'
                               '{"status": "done", "result": {"rp_m": 11.17}, "note": "x"}')
    assert ans["status"] == "done" and note == "two JSON objects in the block: the one with a status was read"
    ans, note = lab.read_block('{"status": "done", "result": {"rp_m": 11,17, "u_mm": 0,089}, "note": ""}')
    assert ans["result"] == {"rp_m": "11,17", "u_mm": "0,089"}
    assert note == "read after quoting a number written with a comma"
    assert bench._num(ans["result"]["rp_m"]) == 11.17 and bench._num(ans["result"]["u_mm"]) == 0.089
    ans, note = lab.read_block('{"status": “done”, "result": {"rp_m": 11,17,}, "note": "",}')
    assert ans["status"] == "done" and note == ("read after straightening its quotes, quoting a number written with "
                                                "a comma and removing a trailing comma")


def test_a_corrected_answer_after_release_keeps_the_copies_handed_out(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    handed = work / "week07-assessed.md"                     # a copy a student already has
    shutil.copyfile(priv / "sheets" / "week07-assessed.md", handed)
    frozen_file = priv / "sheets" / "tasks" / "week07.json"
    on_sheet = [t["id"] for t in json.loads(frozen_file.read_text(encoding="utf-8"))["tasks"]]
    f = priv / "held_out.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    t = next(x for x in data["tasks"] if x["id"] in on_sheet
             and any("value" in s for s in (x["expected"].get("result") or {}).values()))
    k = next(k for k, s in t["expected"]["result"].items() if "value" in s)
    t["expected"]["result"][k]["rel"] = 0.05                 # a tolerance found too tight after release
    f.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 1
    assert "only expected answers differ" in capsys.readouterr().out
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--force"]) == 0
    fz = json.loads(frozen_file.read_text(encoding="utf-8"))
    assert fz["accepts"] and fz["fingerprint"] not in fz["accepts"]
    assert lab.main(["--tasks-dir", str(priv), "score", str(handed)]) == 0     # still scored, by the new answers
    for x in data["tasks"]:                                  # a change the student would see: another sheet
        x["phrasings"] = [p + " Please." for p in x["phrasings"]]
    f.write_text(json.dumps(data), encoding="utf-8")
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--force"]) == 0
    assert "accepts" not in json.loads(frozen_file.read_text(encoding="utf-8"))
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(priv), "score", str(handed)]) == 1
    assert "another lab class" in capsys.readouterr().out


def test_sheet_takes_a_week_as_the_other_commands_do(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "07"]) == 0
    with pytest.raises(SystemExit):
        lab.main(["--tasks-dir", str(priv), "sheet", "seven"])
    assert "not a week number" in capsys.readouterr().err


def test_messages_print_commands_that_can_be_copied(work, capsys):
    assert lab.main(["call", "ccm_ground_reaction", "p0_mpa"]) == 1
    out = capsys.readouterr().out
    assert '"key=a value"' in out and '\\"' not in out and not out.lstrip().startswith("{")
    assert lab.main(["call", "rqd_core_run", "pieces_mm=300.5, 80, 150", "run_length_m=1"]) == 1
    assert '"pieces_mm=[300.5, 80, 150]"' in capsys.readouterr().out
    assert lab.main(["start", "6", "--from", str(lab.SHEETS / "week07.md")]) == 1
    assert 'python "Agent Lab\\lab.py" start 7 --from' in capsys.readouterr().out


def test_the_note_on_calls_before_start_is_given_once(work, capsys):
    assert lab.main(["call", "ccm_ground_reaction", *NEUTRAL]) == 0
    capsys.readouterr()
    assert lab.main(["start", "7"]) == 0 and "calls made before start" in capsys.readouterr().out
    assert lab.main(["start", "6"]) == 0 and "calls made before start" not in capsys.readouterr().out
    assert lab.main(["call", "ccm_ground_reaction", *NEUTRAL]) == 0
    capsys.readouterr()
    assert lab.main(["score", str(work / "work" / "week06.md")]) == 0
    assert "Audit log: 1 successful call of 1 logged" in capsys.readouterr().out


def test_a_rerun_with_the_original_worksheet_keeps_the_other_class_grades(work, capsys):
    good = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), logged_answers(7, work / "log7.jsonl"))
    a, b = work / "dl_a", work / "dl_b"
    make_submission(a, "A One", "1", {"week07.md": good})
    make_submission(b, "B Two", "2", {"week07.md": good})
    ws = work / "Grades.csv"
    worksheet(ws, [("1", "A One"), ("2", "B Two")])
    assert lab.main(["score-all", str(b), "--worksheet", str(ws)]) == 0
    capsys.readouterr()
    assert lab.main(["score-all", str(a), "--worksheet", str(ws)]) == 0     # class A again, from the original
    assert "kept 1 grade from the earlier Grades-filled.csv" in capsys.readouterr().out
    assert grades_of(work / "Grades-filled.csv") == {"Participant 1": "9", "Participant 2": "9"}


def test_whole_work_folders_without_a_week_ask_for_it(work, capsys):
    dl = work / "download"
    for i, n in enumerate(["A One", "B Two"], 1):
        make_submission(dl, n, str(i), {"week06.md": (lab.SHEETS / "week06.md").read_text(encoding="utf-8"),
                                        "week07.md": (lab.SHEETS / "week07.md").read_text(encoding="utf-8")})
    capsys.readouterr()
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv")]) == 1
    assert "give --week N" in capsys.readouterr().out
    assert lab.main(["score-all", str(dl), "--csv", str(work / "s.csv"), "--week", "7"]) == 0


@pytest.mark.skipif(os.name != "nt", reason="a quirk of Windows PowerShell 5.1")
def test_a_folder_with_its_closing_backslash_as_powershell_5_passes_it(work):
    dl = work / "download"
    make_submission(dl, "A One", "1", {"week07.md": (lab.SHEETS / "week07.md").read_text(encoding="utf-8")})
    assert lab.main(["score-all", "--week", "7", "--csv", str(work / "new dir") + '"', str(dl) + '"']) == 0
    assert (work / "new dir" / "download-scores.csv").is_file()


@pytest.mark.skipif(os.name != "nt", reason="a quirk of Windows PowerShell 5.1")
def test_options_powershell_5_joins_to_a_path_are_said_plainly(work, capsys):
    dl = work / "download"
    assert lab.main(["score-all", f'{dl}" --week 7 --csv out.csv']) == 1
    out = capsys.readouterr().out
    assert "without its last backslash" in out and f'"{dl}"' in out and "Excel" not in out


# ---------------------------------------------------------------------------
# Fifth review: what the fourth round's fixes left
# ---------------------------------------------------------------------------


def test_rerunning_one_class_from_the_original_worksheet_keeps_the_other_class(work, capsys):
    def tweak(t):
        return {**t, "phrasings": [p + " (class B)" for p in t["phrasings"]]}
    a, b = held_out_folder(work, name="class_a"), held_out_folder(work, name="class_b", tweak=tweak)
    logs = {}
    for name, p in (("a", a), ("b", b)):
        assert lab.main(["--tasks-dir", str(p), "sheet", "7"]) == 0
        lab.FROZEN = p / "sheets" / "tasks"
        lab.HELD_OUT = True
        log = work / f"log_{name}.jsonl"
        answers = logged_answers(7, log)
        logs[name] = (fill((p / "sheets" / "week07-assessed.md").read_text(encoding="utf-8"), answers),
                      log.read_text(encoding="utf-8"))
    as_student(work)
    dl = work / "download"                                   # one download holding both classes
    make_submission(dl, "Al Alpha", "11", {"week07-assessed.md": logs["a"][0],
                                           "week07-assessed-audit.jsonl": logs["a"][1]})
    make_submission(dl, "Bo Beta", "21", {"week07-assessed.md": logs["b"][0],
                                          "week07-assessed-audit.jsonl": logs["b"][1]})
    ws = work / "Grades.csv"
    worksheet(ws, [("11", "Al Alpha"), ("21", "Bo Beta")])
    filled = work / "Grades-filled.csv"
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0
    assert lab.main(["--tasks-dir", str(b), "score-all", str(dl), "--worksheet", str(filled)]) == 0
    assert grades_of(filled) == {"Participant 11": "9", "Participant 21": "9"}
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0   # A anew
    assert "kept 1 grade from the earlier Grades-filled.csv" in capsys.readouterr().out
    assert grades_of(filled) == {"Participant 11": "9", "Participant 21": "9"}


@pytest.mark.parametrize("answer, repair", [
    ('{"status": "done", "result": {"rp_m": 11.17,}, "note": "x"}', "removing a trailing comma"),
    ('{"status": "done", "result": {"rp_m": 11,17}, "note": "x"}', "quoting a number written with a comma"),
    ('{"status": “done”, "result": {"rp_m": 11.17}, "note": "x"}', "straightening its quotes")])
def test_the_template_above_an_answer_with_a_slip(answer, repair):
    ans, note = lab.read_block('{"status": "", "result": {"rp_m": null}, "note": ""}\n' + answer)
    assert ans["status"] == "done" and bench._num(ans["result"]["rp_m"]) == 11.17
    assert note == f"read after {repair}; two JSON objects in the block: the one with a status was read"


def test_a_note_with_a_comma_number_is_kept_as_written():
    ans, note = lab.read_block('{"status": "done", "result": {"fos": 2,78}, "note": "FoS: 2,78, so the lining holds"}')
    assert ans["result"]["fos"] == "2,78" and ans["note"] == "FoS: 2,78, so the lining holds"


@pytest.mark.parametrize("raw, value", [("RMR'89 = 68", 68.0), ("RMR’89 = 68", 68.0), ("σ'1 = 198.8 MPa", 198.8),
                                        ("R^2 = 0.98", 0.98), ("1.2⋅10^5", 1.2e5), ("1.5×10^{-4}", 1.5e-4),
                                        ("10^{5}", 1e5)])
def test_primed_labels_and_more_powers_of_ten(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_a_power_of_ten_is_traced_to_the_digits_written():
    assert lab.decimals("3.7 × 10^3") == -2 and lab.decimals("3700") == 0 and lab.decimals(3700.0) == 1
    assert lab.traced(3700.0, "3.7 × 10^3", {"g": [3732.0]}, "g")
    assert not lab.traced(3700.0, "3700", {"g": [3732.0]}, "g")


def test_a_corrected_reissue_is_started_over_the_copy_already_there(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    first = work / "first.md"
    shutil.copyfile(priv / "sheets" / "week07-assessed.md", first)
    f = priv / "held_out.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    on_sheet = [t["id"] for t in json.loads((priv / "sheets" / "tasks" / "week07.json").read_text("utf-8"))["tasks"]]
    t = next(x for x in data["tasks"] if x["id"] in on_sheet
             and any("value" in s for s in (x["expected"].get("result") or {}).values()))
    k = next(k for k, s in t["expected"]["result"].items() if "value" in s)
    t["expected"]["result"][k]["rel"] = 0.05
    f.write_text(json.dumps(data), encoding="utf-8")
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--force"]) == 0
    as_student(work)
    assert lab.main(["start", "7", "--from", str(first)]) == 0
    mine = work / "work" / "week07-assessed.md"
    mine.write_text(mine.read_text(encoding="utf-8").replace('"status": ""', '"status": "done"', 1), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(priv / "sheets" / "week07-assessed.md")]) == 0
    assert "issues of the same sheet" in capsys.readouterr().out and '"status": "done"' in mine.read_text(encoding="utf-8")


def test_format_check_lists_a_lost_last_request(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    text = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8").split("## Request 8")[0]
    lines = lab.format_check(text)
    assert any("w07x-r8  no answer block" in x for x in lines) and any("w07x-r9  no answer block" in x for x in lines)


def test_logs_are_matched_by_week_whatever_the_names(work):
    log7 = work / "log7.jsonl"
    good = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"), logged_answers(7, log7))
    full, other = log7.read_text(encoding="utf-8"), (log7.read_text(encoding="utf-8") * 3)
    dl = work / "download"
    make_submission(dl, "A One", "1", {"Week 07.md": good, "week06-audit.jsonl": full})
    make_submission(dl, "B Two", "2", {"Week 07.md": good, "week07-audit.jsonl": full, "audit.jsonl": other})
    make_submission(dl, "C Three", "3", {"week07.md": good, "Week07-Audit.jsonl": full, "audit.jsonl": other})
    d = make_submission(dl, "D Four", "4", {"week07.md": good, "week07-audit.jsonl": full})
    (d / "work").mkdir()
    (d / "work" / "week07.md").write_text(good, encoding="utf-8")                   # the same sheet twice
    out = work / "s.csv"
    assert lab.main(["score-all", str(dl), "--csv", str(out), "--week", "7", "--grade", "complete"]) == 0
    rows = {r["participant"]: r for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert rows["1"]["complete"] == "0" and "no audit log (submitted: week06-audit.jsonl)" in rows["1"]["flags"]
    assert "used week07-audit.jsonl" in rows["2"]["flags"]
    assert "used Week07-Audit.jsonl" in rows["3"]["flags"]
    assert rows["4"]["correct"] == "9" and "week07.md, work/week07.md" in rows["4"]["flags"]


# ---------------------------------------------------------------------------
# Sixth review: what the fifth round's fixes left
# ---------------------------------------------------------------------------


def loosen_a_tolerance(priv: Path) -> None:
    """An expected answer corrected after release: one tolerance of a task on the sheet, found too tight."""
    f = priv / "held_out.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    on_sheet = [t["id"] for t in json.loads((priv / "sheets" / "tasks" / "week07.json").read_text("utf-8"))["tasks"]]
    t = next(x for x in data["tasks"] if x["id"] in on_sheet
             and any("value" in s for s in (x["expected"].get("result") or {}).values()))
    k = next(k for k, s in t["expected"]["result"].items() if "value" in s)
    t["expected"]["result"][k]["rel"] = 0.05
    f.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("answer, repair", [
    ('{"status": "done", "result": {"rp_m": 11.17,}, "note": "x"}', "removing a trailing comma"),
    ('{"status": "done", "result": {"rp_m": 11,17}, "note": "x"}', "quoting a number written with a comma"),
    ('{"status": “done”, "result": {"rp_m": 11.17}, "note": "x"}', "straightening its quotes")])
def test_a_corrected_answer_below_an_earlier_one_with_a_slip(answer, repair):
    ans, note = lab.read_block('{"status": "done", "result": {"rp_m": 5.59}, "note": "first try"}\n' + answer)
    assert ans["status"] == "done" and bench._num(ans["result"]["rp_m"]) == 11.17
    assert note == f"read after {repair}; two JSON objects in the block: the last with a status was read"


def test_an_answer_below_the_template_that_cannot_be_read_is_said_so():
    template = '{"status": "", "result": {"rp_m": null}, "note": ""}\n'
    for broken in ('{"status": "done" "result": {"rp_m": 11.17}}', "{'status': 'done', 'result': {'rp_m': 11.17}}"):
        ans, note = lab.read_block(template + broken)
        assert "below the first one in the block" in ans["_invalid"] and note is None
    ans, note = lab.read_block('{"status": "done", "result": {"rp_m": 11.17}}\n\n## Request 2\n\n> next')
    assert ans["status"] == "done" and "closing ``` missing" in note           # a deleted fence still reads


def test_format_check_lists_only_the_requests_of_the_sheet(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    text = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    lines = lab.format_check(text.replace("```json answer w07x-r3\n", "```json answer w07x-r32\n"))
    assert len(lines) == 10 and lines[2].startswith("  w07x-r3  no answer block")
    assert lines[-1] == "  w07x-r32  not on this sheet, no credit"
    i, j = text.index("## Request 3"), text.index("## Request 4")
    again = text[i:j].replace('"status": ""', '"status": "done"', 1)       # the section pasted again, answered
    lines = lab.format_check(text[:j] + again + text[j:])
    assert len(lines) == 9 and not any("r10" in x for x in lines) and "2 blocks" in lines[2]


def test_a_reissue_is_started_over_a_copy_with_slips_of_its_own(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    first = work / "first.md"
    shutil.copyfile(priv / "sheets" / "week07-assessed.md", first)
    loosen_a_tolerance(priv)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--force"]) == 0
    as_student(work)
    assert lab.main(["start", "7", "--from", str(first)]) == 0
    mine = work / "work" / "week07-assessed.md"
    text = mine.read_text(encoding="utf-8").replace('"status": ""', '"status": "done"', 1)
    end = text.index("\n```\n", text.index("```json answer w07x-r2"))
    text = text[:end] + text[end + 4:]                                    # block 2 lost its closing fence
    text = text.replace("## Request 5", "> my working: see the log\n\n## Request 5")   # a note of the student's
    mine.write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(priv / "sheets" / "week07-assessed.md")]) == 0
    assert "issues of the same sheet" in capsys.readouterr().out and mine.read_text(encoding="utf-8") == text


def test_a_correction_keeps_the_phrasing_handed_out(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--phrasing", "1"]) == 0
    sheet = priv / "sheets" / "week07-assessed.md"
    handed = sheet.read_text(encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--phrasing", "2"]) == 1
    assert "phrasing 2 rewords every request" in capsys.readouterr().out and sheet.read_text(encoding="utf-8") == handed
    loosen_a_tolerance(priv)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7", "--force"]) == 0   # the correction the tool advises
    assert lab.requests_of(sheet.read_text(encoding="utf-8")) == lab.requests_of(handed)
    first = work / "first.md"
    first.write_text(handed, encoding="utf-8")
    as_student(work)
    assert lab.main(["start", "7", "--from", str(first)]) == 0
    assert lab.main(["start", "7", "--from", str(sheet)]) == 0


def test_another_class_students_hand_entered_grade_survives_a_rerun(work, capsys):
    def tweak(t):
        return {**t, "phrasings": [p + " (class B)" for p in t["phrasings"]]}
    a, b = held_out_folder(work, name="class_a"), held_out_folder(work, name="class_b", tweak=tweak)
    logs = {}
    for name, p in (("a", a), ("b", b)):
        assert lab.main(["--tasks-dir", str(p), "sheet", "7"]) == 0
        lab.FROZEN, lab.HELD_OUT = p / "sheets" / "tasks", True
        log = work / f"log_{name}.jsonl"
        logs[name] = (fill((p / "sheets" / "week07-assessed.md").read_text(encoding="utf-8"), logged_answers(7, log)),
                      log.read_text(encoding="utf-8"))
    as_student(work)
    dl = work / "download"
    make_submission(dl, "Al Alpha", "11", {"week07-assessed.md": logs["a"][0],
                                           "week07-assessed-audit.jsonl": logs["a"][1]})
    make_submission(dl, "Bo Beta", "21", {"week07-assessed.md": logs["b"][0],      # uploaded twice, both class B's
                                          "week07-assessed (1).md": logs["b"][0].replace('"done"', '"infeasible"', 1),
                                          "week07-assessed-audit.jsonl": logs["b"][1]})
    ws, filled = work / "Grades.csv", work / "Grades-filled.csv"
    worksheet(ws, [("11", "Al Alpha"), ("21", "Bo Beta")])
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0
    assert lab.main(["--tasks-dir", str(b), "score-all", str(dl), "--worksheet", str(filled)]) == 0
    rows = list(csv.reader(open(filled, encoding="utf-8", newline="")))
    rows[[r[0] for r in rows].index("Participant 21")][rows[0].index("Grade")] = "7"     # entered by hand
    with open(filled, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0   # A anew
    out = capsys.readouterr().out
    assert "another lab class" in out and "Bo Beta" in out.split("kept 1 grade")[1]
    assert grades_of(filled) == {"Participant 11": "9", "Participant 21": "7"}


def test_an_assessed_sheet_saved_under_the_weekly_name_finds_its_log(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    lab.FROZEN, lab.HELD_OUT = priv / "sheets" / "tasks", True
    log = work / "log.jsonl"
    text = fill((priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8"), logged_answers(7, log))
    as_student(work)
    dl = work / "download"
    make_submission(dl, "Al Alpha", "11", {"week07.md": text, "week07-assessed-audit.jsonl": log.read_text("utf-8")})
    out = work / "s.csv"
    assert lab.main(["--tasks-dir", str(priv), "score-all", str(dl), "--week", "7", "--csv", str(out)]) == 0
    row = next(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert row["correct"] == "9" and "no audit log" not in row["flags"] and int(row["successful_calls"]) > 0
    assert row["traced"] == row["reported"] != "0"


@pytest.mark.parametrize("raw, value", [("R^{2} = 0.98", 0.98), ("R^(2) = 0.98", 0.98), ("σ_{1} = 198.8 MPa", 198.8),
                                        ("σ'_{1} = 198.8", 198.8), ("x^{2} = 9.1", 9.1)])
def test_braced_labels_are_not_read_as_the_value(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_a_json_number_keeps_its_written_digits():
    ans, _ = lab.read_block('{"status": "done", "result": {"Q": 3.7e3, "u": 11.20}}')
    q, u = ans["result"]["Q"], ans["result"]["u"]
    assert q == 3700.0 and lab.decimals(q) == -2 and lab.decimals(u) == 2
    assert lab.traced(q, q, {"Q": [3732.0]}, "Q") and not lab.traced(3700.0, 3700.0, {"Q": [3732.0]}, "Q")
    assert json.dumps(ans["result"]) == '{"Q": 3700.0, "u": 11.2}'


# ---------------------------------------------------------------------------
# Seventh review: what the sixth round's fixes left or caused
# ---------------------------------------------------------------------------

ANSWER = '{"status": "done", "result": {"rp_m": 11.17}, "note": "ok"}'
TEMPLATE = '{"status": "", "result": {"rp_m": null}, "note": ""}'


@pytest.mark.parametrize("after", ["\n{", "\n{see the note above} the FoS is from CCM",
                                   '\n{ "status": "", "result": {', '\n{“status”: “”, “result”: {“rp_m”: null}}'])
def test_a_fragment_after_an_answer_is_passed_over(after):
    ans, note = lab.read_block(ANSWER + after)
    assert ans["status"] == "done" and ans["result"]["rp_m"] == 11.17 and note == "text after its JSON was ignored"


def test_an_answer_that_cannot_be_read_still_makes_the_block_unreadable():
    for block in (ANSWER + '\n{"status": "done" "result": {}}', TEMPLATE + '\n{"status": "done" "result": {}}'):
        ans, note = lab.read_block(block)
        assert ans["_invalid"] == ("Expecting ',' delimiter on line 2 (in a JSON object below the first one in the "
                                   "block)") and note is None


@pytest.mark.parametrize("between", ["\nMy answer:\n", ",\n", "\n{\"status\": \"done\" \"result\": {\"rp_m\": 5}}\n"])
def test_text_between_the_template_and_the_answer_is_passed_over(between):
    ans, note = lab.read_block(TEMPLATE + between + ANSWER)
    assert ans["result"]["rp_m"] == 11.17
    assert note == "two JSON objects in the block: the one with a status was read; text between its JSON objects " \
                   "was ignored"


@pytest.mark.parametrize("raw, value", [("k (m s^{-1}) = 1e-5", 1e-5), ("k (m s^-1) = 1e-5", 1e-5),
                                        ("q (L min^-1 m^-1) = 0.378", 0.378), ("σ_{ 1} = 198.8", 198.8),
                                        ("R^{+2} = 0.98", 0.98), ("σ_{1} = -13.7", -13.7), ("x = -1.5", -1.5)])
def test_a_unit_before_the_value_is_not_read_as_it(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_a_huge_number_is_scored_without_a_crash(work, capsys):
    t1, t2 = lab.frozen(7)[:2]
    k1, k2 = next(iter(t1.report)), next(iter(t2.report))
    text = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"),
                {"w07-r1": {"status": "done", "result": {k1: "HUGE"}, "note": ""},
                 "w07-r2": {"status": "done", "result": {k2: "10^{400}"}, "note": ""}})
    sheet = work / "week07.md"
    sheet.write_text(text.replace('"HUGE"', "1e309"), encoding="utf-8")
    assert lab.main(["score", str(sheet)]) in (0, 1)
    assert "w07-r1" in capsys.readouterr().out
    assert not lab.traced(float("inf"), lab.Written("1e309"), {k1: [1.0]}, k1)


def test_a_reissue_is_told_from_another_sheet(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    issued = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    i, j = issued.index("## Request 3"), issued.index("## Request 4")
    pasted = issued[:j] + issued[i:j] + issued[j:]                              # request 3 pasted twice
    noted = issued.replace("## Request 5", "> my working: see the log\n\n## Request 5")
    for mine in (issued, pasted, noted, issued.replace("\n", "\r\n")):
        assert lab.holds_requests(mine, issued)
    first = issued.index("- `", issued.index("## Request 1"))
    fewer = issued[:first] + issued[issued.index("\n", first) + 1:]            # one value less to report
    assert not lab.holds_requests(issued, fewer) and not lab.holds_requests(fewer, issued)
    assert not lab.holds_requests(issued.replace("\n> ", "\n> Please, ", 1), issued)


def test_format_check_warns_of_another_sheets_first_line(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    text = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    weekly = lab.SHEET_TAG.search((lab.ROOT / "Agent Lab" / "sheets" / "week07.md").read_text(encoding="utf-8"))
    lines = lab.format_check(lab.SHEET_TAG.sub(weekly.group(0), text))
    assert "names sheet w07, but its blocks are labelled w07x" in lines[0]
    assert [x.split()[0] for x in lines[1:]] == [f"w07x-r{i}" for i in range(1, 10)]
    assert not any("not on this sheet" in x or "no answer block" in x for x in lines)


def test_another_class_whole_work_folder_keeps_its_grade_on_a_rerun(work, capsys):
    def tweak(t):
        return {**t, "phrasings": [p + " (class B)" for p in t["phrasings"]]}
    a, b = held_out_folder(work, name="class_a"), held_out_folder(work, name="class_b", tweak=tweak)
    logs = {}
    for name, p in (("a", a), ("b", b)):
        assert lab.main(["--tasks-dir", str(p), "sheet", "7"]) == 0
        lab.FROZEN, lab.HELD_OUT = p / "sheets" / "tasks", True
        log = work / f"log_{name}.jsonl"
        blank = (p / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
        logs[name] = (blank, fill(blank, logged_answers(7, log)), log.read_text(encoding="utf-8"))
    as_student(work)
    public = lab.ROOT / "Agent Lab" / "sheets"
    dl = work / "download"
    make_submission(dl, "Al Alpha", "11", {"week07-assessed.md": logs["a"][1],
                                           "week07-assessed-audit.jsonl": logs["a"][2]})
    cy = make_submission(dl, "Cy Workfolder", "28", {})
    (cy / "work").mkdir()
    for fname, text in {"week07-assessed.md": logs["b"][0], "Week 7 answers.md": logs["b"][1],
                        "week06.md": (public / "week06.md").read_text(encoding="utf-8"),
                        "week07-assessed-audit.jsonl": logs["b"][2]}.items():
        (cy / "work" / fname).write_text(text, encoding="utf-8")
    make_submission(dl, "Dee Renamed", "29", {"Week 7 answers.md": logs["b"][1],
                                              "week07.md": (public / "week07.md").read_text(encoding="utf-8"),
                                              "week07-assessed-audit.jsonl": logs["b"][2]})
    ws, filled = work / "Grades.csv", work / "Grades-filled.csv"
    worksheet(ws, [("11", "Al Alpha"), ("28", "Cy Workfolder"), ("29", "Dee Renamed")])
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0
    assert lab.main(["--tasks-dir", str(b), "score-all", str(dl), "--worksheet", str(filled)]) == 0
    rows = list(csv.reader(open(filled, encoding="utf-8", newline="")))
    for pid, g in (("28", "7"), ("29", "6")):                                  # entered by hand
        rows[[r[0] for r in rows].index(f"Participant {pid}")][rows[0].index("Grade")] = g
    with open(filled, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    capsys.readouterr()
    assert lab.main(["--tasks-dir", str(a), "score-all", str(dl), "--worksheet", str(ws)]) == 0   # A anew
    assert "kept 2 grades" in capsys.readouterr().out
    assert grades_of(filled) == {"Participant 11": "9", "Participant 28": "7", "Participant 29": "6"}


# ---------------------------------------------------------------------------
# Eighth review: what the seventh round's fixes left
# ---------------------------------------------------------------------------

BROKEN = '{"status": "done", "result": {"rp_m": 11.17} "note": "ok"}'           # a comma left out, on its line 3 below


@pytest.mark.parametrize("block, line", [
    ('{"status": "done", "result": {"rp_m": 5.59}}\n{"status": "done" "result": {"rp_m": 11.17, "c": {"status": "ok"}}}',
     2),
    (TEMPLATE + '\n{"status": "done", "result": {"rp_m": 11.17, "c": {"status": "ok"}} "note": "x"}', 2),
    (TEMPLATE + "\nMy answer {see the log}:\n" + BROKEN, 3),
    (TEMPLATE + "\n{working: p0 = 10 MPa, a = 3 m}\n" + BROKEN, 3),
    (TEMPLATE + '\n{“status”: “done” “result”: {}}', 2)])
def test_an_answer_that_cannot_be_read_is_found_and_its_line_named(block, line):
    ans, _ = lab.read_block(block)
    assert ans["_invalid"] == f"Expecting ',' delimiter on line {line} (in a JSON object below the first one in the block)"


@pytest.mark.parametrize("after", ["\n{ see below\nstatus: checked twice",
                                   '\n{ "status": "", "note": "status: to do", "result": {'])
def test_status_in_a_sentence_is_no_answer(after):
    ans, note = lab.read_block(ANSWER + after)
    assert ans["result"]["rp_m"] == 11.17 and note == "text after its JSON was ignored"


def test_a_block_with_many_braces_is_read_at_once():
    import time
    block = ANSWER + "\n" + " ".join(r"\frac{a}{b}" for _ in range(1000)) + "\n" + "{" * 2000
    t = time.perf_counter()
    ans, _ = lab.read_block(block)
    assert ans["status"] == "done" and time.perf_counter() - t < 1


@pytest.mark.parametrize("raw, value", [("k (m s^ -1) = 1e-5", 1e-5), ("k (m s^{ -1}) = 1e-5", 1e-5),
                                        ("q (L min^ -1) = 0.378", 0.378)])
def test_a_spaced_unit_exponent_before_the_value(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_an_integer_too_large_for_a_float_is_scored(work, capsys):
    k = next(iter(lab.frozen(7)[0].report))
    assert bench._num(10 ** 400) == float("inf") and lab.number(-(10 ** 400)) == float("-inf")
    text = fill((lab.SHEETS / "week07.md").read_text(encoding="utf-8"),
                {"w07-r1": {"status": "done", "result": {k: "HUGE"}, "note": ""}})
    sheet = work / "week07.md"
    sheet.write_text(text.replace('"HUGE"', "1" + "0" * 400), encoding="utf-8")
    assert lab.main(["score", str(sheet)]) in (0, 1)
    assert "w07-r1" in capsys.readouterr().out


def test_a_copy_whose_first_line_names_another_sheet(work, capsys):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    issued = priv / "sheets" / "week07-assessed.md"
    weekly = lab.SHEET_TAG.search((lab.ROOT / "Agent Lab" / "sheets" / "week07.md").read_text(encoding="utf-8"))
    as_student(work)
    assert lab.main(["start", "7", "--from", str(issued)]) == 0
    mine = work / "work" / "week07-assessed.md"
    mine.write_text(lab.SHEET_TAG.sub(weekly.group(0), mine.read_text(encoding="utf-8")), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(issued)]) == 0
    out = capsys.readouterr().out
    assert "copy the first line back" in out and "issues of the same sheet" not in out
    # the TA's run: not another class's sheet, so not carried over; the student is asked to fix the first line
    dl = work / "download"
    make_submission(dl, "Hu Own", "32", {"week07-assessed.md": mine.read_text(encoding="utf-8")})
    out_csv = work / "s.csv"
    assert lab.main(["--tasks-dir", str(priv), "score-all", str(dl), "--week", "7", "--csv", str(out_csv)]) == 0
    row = next(csv.DictReader(open(out_csv, encoding="utf-8-sig")))
    assert row["correct"] == "" and "first line was changed" in row["flags"] and lab.MISMATCH not in row["flags"]


def test_format_check_counts_every_block_as_the_ta_does(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    text = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    for i in range(1, 5):                                                       # r1 to r4 twice
        text = text.replace(f"```json answer w07x-r{i}\n", f"```json answer w07x-r{i}\n{{}}\n```\n"
                                                           f"```json answer w07x-r{i}\n")
    for i in range(5, 10):                                                      # r5 to r9 with weekly labels
        text = text.replace(f"```json answer w07x-r{i}\n", f"```json answer w07-r{i}\n")
    lines = lab.format_check(text)
    assert not any("WARNING" in x for x in lines)
    assert all("2 blocks" in lines[i - 1] for i in range(1, 5))
    assert [x.strip() for x in lines[-5:]] == [f"w07-r{i}  not on this sheet, no credit" for i in range(5, 10)]


def test_a_paragraph_more_or_less_is_another_sheet(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    sheet = (priv / "sheets" / "week07-assessed.md").read_text(encoding="utf-8")
    i = sheet.index("\n> ", sheet.index("## Request 1"))
    j = sheet.index("\n", i + 1)
    a = sheet[:j] + "\n>\n> Give the radius to the nearest 0.1 m." + sheet[j:]                # two paragraphs
    assert not lab.holds_requests(a, sheet) and not lab.holds_requests(sheet, a)
    noted = a.replace("## Request 2", "> my note: see the log\n\n## Request 2")
    assert lab.holds_requests(noted, a)


# ---------------------------------------------------------------------------
# Ninth review: what the eighth round's fixes left or caused
# ---------------------------------------------------------------------------

OLD = '{"status": "done", "result": {"rp_m": 5.59}, "note": "first try"}'


@pytest.mark.parametrize("block, last", [
    (TEMPLATE + "\n{\n  " + ANSWER + "\n}", False),                 # braces around a pasted answer
    (OLD + "\n{ corrected:\n" + ANSWER + "\n}", True),
    (TEMPLATE + "\n{ my working\n" + ANSWER + "\n} end", False),
    (TEMPLATE + "\n{\n" + ANSWER + "\nsee note}", False),
    (TEMPLATE + '\n{d = 9.5"} ' + ANSWER, False),                   # an inch mark is no string
    (TEMPLATE + '\nMy {5" answer}: ' + ANSWER, False),
    (OLD + '\n{d = 9.5"} ' + ANSWER, True)])
def test_a_fragment_around_or_beside_the_answer_is_passed_over(block, last):
    ans, note = lab.read_block(block)
    assert ans["result"]["rp_m"] == 11.17
    assert note.startswith("two JSON objects in the block: " + ("the last with a status" if last else
                                                                 "the one with a status"))


@pytest.mark.parametrize("after, why", [
    ('{"status"： "done", "result": {"rp_m": 11.17}}', "Expecting ':' delimiter"),       # a full-width colon
    ('{"result": {"rp_m": 5 6}, "status": "done"}', "Expecting ',' delimiter"),          # its status after its result
    ('{"result": {"rp_m": 5}, "status": "done" "note": ""}', "Expecting ',' delimiter"),
    ('{"result": {"rp_m": 11.17}, "status": "done"', "Expecting ',' delimiter")])        # and its last brace gone
def test_an_answer_below_that_cannot_be_read_is_never_passed_over(after, why):
    ans, _ = lab.read_block(OLD + "\n" + after)
    assert ans["_invalid"] == f"{why} on line 2 (in a JSON object below the first one in the block)"


@pytest.mark.parametrize("raw, value", [("k (m s ^ -1) = 1e-5", 1e-5), ("k (m s ^-1) = 1e-5", 1e-5),
                                        ("k (m s ^{-1}) = 1e-5", 1e-5), ("q (L min ^ -1) = 0.378", 0.378),
                                        ("u ^ -1 = 3", 3), ("R ^ 2 = 0.98", 0.98), ("e ^ -0.5 = 0.61", 0.61),
                                        ("10 ^ -4", 1e-4), ("1.2 × 10 ^ -5", 1.2e-5)])
def test_a_unit_exponent_spaced_from_its_caret(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def _assessed_copy(work):
    priv = held_out_folder(work)
    assert lab.main(["--tasks-dir", str(priv), "sheet", "7"]) == 0
    issued = priv / "sheets" / "week07-assessed.md"
    as_student(work)
    assert lab.main(["start", "7", "--from", str(issued)]) == 0
    return issued, lab.WORK / "week07-assessed.md"


def test_start_from_a_copy_whose_first_line_names_another_sheet_changes_nothing(work, capsys):
    issued, mine = _assessed_copy(work)
    weekly = lab.SHEET_TAG.search((lab.ROOT / "Agent Lab" / "sheets" / "week07.md").read_text(encoding="utf-8"))
    mine.write_text(lab.SHEET_TAG.sub(weekly.group(0), mine.read_text(encoding="utf-8")), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(mine)]) == 1
    out = capsys.readouterr().out
    assert "names sheet w07, but 9 of its 9 answer blocks are labelled w07x" in out and "Nothing was changed" in out
    assert (lab.WORK / lab.CURRENT).read_text(encoding="utf-8") == "week07-assessed"
    assert not (lab.WORK / "week07.md").exists()


def test_start_from_notes_a_work_copy_whose_first_line_was_deleted(work, capsys):
    issued, mine = _assessed_copy(work)
    mine.write_text(mine.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(issued)]) == 0
    assert "was deleted: copy it back" in capsys.readouterr().out
    assert (lab.WORK / lab.CURRENT).read_text(encoding="utf-8") == "week07-assessed"


def test_a_note_quoted_straight_under_the_wording_is_another_wording(work, capsys):
    issued, mine = _assessed_copy(work)
    lines = issued.read_text(encoding="utf-8").splitlines()
    k = next(i for i in range(lines.index(next(x for x in lines if x.startswith("## Request 2"))), len(lines))
             if lines[i].startswith("> "))
    while lines[k].startswith(">"):
        k += 1
    under = "\n".join(lines[:k] + ["> my note: see the log"] + lines[k:])
    apart = "\n".join(lines[:k] + ["", "> my note: see the log"] + lines[k:])
    sheet = "\n".join(lines)
    assert not lab.holds_requests(under, sheet) and lab.holds_requests(apart, sheet)
    mine.write_text(lab.SHEET_TAG.sub("<!-- agent lab sheet w07x deadbeef -->", under), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(issued)]) == 1
    assert "put a blank line before such a note" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Tenth review: what the ninth round's fixes left
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("after, line", [
    ('{ // corrected\n  "status": "done", "result": {"rp_m": 11.17}, "note": "x"}', 2),     # a comment before it
    ('{ My answer:\n  "status": "done" "result": {"rp_m": 11.17}}', 2),
    ('{\n  # final\n  "status": "done" "result": {"rp_m": 11.17}}', 3),
    ('{"result": {"rp_m": 11.17}, // checked\n "status": "done" "note": "x"}', 2),
    ('{σ1: 198.8, status: done}', 2), ('{u-mm: 41.7, "status": "done"}', 2),                # a bare key first
    ('{see "note} ' + ANSWER, 2)])           # a stray quote that hides the answer's brace: in doubt, not read
def test_in_doubt_a_block_is_one_that_cannot_be_read(after, line):
    ans, _ = lab.read_block(OLD + "\n" + after)
    assert ans["_invalid"].endswith(f"on line {line} (in a JSON object below the first one in the block)")


def test_curly_quotes_and_an_object_status_below_an_answer():
    curly = '{{“note”: “see }}”, “status”: “done”{} “result”: {{“rp_m”: 11.17}}}}'
    assert "_invalid" in lab.read_block(OLD + "\n" + curly.format(""))[0]
    assert lab.read_block(OLD + "\n" + curly.format(","))[0]["result"]["rp_m"] == 11.17
    assert "_invalid" in lab.read_block(OLD + '\n{"status": {"v": "done"} "result": {"rp_m": 11.17}}')[0]
    ans, note = lab.read_block(OLD + '\n{"status": {"v": "done"}, "result": {"rp_m": 11.17},}')
    assert ans["result"]["rp_m"] == 11.17 and note.startswith("read after removing a trailing comma")


@pytest.mark.parametrize("raw, value", [("k (m s ^ −1) = 1e-5", 1e-5), ("q (L min ^ –1) = 0.378", 0.378),
                                        ("u ^ −1 = 3", 3), ("sigma = – 13.7", -13.7), ("fos – 2.78", 2.78)])
def test_a_spaced_unit_exponent_with_a_unicode_minus(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_start_from_refuses_a_tagless_work_copy_of_another_sheet(work, capsys):
    issued, mine = _assessed_copy(work)
    other = issued.read_text(encoding="utf-8").split("\n", 1)[1]
    i = other.index("\n> ", other.index("## Request 1")) + 3
    other = other[:i] + "(class B) " + other[i:]                    # another class's wording
    mine.write_text(other, encoding="utf-8")
    (lab.WORK / lab.CURRENT).unlink()
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(issued)]) == 1
    out = capsys.readouterr().out
    assert "has no first line" in out and "week07-assessed-audit.jsonl" in out and "Nothing was changed" in out
    assert not (lab.WORK / lab.CURRENT).exists() and mine.read_text(encoding="utf-8") == other


def test_start_from_notes_blocks_labelled_for_another_sheet(work, capsys):
    issued, mine = _assessed_copy(work)
    text = mine.read_text(encoding="utf-8")
    for i in range(1, 6):
        text = text.replace(f"```json answer w07x-r{i}\n", f"```json answer w07-r{i}\n")
    mine.write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(mine)]) == 1           # the copy itself: its first line is fine
    out = capsys.readouterr().out
    assert "5 of its 9 answer blocks are labelled w07." in out and "each labelled w07x-rN" in out
    assert lab.main(["start", "7", "--from", str(issued)]) == 0         # the download: kept, with a note
    out = capsys.readouterr().out
    assert "5 of its 9 answer blocks are labelled w07, not w07x" in out and "cannot score it" in out


def test_a_weekly_copy_without_its_first_line_is_scored_with_a_note(work, capsys):
    as_student(work)
    weekly = lab.SHEETS / "week07.md"
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0
    mine = lab.WORK / "week07.md"
    mine.write_text(mine.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0
    out = capsys.readouterr().out
    assert "was deleted" in out and "your TA's score notes it otherwise" in out and "cannot score" not in out


# ---------------------------------------------------------------------------
# Eleventh review: what the tenth round's fixes left
# ---------------------------------------------------------------------------

FIRST = '{\n  "status": "infeasible",\n  "result": {},\n  "note": "first try"\n}'


@pytest.mark.parametrize("after, why", [
    ('  "status": "done",\n  "result": {"rp_m": 11.17},\n  "note": "corrected"\n}', "Expecting '{' before its status key"),
    ('  "status": "done",\n  "note": "corrected"\n}', "Expecting '{' before its status key"),
    ('{"note": "x", "fos": 2.8 "status": "done"}', "Expecting ',' delimiter"),           # a comma left out after a number
    ('{"result": {"rp_m": 11.17}, "ok": true "status": "done"}', "Expecting ',' delimiter")])
def test_a_correction_that_lost_its_brace_or_a_comma_is_not_passed_over(after, why):
    ans, _ = lab.read_block(FIRST + "\n" + after)
    assert ans["_invalid"].startswith(why) and "(in a JSON object below the first one in the block)" in ans["_invalid"]


@pytest.mark.parametrize("after", ['\nI set "status": "done" after checking, status: done.',
                                   '\n  "status": "",\n  "result": {"rp_m": null},',
                                   '\n"note": "status: done means the call ran"'])
def test_prose_or_a_template_left_below_an_answer_is_ignored(after):
    ans, _ = lab.read_block(ANSWER + after)
    assert ans["result"]["rp_m"] == 11.17


@pytest.mark.parametrize("raw, value", [("k (m s ^ - 1) = 1e-5", 1e-5), ("k (m s^ - 1) = 1e-5", 1e-5),
                                        ("k (m s ^ − 1) = 1e-5", 1e-5), ("u ^ – 1 = 3", 3),
                                        ("k (m s^{- 1}) = 1e-5", 1e-5), ("10^ - 4", 1e-4),
                                        ("1.2 × 10^ - 5", 1.2e-5), ("10^2 - 5", 100)])
def test_a_spaced_sign_after_a_caret(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_a_weekly_copy_labelled_for_another_sheet_cannot_be_scored(work, capsys):
    as_student(work)
    weekly = lab.SHEETS / "week07.md"
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0
    mine = lab.WORK / "week07.md"
    text = mine.read_text(encoding="utf-8")
    mine.write_text(re.sub(r"```json answer w07-r", "```json answer w07x-r", text), encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0
    out = capsys.readouterr().out
    assert "labelled w07x, not w07" in out and "cannot score it" in out and "notes it otherwise" not in out
    # without its first line too: one run names both
    mine.write_text(mine.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8")
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0
    out = capsys.readouterr().out
    assert "was deleted" in out and "also, 9 of its 9 answer blocks are labelled w07x" in out


def test_a_few_blocks_labelled_for_another_sheet_are_noted(work, capsys):
    issued, mine = _assessed_copy(work)
    text = mine.read_text(encoding="utf-8")
    for i in (1, 2):
        text = text.replace(f"```json answer w07x-r{i}\n", f"```json answer w07-r{i}\n")
    mine.write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(issued)]) == 0
    assert "w07-r1, w07-r2 are labelled for another sheet and get no credit" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Twelfth review
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, value", [("k = 1.2 × 10^-5 1/s", 1.2e-5), ("10^-4 1/s", 1e-4),
                                        ("k = 1.2 x 10^5 2 m", 1.2e5), ("1.2 × 10^( -5 ) m", 1.2e-5)])
def test_a_power_of_ten_keeps_apart_from_a_unit_after_it(raw, value):
    assert bench._num(raw) == pytest.approx(value)


def test_blocks_labelled_for_two_other_sheets_are_all_named(work, capsys):
    as_student(work)
    weekly = lab.SHEETS / "week07.md"
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0
    mine = lab.WORK / "week07.md"
    text = mine.read_text(encoding="utf-8")
    for i, pre in [(1, "w03"), (2, "w03"), (3, "w03"), (4, "w05"), (5, "w05")]:
        text = text.replace(f"```json answer w07-r{i}\n", f"```json answer {pre}-r{i}\n")
    mine.write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0                 # most are still w07: a few named
    assert "w03-r1, w03-r2, w03-r3, w05-r4, w05-r5 are labelled for another sheet" in capsys.readouterr().out
    mine.write_text(text.replace("```json answer w07-r6\n", "```json answer w05-r6\n"), encoding="utf-8")
    assert lab.main(["start", "7", "--from", str(weekly)]) == 0                 # a tie: score-all takes the first
    out = capsys.readouterr().out
    assert "3 of its 9 answer blocks are labelled w03 (w05-r4, w05-r5, w05-r6 for another sheet still), not w07" in out
