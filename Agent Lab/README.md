# Agent Lab

A weekly RSE3010 lab built on the book agent of *Underground Design and Construction*
(`geo_platform/agent`). The agent follows the pattern of the agentic EPB paper
(`TBM-X-Twin-Models/paper_agentic_15p6`). A reader takes an engineering request and chooses tools and their
arguments, and every number comes from a tested, deterministic tool. A bench of requests with seeded traps then
scores the reading.

In this lab **the student is the reader**. Each week's sheet holds nine requests from that week's chapters. Some
are routine, some contain a trap that a literal reading falls into, some cannot be answered as asked, and some ask
for a judgement the chapter teaches. The student answers through the agent's tools, and the sheet is scored by the
same scorer the bench applies to language models.

The tools make the arithmetic right, so what the lab assesses is the engineering reading. Is the stress in kPa or
MPa? Is that a radius or a diameter? Is it the cover or the depth to the axis? Does the method apply at all? Is
an input missing? Because students and models are held to the same rules and the same scorer, students also see
exactly where a language model falls into the traps they have just avoided, and why every number has to come
from a tool.

## The twelve weeks

| Week | Topic | Book chapters |
|---|---|---|
| 1 | Engineering earth sciences and geotechnical topics | 1 Challenges, 4 Engineering geology, 7 Groundwater |
| 2 | Stress and failure criteria for intact rock | 8 In-situ stress, 11 Intact rock behaviour |
| 3 | Rock mass classification: RMR, Q and GSI | 10 Rock mass classification |
| 4 | Failure criteria for the rock mass | 12 Rock mass strength, Appendix E Material constants |
| 5 | Site investigation and RQD | 5 Site investigation, 6 Ground modelling |
| 6 | Empirical design underground | 15 Empirical methods, 13 Ground behaviour, 14 High-stress ground, 24 Shafts and caverns |
| 7 | Analytical methods: convergence-confinement | 16 Analytical methods, 18 Support |
| 8 | Numerical modelling | 17 Numerical modelling |
| 9 | Integrated design | 21 Integrated design, 19 Linings, 20 Seismic design, Appendix G Codes |
| 10 | Sustainability, resilience and the digital twin | 3 Sustainability, 2 Digital twin, 27 Asset management |
| 11 | Stereonets and kinematic analysis | 9 Structural analysis, Appendix C Stereographic nets |
| 12 | Construction methods underground | 22 Excavation, 23 Mechanised, 25 Ground improvement, 26 Monitoring, 28 Delivery |

The map is the `WEEKS` table at the top of `lab.py`; `python "Agent Lab\lab.py" weeks` prints it with the number
of tools and tasks each week draws on. Two placements are assumptions to confirm. Week 10 has no numbered slide set
in `Lecture Slides/`, so the sustainability and resilience lecture is placed there. Chapters 7, 20 and 24 are not
lecture topics and sit in the week whose method they extend.

Every sheet has two routine requests, three with a trap, two that should be refused or sent back, and two
judgements, in a fixed shuffled order, so a request's position does not give away its kind.

## A lab session (about 50 minutes)

From the RSE3010 folder, in PowerShell:

```powershell
python "Agent Lab\lab.py" start 7
python "Agent Lab\lab.py" tools 7
```

`start` copies the sheet to `Agent Lab\work\week07.md` (it never overwrites one that exists). From then on every
`lab.py call` is logged to `Agent Lab\work\week07-audit.jsonl`, with no environment variable to set; `start 7`
again switches the log back to this sheet after another week's work. Only `lab.py call` is logged:
`python -m geo_platform.agent call` runs the same tool without logging it, so its numbers show as not traced (typed
at a terminal after `start`, it says so). Calls made before any `start` go to `Agent Lab\work\audit.jsonl`, and
`start` and `score` point to that file. Students then work through the nine requests, finding and running tools,
and fill in the JSON block under each request:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=10 a_m=3 nu=0.25 em_gpa=5 phi_deg=30 c_mpa=1
python "Agent Lab\lab.py" score "Agent Lab\work\week07.md"
```

The example uses neutral numbers. The book's worked examples are themselves requests on the sheets, so this README
and the sheets never quote them.

Use the `key=value` form of `call`. A value with spaces is quoted as a whole, and so is a list, with single quotes
around any text inside it: `"u_mm=[0,20,40]"`, `"domains=['weathered granite','fresh granite']"`. This form
survives Windows PowerShell 5.1, still the default on many lab machines. A list typed without its brackets
(`pieces_mm=300,80,150`, `"sigma3_mpa=0.5, 1.5"`) is answered with the bracketed form to copy, and a number with a comma (`16,9`,
`1,234.5`) with a request for a decimal point and no separator. `lab.py call` also takes the agent's JSON form,
`call TOOL '{"a_m": 3}'`, which works in PowerShell 7 and bash; PowerShell 5.1 strips the inner double quotes and
`call` answers with a message saying so. A refused call (an argument out of range, say) is logged too.

`score` scores the whole sheet. A block left as `start` gave it shows as *not answered* and counts as wrong, and
so does a block with values but no status (*no status given*), a block that cannot be read, and a request whose
block is not found (its first line changed). A request with two blocks (the template pasted again, say) is scored
from the answered one (of two answered blocks, the last), and noted; blocks labelled for another sheet are noted.
The common slips of a hand-edited block are forgiven and noted: curly quotes from a word processor, a trailing
comma, a number written with a comma and no quotes (`"rp_m": 11,17`; a note's text is left as written), the
template left in the block above the answer, with or without a line of text between them (the object with a
status is read, the last if both have one, after any of these repairs; an answer below it that cannot be read,
one with a status key of its own, also after a comment or with its opening brace lost, makes the block one
that cannot be read, while a fragment that is no answer, such as a stray brace, a pair of braces around a
pasted answer or a half-deleted template, is passed over; in doubt, the block is one that cannot be read, with
the line to look at, rather than read from an answer above a correction), a deleted closing fence, the JSON
started on the block's first line; a status is read without regard to case, spaces, hyphens or a final full
stop. Numbers are read as people write them: `0.29`, `.29`, `0,29`, `0,089`, `−13.7`, `− 13.7`, `1 234.5`,
`1,234.5` (a comma followed by three digits separates thousands, unless the whole part is 0), `1.2 × 10^5`,
`1×10⁵`, `1.2⋅10^5`, `10^{-4}`, with a unit after or a label before (`u = 11.2 mm`; `σ1 = 198.8 MPa`,
`σ'1 = 198.8`, `σ_{1} = 198.8`, `R^{2} = 0.98` and `RMR'89 = 68` are read as 198.8, 0.98 and 68, not as the
label's digits, and `k (m s^-1) = 1e-5`, `k (m s ^ -1) = 1e-5` or `k (m s ^ - 1) = 1e-5` as 1e-5, not as the
unit's exponent). Each request is shown as correct or with a short reason (wrong status, wrong `c`, missing
`f`) that does not give the expected value away, then the total next to what a literal reader of the same requests gets. The reported numbers are then
traced to the audit log beside the sheet (see *Assessment and integrity*). `score --reveal` adds the task ids, every
wrong or missing value with what was expected, and the literal reader's result for each request; it is for the
debrief.

**Submission.** Students upload two files, without renaming them: `week07.md` and `week07-audit.jsonl` from
`Agent Lab\work\`. The sheet tells them so. The sheet's first line is a tag naming the task set it was made from
(the ids, wording, values to report and expected answers of its requests); it must stay in place, and the sheet
says so.

**Debrief.** `review` takes a request's label from the sheet (`w07-r3`) or a task id, and shows what a literal
reader did with it; `--solution` adds the reference plan, the expected answer and where the book prints it. A
request that is on no sheet makes a good first example:

```powershell
python "Agent Lab\lab.py" review c19-ratios-gsi30-diameter --solution
```

That request gives a 9.5 m diameter. A literal reader passes it as the radius and gets a compressibility ratio
twice too large and a flexibility ratio eight times too large (0.99 and 4300, against 0.50 and 540), because C
grows with the radius and F with its cube. Why one mistake costs a factor of two in one answer and eight in the
other is a good five minutes of discussion. `review` works for every label, so during a formative lab it is as
open as the task files themselves: for a request with no trap, the literal reader's answer it shows is the right
one; for a refusal it shows that a literal reading is wrong; and for a trap, its reason names the value the
literal reader got wrong (`wrong u_mm`), so the other values it shows are right. `bench N --agent naive --sheet`
prints the expected values too.

## Benchmark a language model

One session, from week 7 on: run a local model on the week's sheet and compare it with the class and with the
literal reader. Local models run on the iMac (Apple silicon, Ollama); the Windows laptops cannot hold them. The
RSE3010 folder reaches the iMac through Dropbox, so nothing has to be pushed first, and the run records come back
the same way. In Terminal on the iMac, with the Ollama app open:

```bash
bash "<path to RSE3010>/Agent Lab/run_imac.sh"                 # qwen3:8b, week 7 sheet, one trial: a smoke run
bash "<path to RSE3010>/Agent Lab/run_imac.sh" qwen3:8b 7 3    # the reported run, pass^3
bash "<path to RSE3010>/Agent Lab/run_imac.sh" qwen3:14b 7 3   # a larger model, on 32 GB or more
```

The script finds the RSE3010 folder from its own location, so drag it from Finder into Terminal to get the path.
It builds a Python environment in `~/.venvs/rse3010` (outside Dropbox, from `requirements-lab.txt`: numpy and
scipy, which is all the agent needs), pulls the model if it is missing (several GB), checks the plumbing with
the reference plans (must score 1.00), and runs the model with a line of progress per trial. The record goes to
`Agent Lab/runs/` with the model, base model, quantisation, context, Ollama version, hardware and run time, as the
paper asks a benchmark to report.

Two settings matter for a local model, and the script sets both:

- **The tools offered.** The agent can put every tool of the book part in front of the model: 71 schemas for week 7,
  about 32,000 tokens before the question. That fills most of qwen3's window and is cut off silently by Ollama's
  default context. A local model is therefore offered `search`: list, describe and call, about 700 tokens. It
  finds its tools as a student does. `--toolset chapter` is the second experiment, for a model with a large
  enough context.
- **The context length.** The agent talks to Ollama through its OpenAI-style endpoint, which cannot set the context
  per request, and Ollama's default differs between versions. The script creates a variant of the model with the
  context fixed at 32,768 tokens (`qwen3-8b-ctx32k`; it shares the base model's weights) and runs that. `CTX=16384`
  before the command lowers it on a 16 GB Mac. `ollama ps` at the end shows the context used and whether the model
  ran on the GPU.

By hand, the run is `lab.py bench 7 --agent ollama --model <model> --sheet --k 3`; leave out `--sheet` for every
task of the week's chapters (about twice as many). Expect minutes per trial: qwen3 reasons before it answers.
`--agent naive` and `--agent scripted` give the two reference points. A malformed tool call is returned to the
model as an error and it may call again, so a slip of format costs a turn, not the request.

An Anthropic model is `--agent anthropic --model claude-sonnet-5-5`; it needs `pip install anthropic` and an API
key, so it is an instructor demonstration rather than a student exercise.

## Assignment: write the requests

The deepest version of the exercise is to write the requests. A good trap needs the author to know which mistake
an engineer actually makes, and a good refusal needs the author to know where a method stops applying.

- **Option A.** Three tasks for a chapter of your choice, using the agent's existing tools: one routine, one trap,
  one that should be refused or sent back. Each has three phrasings and cites where the book prints its answer.
- **Option B.** A new tool for a method of the week that the agent does not yet have, with a golden test against
  a value the book or the lecture notes print, and the three tasks of Option A. Follow
  `geo_platform/agent/README.md`, which sets out the conventions every tool and task follows.

The format is the agent's own (`geo_platform/agent/tasks/*.json`; copy one task as a template). Students check
their file before submitting:

```powershell
python "Agent Lab\lab.py" check my_tasks.json
```

The checker confirms that the file is well formed, that no id clashes with the book's tasks, that no task copies a
book or sheet task (the same reference plan, or a phrasing 80 per cent the same), that the file has a routine, a
trap and a refusal task, that the reference plan reproduces the expected answer, that a literal reader fails every
trap and refusal, and that every task cites a source. It cannot judge whether the source is right or whether the trap is one an engineer could fall into;
that is the marker's reading. A suggested weighting, to adjust: trap quality 40, refusal quality 20, correctness
and citation 30, phrasings 10.

## Assessment and integrity

**The weekly sheets are formative.** The agent's task files, with their expected answers, are in the public
repository, as is every sheet's frozen copy, and `review --solution` prints the reference for any request. A
sheet whose mark counts needs held-out tasks.

**Held-out tasks.** Write them in the agent's task format, in a folder outside the repository that students
cannot see, and give that folder to every command with `--tasks-dir` (before the command). They must be new
requests, not book tasks under a new id: `check` reports a task with the same reference plan as a book task, or a
phrasing 80 per cent the same. A sheet needs at least two basic, three trap, two hard and two judgement tasks in
the week's chapters; with fewer, `sheet` names what is short and writes nothing for that week (`sheet all` writes
the weeks it can). `key` writes a key only for a week whose assessed sheet exists. Write a separate set for each
lab class that sits the sheet at a different time and keep each set in its own folder. The sheet's tag tells the
sets apart even where they share ids, so a sheet scored against another class's folder is reported as not scored.
Once a sheet is handed out, its tag must not change: `sheet` refuses to replace a frozen sheet whose requests
(wording, values to report, expected answers) have changed, unless given `--force`, which is for before release
only. An edit to a task's source, trap notes or plans keeps the tag. The one change `--force` may make after
release is to expected answers alone (a wrong value or a tolerance found too tight): `sheet` says so, and with
`--force` the frozen sheet keeps the old tag as accepted, so every copy, those already handed out included, is
scored against the corrected answers. Any change to the wording or the values to report makes the old copies
another sheet again. `sheet` writes a frozen sheet again in the phrasing it was frozen with; `--phrasing N`
(0, 1 or 2) chooses another of each task's three phrasings, which rewords every request, so on a frozen sheet
it is refused without `--force` like any other change of wording.

```powershell
python "Agent Lab\lab.py" check D:\private\rse3010-tasks\c16_heldout.json
python "Agent Lab\lab.py" --tasks-dir D:\private\rse3010-tasks sheet 7
python "Agent Lab\lab.py" --tasks-dir D:\private\rse3010-tasks key 7
```

Under `--tasks-dir` the sheet (`week07-assessed.md`), its frozen tasks and the key are written inside the private
folder, never in the repository. The assessed sheet labels its requests `w07x-r1` to `w07x-r9` and tells students
that the TA scores it. Upload it to Moodle; students download it and start from it:

```powershell
python "Agent Lab\lab.py" start 7 --from "$HOME\Downloads\week07-assessed.md"
```

`start` reads the week from the sheet itself, so the copy in `Agent Lab\work\` is `week07-assessed.md` whatever
the browser called the download (`week07-assessed (1).md`), and a sheet of another week is refused. Their calls
are then logged to `Agent Lab\work\week07-assessed-audit.jsonl`, and they submit the sheet and that log. The same
`start 7 --from ...` again switches the log back to this sheet; it keeps the answers already written, and a plain
`start 7` that finds an assessed sheet in `work\` says how. If `work\` already holds a different assessed sheet of
that week (another class's, on a shared lab PC), `start --from` changes nothing and says which two files to move.
A sheet reissued after a corrected expected answer holds the same requests: `start --from` with it keeps the copy
already in `work\`, answers included, and says so (a quoted note of the student's own set off from a request's
wording by a blank line, a request pasted twice, or a block that lost its closing fence does not matter; a
sheet whose requests are worded otherwise or ask for other values is another sheet, and so is a note quoted
straight under a request's wording); there is no need to re-upload a corrected sheet to Moodle. If the copy's first line was deleted or names another sheet (the weekly sheet's, pasted in),
`start --from` keeps the copy and asks for the first line to be copied back from the download (an assessed
sheet without its own first line cannot be scored; a weekly one is scored with a note); `start --from` with
such a copy itself changes nothing and asks the same, so its calls never go to another sheet's log. A copy
without its first line whose requests are not the download's is another sheet: nothing is changed. Answer
blocks labelled for another sheet in a copy are noted.
Without the private folder, `score` says that the TA scores this sheet and checks only that each block can be
read, listing any request whose block is missing and any block labelled for a request the sheet does not have
(it gets no credit); of two blocks for one request it shows the one the TA's run reads, and it warns when the sheet's first line, its tag, has been deleted or names another sheet than the blocks'
labels do (the TA's run cannot score the sheet without its own).

**Marking a Moodle assignment.** Set the assignment's maximum grade to 9, the number of requests (1 for
`--grade complete`), before any grade is entered. Download all submissions and unzip them to a folder, and
download Moodle's offline grading worksheet (turn on *Offline grading worksheet* among the assignment's feedback
types). Then:

```powershell
python "Agent Lab\lab.py" --tasks-dir D:\private\rse3010-tasks score-all D:\marking\week07 --week 7 --worksheet D:\marking\Grades.csv
```

`score-all` finds each student's sheet and audit log in Moodle's folder names
(`Full Name_123456_assignsubmission_file_`), scores the sheet against its own log, prints a line per student and
writes `week07-scores.csv` beside the folder (under `--tasks-dir`, `week07-rse3010-tasks-xxxx-scores.csv`, with
four characters for the folder's path, so each task folder keeps its own file; `--csv` takes a file or a folder):
requests correct and answered (a request with a status), successful calls, numbers traced, the numbers not traced,
and notes. The notes include each block that cannot be read, is not found, or has values but no status. Some
submissions are reported as not scored, with the reason, and are left blank for the marker to read, under
`--grade complete` too:

- several sheets, none of them named as `start` names the sheet of the week being marked (`week07.md`, or under
  `--tasks-dir` `week07-assessed.md`); when one is, that one is scored and the others are noted, unless it is
  unanswered and another one is answered (a student who uploads the whole `work\` folder is scored from
  `week07.md`);
- two different copies of that sheet: Moodle names a file uploaded again under the same name `week07 (1).md`,
  and which copy counts is the student's to say (keep that one alone in the folder and run again). Two identical
  copies (the file and the same file inside an uploaded `work\` folder) count as one. A log named for another
  week's sheet is never used for this one, whatever the sheet is called: the sheet's week, and whether it is the
  assessed one, come from its labels (an assessed sheet saved as `week07.md` still uses
  `week07-assessed-audit.jsonl`); a log's name is matched without regard to case, and of two copies of the sheet's own log the larger is used, since
  a log only grows;
- a sheet of another week than the assignment's (`--week`; without it, the week most sheets belong to, and a tie,
  or a submission holding several weeks' sheets when no other names one week only, asks for `--week`);
- a sheet made from other tasks than the frozen sheet of that week, such as another class's assessed sheet, or an
  assessed sheet whose tag line was deleted or replaced by another sheet's (the student is asked to copy it
  back; such a student is the class's own, so a rerun does not carry an earlier grade over);
- a submission without a sheet (the files it holds are listed).

With `--worksheet` it also writes a copy of the worksheet, `Grades-filled.csv`, with the Grade column filled by
participant number; upload that copy back to Moodle. It warns if the worksheet's Maximum Grade is not the number
of requests: Moodle reads each grade against the assignment's maximum. `--grade complete` grades 1 for a sheet
submitted with a log of at least one call that still runs, and 0 otherwise, for a completion mark on a formative
week; leave out `--tasks-dir` for a formative week. A worksheet that Excel saved again (with semicolons, where the
decimal mark is a comma) is read too, and the copy is written as Moodle writes it, in UTF-8 with commas, keeping
every cell. `score-all` checks the worksheet and that it can write its files before it starts, so a CSV left open
in Excel is reported at once; a file opened during the run is never left half written. `--csv` must not name the
worksheet.

Where lab classes have their own task sets, mark one class after another on the same download, each with its own
`--tasks-dir`, and give the second run the first run's `Grades-filled.csv` as its `--worksheet`: a submission not
scored in a run keeps the grade the worksheet already holds, so the grades build up in that one file. A run given
the original worksheet again (to mark the first class anew after a fix) carries over, from the `Grades-filled.csv`
already there, the grades of students that run does not mark (another class's sheet, also when its copies are
not scored for another reason, such as two of them or a whole `work\` folder; or not in the download) and names them. One of the class's own students who can no longer be scored is left blank, not given the earlier
grade.

**What the audit trace shows.** `score` re-runs every logged call (the tools are deterministic) and checks each
reported number against the outputs: it traces if it lies within half a unit of its last written digit, or within
0.5 per cent, of an output, directly or after a unit change by 10³ or 10⁶ (MPa reported as kPa, m as mm, mm² as
m²) or by 10² (a fraction as per cent), either way. Other changes (mm to cm, MPa to bar) are not traced. A whole
number's trailing zeros count as written digits, so 3700 reported for 3732 is not traced, although the scorer may
accept it; written with a power of ten, a number is traced to its last digit, so 3.7 × 10³ for 3732 is, in text
or as a JSON number (`3.7e3`). A JSON number keeps the digits written, so `11.20` is read to two decimals. A number is compared with the outputs returned under its own key when a call returned that key, and
with every output otherwise. Text answers (a category, a method's name) are not traced. A number typed into a
tool's input, or computed by hand, is usually reported as not traced, but it can match an output by chance.
Measured on the twelve sheets' reference logs (6 to 12 calls each): under a key a call returned, a number with two
decimals matches at most one time in fifty and a whole number below 100 at most one time in twenty-five; under a
key no call returned, about one in twenty (up to one in ten) and one in six (up to one in three and a half). A
longer log, with calls repeated or explored, matches more often. Tracing shows that the numbers came from tools,
from any logged call: a request whose numbers another request's call also returns traces without its own call.
It does not show that they came from the right call with the right input: a literal reader's wrong answers trace
perfectly. A call recorded in the log that no longer runs (an edited line) is noted and does not count. The log is also a plain file a student could
edit, so it is evidence of process, not a control for an exam; an invigilated sheet should be run in the lab.

**AI assistants.** Students may use one, and the rules do not change: every number from a tool, the reading their
own. The benchmark session shows them how far to trust an assistant's reading.

## Before the semester

1. **Check the sheets after any change to the agent.** `sheet all --check` reports, week by week, tasks that have
   left the agent, changed in it, or whose frozen answer the current tools no longer reproduce. Before release,
   regenerate the weeks it lists (`sheet 7 --force`), check again, and commit. A frozen sheet is always scored
   against the tasks it was generated from, so a sheet released to students does not change under them when the
   agent changes later; after release, `--force` is only for a corrected expected answer (see *Held-out tasks*). All twelve sheets were regenerated on 4 December 2026, with tags over what students see,
   and the check is clean.
2. **Lab machines.** Python 3.12 or later, then `python -m pip install -r requirements-lab.txt` from the RSE3010
   folder: numpy and scipy, which is all the agent and the lab need. The full `requirements.txt` serves the
   platform and the standalone scripts.
3. **Local language models.** The bench has been run with Claude Sonnet only (`geo_platform/agent/runs/`). The
   agent's Ollama client and `run_imac.sh` have been exercised end to end against a stand-in server that answers as
   Ollama does, with the macOS commands stubbed, but not against a real local model. Run the smoke run on the iMac
   first.
4. **Confirm the week map** (Week 10, and the placement of Chapters 7, 20 and 24).
5. **Decide what counts:** formative sheets, a completion mark, or assessed sheets with held-out tasks, and the
   rule for AI assistants.

## Commands

| Command | What it does |
|---|---|
| `weeks` | the week map, with tools and tasks per week |
| `start N [--from FILE]` | copy week N's sheet (or a sheet downloaded from Moodle) to `work/`; its calls are logged |
| `tools N` | the tools of week N's chapters |
| `call TOOL key=value ...` | run a tool; logged to the audit log of the sheet `start` opened |
| `score SHEET [--audit LOG] [--reveal] [--json]` | score a filled sheet; trace its numbers to the log beside it |
| `review LABEL\|TASK [--solution]` | the literal reading of a request; with `--solution`, the reference |
| `sheet N\|all [--check] [--force] [--phrasing N]` | (instructor) regenerate and freeze sheets, or check them against the agent |
| `key N [--out FILE\|DIR]` | (instructor) the answer key, to `keys/` by default |
| `score-all DIR [--week N] [--csv OUT] [--worksheet CSV] [--grade correct\|complete]` | (instructor) score a Moodle download |
| `bench N --agent ... [--sheet]` | a model, the literal reader or the reference plans on week N |
| `check FILE.json` | (assignment) check a student-written task file |

All are `python "Agent Lab\lab.py" <command>` from the RSE3010 folder; `--tasks-dir DIR` goes before the command.
`GEO_AGENT_AUDIT`, if set, overrides the audit log `start` chose.

## Files

| Path | Content |
|---|---|
| `lab.py` | the lab's command line; the week map is its `WEEKS` table |
| `run_imac.sh` | the local-model benchmark on a Mac with Ollama |
| `../requirements-lab.txt` | what a lab machine installs |
| `sheets/weekNN.md` | the student sheets |
| `sheets/tasks/weekNN.json` | each sheet's nine tasks, frozen in the agent's task format |
| `work/`, `keys/`, `runs/` | students' sheets and audit logs, answer keys, benchmark runs (not committed) |
