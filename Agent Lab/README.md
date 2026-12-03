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
$env:GEO_AGENT_AUDIT = "Agent Lab\work\week07-audit.jsonl"
python "Agent Lab\lab.py" tools 7
```

`start` copies the sheet to `Agent Lab\work\week07.md` (it never overwrites one that exists). The environment
variable makes every tool call append to an audit log. Students then work through the nine requests, finding and
running tools, and fill in the JSON block under each request:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=16.9 a_m=4.75 nu=0.22 em_gpa=2.12 phi_deg=23.8 c_mpa=1.72
python "Agent Lab\lab.py" score "Agent Lab\work\week07.md" --audit "Agent Lab\work\week07-audit.jsonl"
```

Use the `key=value` form of `call`. A list argument is quoted as a whole: `"encountered_lengths_m=[60,90,80,70]"`.
The agent's own JSON form, `call TOOL '{"a_m": 4.75}'`, works in PowerShell 7 and bash. Windows PowerShell 5.1,
still the default on many lab machines, strips the inner quotes, and the call fails.

`score` prints each request as correct or wrong with the reason, next to what a literal reader of the same
requests gets. It then traces the reported numbers to the audit log (see *Assessment and integrity*).

**Debrief.** `review` shows what a literal reader did with a request, and `--solution` adds the reference plan, the
expected answer and where the book prints it:

```powershell
python "Agent Lab\lab.py" review c16-gsi30-plastic-radius-units --solution
```

That request gives the stresses in kPa. A literal reader passes 16 900 to a tool that takes MPa, and gets the
plastic radius *right* (11.17 m, since R_p/a does not change when every stress is scaled together) and the wall
convergence a thousand times too large. Why one answer survives the mistake and the other does not is a good
five minutes of discussion.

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
It builds a Python environment in `~/.venvs/rse3010` (outside Dropbox, with only numpy, scipy, pandas and
jsonschema, which is all the agent needs), pulls the model if it is missing (several GB), checks the plumbing with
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

The checker confirms that the file is well formed, that no id clashes with the book's tasks, that the reference
plan reproduces the expected answer, that a literal reader fails every trap and refusal, and that every task cites
a source. It cannot judge whether the source is right or whether the trap is one an engineer could fall into;
that is the marker's reading. A suggested weighting, to adjust: trap quality 40, refusal quality 20, correctness
and citation 30, phrasings 10.

## Assessment and integrity

**The weekly sheets are formative.** The agent's task files, with their expected answers, are in the public
repository, as is every sheet's frozen copy. For an assessed sheet, write held-out tasks in the same format in a
folder outside the repository and give that folder to every command:

```powershell
python "Agent Lab\lab.py" --tasks-dir D:\private\rse3010-tasks sheet 7
python "Agent Lab\lab.py" --tasks-dir D:\private\rse3010-tasks score submitted\week07-s123.md
```

Under `--tasks-dir` the sheets, their frozen tasks and the keys are written inside the private folder, never in the
repository. A student scoring an assessed sheet without that folder sees only "unknown task id".

**What the audit trace shows.** `score --audit` re-runs every logged call (the tools are deterministic) and checks
that each reported number appears in a call's output or input. It accepts a power-of-ten unit change, rounded to
the precision the number is written in. A number typed in is reported as not traced. Tracing shows that the
numbers came from tools. It does not show that they came from the right call with the right input: a literal
reader's wrong answers trace perfectly. The log is also a plain file a student could edit, so it is evidence of
process for formative work, not a control for an exam; an invigilated sheet should be run in the lab.

**AI assistants.** Students may use one, and the rules do not change: every number from a tool, the reading their
own. The benchmark session shows them how far to trust an assistant's reading.

## Before the semester

1. **The agent is not yet committed.** `geo_platform/agent` is being finished in another working session; the lab
   reads it only through `bench.load_tasks`, the tools and the scorer.
2. **Freeze the sheets after the agent settles.** `sheet all --check` reports, week by week, tasks that have left
   the agent, changed in it, or whose frozen answer the current tools no longer reproduce. Regenerate the weeks it
   lists (`sheet 7`), check again, and commit. A frozen sheet is always scored against the tasks it was generated
   from, so a sheet released to students does not change under them when the agent changes later.
3. **Lab machines.** Python 3.12 or later, then `python -m pip install -r requirements.txt` from the RSE3010
   folder (it includes `jsonschema`, which the tools need for their argument checks; `lab.py` warns if it is
   missing).
4. **No language model has been run yet.** The agent's Ollama client and `run_imac.sh` have been exercised end to
   end against a stand-in server that answers as Ollama does, with the macOS commands stubbed, but not against a
   real model. Run the smoke run on the iMac first.
5. **Confirm the week map** (Week 10, and the placement of Chapters 7, 20 and 24).

## Commands

| Command | What it does |
|---|---|
| `weeks` | the week map, with tools and tasks per week |
| `start N` | copy week N's sheet to `work/` to fill in |
| `tools N` | the tools of week N's chapters |
| `call TOOL key=value ...` | run a tool; logged when `GEO_AGENT_AUDIT` is set |
| `score SHEET [--audit LOG]` | score a filled sheet; trace its numbers to the log |
| `review TASK [--solution]` | the literal reading of a request; with `--solution`, the reference |
| `sheet N\|all [--check]` | (instructor) regenerate and freeze sheets, or check them against the agent |
| `key N` | (instructor) the answer key, to `keys/` |
| `bench N --agent ... [--sheet]` | a model, the literal reader or the reference plans on week N |
| `check FILE.json` | (assignment) check a student-written task file |

All are `python "Agent Lab\lab.py" <command>` from the RSE3010 folder; `--tasks-dir DIR` goes before the command.

## Files

| Path | Content |
|---|---|
| `lab.py` | the lab's command line; the week map is its `WEEKS` table |
| `run_imac.sh` | the local-model benchmark on a Mac with Ollama |
| `sheets/weekNN.md` | the student sheets |
| `sheets/tasks/weekNN.json` | each sheet's nine tasks, frozen in the agent's task format |
| `work/`, `keys/`, `runs/` | students' sheets and audit logs, answer keys, benchmark runs (not committed) |
