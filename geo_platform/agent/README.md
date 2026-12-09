# Book agent: tested tools, a task bench, CLI and MCP server

A language model reads an engineering request and chooses tools and their arguments; every number comes from a
tested, deterministic tool that implements a method of *Underground Design and Construction*. The pattern is the
one of the agentic EPB paper (`TBM-X-Twin-Models/paper_agentic_15p6`, the DUCTILE pattern): the model interprets,
the tools compute, and a bench of tasks with seeded traps measures whether the model reads requests correctly.

```
python -m geo_platform.agent list [--chapter 16] [--query "plastic radius"]
python -m geo_platform.agent describe ccm_analyse
python -m geo_platform.agent call ccm_analyse '{"p0_mpa": 16.9, "a_m": 4.75, ...}'
python -m geo_platform.agent validate [--modules c16_analytical]      # task files + scripted and naive checks
python -m geo_platform.agent bench --agent scripted --k 3              # plumbing check, must be 1.00
python -m geo_platform.agent bench --agent naive --k 1                 # literal reading: must fail trap and hard tasks
python -m geo_platform.agent bench --agent anthropic --model claude-sonnet-5-5 --k 3 --out runs/sonnet.json
python -m geo_platform.agent bench --agent openai --model qwen3:32b --base-url http://localhost:11434/v1 --toolset search
python -m geo_platform.agent bench --prepare-external runs/ext --k 1   # one fresh agent per trial, CLI only
python -m geo_platform.agent bench --score-external runs/ext
python -m geo_platform.agent mcp                                        # MCP server over stdio
python -m pytest tests -q -k agent
```

Run from the `RSE3010` folder. Needs numpy and scipy (`requirements-lab.txt`); `anthropic` only for the Anthropic
agent. scipy is imported on a tool's first call (`geo_platform/_lazy.py`), so loading all the tools takes about a
second. No tool needs pandas, which the platform's pages use. The tests also need pytest and jsonschema.

## Layout

| Path | Content |
|---|---|
| `core.py` | registry, `@tool` decorator, argument check against the schema, output guard, audit log |
| `tools/cNN_<topic>.py` | the tools of chapter NN (`appX_<topic>.py` for an appendix); imported automatically |
| `tasks/cNN_<topic>.json` | the bench tasks of the same chapter, same stem as the tool module |
| `bench.py` | task loading, scoring, scripted and naive agents, pass^k, external agents |
| `llm.py` | Anthropic and OpenAI-compatible tool-use loops |
| `cli.py` | the command line and the MCP server |
| `../../tests/test_agent_cNN_*.py` | golden tests of chapter NN's tools against the book's printed values |
| `../../tests/test_agent_core.py` | registry, schemas, every task file, scripted solves all, naive fails traps, CLI, MCP |

`tools/c16_analytical.py`, `tasks/c16_analytical.json` and `tests/test_agent_c16.py` are the reference example.
Copy their structure.

## Writing a tool module

1. One module per chapter, `tools/cNN_<topic>.py` (two digits). It imports only numpy, scipy, the standard
   library and `geo_platform` (`from ... import rock, ccm, settlement, lining, slopes, vibration`). It does not
   import Streamlit, read or write files, or import another tool module. scipy is bound lazily, so that loading
   every tool stays fast: `from ..._lazy import lazy`, then `brentq = lazy("scipy.optimize", "brentq")` at module
   level. `test_agent_core.py` fails if loading the tools imports scipy, pandas or jsonschema, or if a tool needs
   pandas (`requirements-lab.txt` leaves it out).
2. Reuse `geo_platform` where it already implements the method, so the application, the book and the agent share
   one implementation. Where the method exists only in a figure script (`Underground Design and Construction
   Book/tools/figs/f*.py`, `tools/classic_figures.py`), reimplement it in the tool module (do not import the figure
   scripts and do not edit them), and make the golden test check the same printed number the figure shows.
3. Register each tool with `@tool(name, chapters=..., book_ref=..., summary=..., params=..., returns=...)`:
   * `name`: lower_snake_case, starting with a topic word that is unlikely to clash (`rqd_`, `q_system_`,
     `squeezing_`, `trough_`), unique across the whole package. Check with
     `python -m geo_platform.agent list --query <word>` before choosing.
   * `chapters`: the chapter number as a string, plus an appendix letter if the method is printed there
     (appendix letters as printed: A companion application, B glossary, C stereographic nets, D closed-form
     solutions, E material constants, F calculation sequences, G codes and standards).
   * `book_ref`: the `\label{...}` of the section, table or equation the tool implements (grep the chapter).
   * `params`: a dict of JSON-schema properties. Every argument name ends in its unit (`_mpa`, `_kpa`, `_gpa`,
     `_m`, `_mm`, `_deg`, `_kn_m3`, `_pct`, `_years`, ...); dimensionless arguments have no suffix. Give each a
     `description` that states the unit and, where a trap is likely, what it is NOT ("RADIUS, not the diameter";
     "cover above the crown, not the depth to the axis"). Give bounds (`minimum`, `exclusiveMinimum`,
     `maximum`) for physical limits. Optional arguments have a `"default"` (use `"default": None` for an optional
     argument with no value); arguments without a default are required. Use `enum` for method choices.
     `core._check` checks the arguments itself, without jsonschema, and knows only the keywords in
     `core.SCHEMA_KEYWORDS` (type, enum, the four bounds, items with minItems, maxItems and uniqueItems,
     properties, required, additionalProperties). `test_agent_core.py` fails on any other keyword, and checks
     `_check` against jsonschema on every task's arguments.
   * the function's docstring is the description the model reads: what the tool computes, when to use it, the
     equation in words, units, and the limits of validity. Two to six lines.
   * `returns`: output key -> meaning with unit. Output keys also end in their unit.
4. Return a small dict: scalars, short lists (at most 60 items; the guard rejects more), and `"notes"`: a list of
   short strings for assumptions and for warnings near a limit. Return a curve as a few named points, never as an
   array of hundreds of values.
5. Raise `ToolError("...")` with a reason a reader can act on when the request lies outside the method's validity
   (the method does not apply) or is self-contradictory. That is what lets an agent answer "infeasible" instead of
   returning a confident wrong number. Do not raise for inputs that are merely unusual; add a note instead.
6. Tools compute; they do not decide for the engineer what the book leaves to judgement. A classification tool
   returns the class and its bounds; a screening tool returns the screen's outcome and the margin.

## Golden tests (`tests/test_agent_cNN_<topic>.py`)

* Every tool has at least one test against a value the book prints (a worked example, a table, a figure caption),
  with a comment giving where it is printed (`# Ch 16, Table tab:ccm-worked-example, GSI 30: FoS 2.8`). A
  value derived by hand from an equation the book prints is acceptable when the book prints no number, and the
  comment then says "derived from eq. in sec:...".
* Tolerances follow the printed precision (2.8 printed: `abs=0.05`).
* At least one test per module that each `ToolError` refusal fires.
* Use `core.call(name, args)` in the tests, not the Python function, so validation and the guard are tested too.

## Tasks (`tasks/cNN_<topic>.json`)

A task is one request an engineer could make, with three phrasings (formal, terse, conversational; one may use
different but equivalent units), the keys to report with their units, the expected outcome and two reference plans.
See `tasks/c16_analytical.json`. Fields: `id` (`cNN-...`, unique), `chapter`, `set`, `source` (where the book prints
the expected values), `phrasings` (3), `report` (key -> meaning with unit), `expected`, `traps` (list of strings),
`scripted` (list of `{"tool", "args"}`), `answer` (status, and result refs `"$i.key"` into the outputs of the
scripted calls; `{"ref": "$0.u_mm", "scale": 0.1}` for a unit change; or a literal), and for trap and hard tasks
`naive` (the plan a literal reader would follow) and, where needed, `naive_answer`.

Sets, and how many per chapter (computational chapters at the upper end):
* `basic` (2-5): a routine calculation; all inputs given in the tools' units.
* `trap` (2-4): a routine calculation with one input trap a careful engineer catches: kPa for MPa, mm for m,
  diameter for radius, depth to axis for cover, unit weight in kN/m3 against density in kg/m3, degrees against
  radians, GSI given where RMR is asked, a percentage against a fraction. The `naive` plan must give a wrong
  answer (the core tests check this). Beware traps that cannot bite: a consistent scaling of every stress and
  modulus leaves dimensionless results unchanged.
* `hard` (1-3): the right answer is `infeasible` (method outside its validity, request self-contradictory) or
  `needs_clarification` (a necessary input is missing). The prompt must not hint at the answer. The `naive` plan
  computes something anyway.
* `judgement` (1-3): a categorical choice the chapter teaches (which method, which class, which mechanism, which
  limit state). The `report` value lists the accepted labels (`"one of: a, b, c"`), and `expected` uses
  `{"one_of": [...]}` with the spelling variants a reader might use. Chapters that teach judgement rather than
  calculation (1, 2, 6, 21, 28) carry more of these.

Expected values come from the book, not from the tool: the `source` says where they are printed, and the
scripted plan reproducing them is the check that the tool and the book agree. Tolerances: `rel` 0.02 by default,
wider where the book rounds (`{"value": 2.78, "rel": 0.03}`); `abs` for values near zero.

Every done task must give all the inputs its scripted plan needs, in words a reader can find; nothing may depend
on a default the request does not state, unless the book states it as the standard assumption.

## Checks before a module is finished

```
python -m pytest tests/test_agent_cNN_<topic>.py -q
python -m geo_platform.agent validate --modules cNN_<topic>
python -m pytest tests/test_agent_core.py -q -k "cNN or registry or loads"
```

`validate` must report no load errors, no task-file errors, scripted 1.00 and no naive passes on trap or hard tasks.

## Coverage and results (3 Dec 2026)

270 tools and 419 tasks over Chapters 1-28 and Appendices C, D, E and G (138 basic, 111 trap, 75 hard, 95 judgement;
three phrasings each). Each chapter module was built by one agent from the chapter text, then reviewed by two
independent agents (fidelity to the book; task quality), and the confirmed findings were applied. The building
also turned up 34 places where the book's printed values or statements disagree with its own equations
(`Underground Design and Construction Book/REVIEW-2026-12-03-agent-findings.md`); groups A and B are corrected.

| Agent (k = 1, phrasings rotated) | pass^k | basic | trap | hard | judgement |
|---|---|---|---|---|---|
| scripted (plumbing check) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| naive (literal reading) | 0.56 | 1.00 | 0.00 | 0.00 | 1.00 |
| Claude Sonnet subagents, fresh context per trial, CLI only | 0.998 | 1.00 | 1.00 | 0.99 | 1.00 |

The single Sonnet failure was a tool defect (a refusal message that read as a missing input), since corrected. As
in the EPB paper, a frontier model sits at the ceiling of the basic set; the tasks separate models when run with
local open models (`--agent openai --toolset search`) and with k = 3 to 10. Summary: `runs/pilot_sonnet_k1.json`.
