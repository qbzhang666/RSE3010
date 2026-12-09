"""Tool registry of the book agent.

The pattern follows the agentic EPB paper (TBM-X-Twin-Models/paper_agentic_15p6): a language model reads the
request and chooses tools and their arguments; every number comes from a tested, deterministic tool. Each tool is
a plain Python function of JSON-serialisable keyword arguments that returns a JSON-serialisable dict. It is
registered with the ``@tool`` decorator, which records the chapter it belongs to, the book label it implements,
and a JSON schema for its arguments.

    from geo_platform.agent import core
    core.load_all()
    core.call("ccm_ground_reaction", {"p0_mpa": 16.9, "a_m": 4.75, ...})

Conventions every tool follows (see README.md in this folder):
  * argument names carry their unit: ``_mpa``, ``_kpa``, ``_gpa``, ``_m``, ``_mm``, ``_deg``, ``_kn_m3``, ``_pct``;
    dimensionless arguments carry none. Output keys follow the same rule.
  * a request outside a method's validity raises ``ToolError`` with the reason (the agent should then answer
    "infeasible"); a request inside it but near a limit returns normally with the reason in ``notes``.
  * outputs are small: the guard rejects any list longer than ``MAX_SERIES`` numbers, so curves are returned as
    a few named points, not as arrays.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import json
import math
import numbers
import os
import pkgutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

MAX_SERIES = 60          # longest list a tool may return
UNIT_SUFFIXES = ("_mpa", "_kpa", "_gpa", "_pa", "_kn", "_mn", "_kn_m", "_kn_m3", "_knm_m", "_mn_m", "_m", "_mm",
                 "_cm", "_km", "_deg", "_pct", "_m3", "_m2", "_s", "_min", "_h", "_d", "_yr", "_years", "_per_m",
                 "_m_s", "_mm_s", "_l_min", "_m3_d", "_t", "_kg", "_tco2e", "_kgco2e", "_mj_m3", "_kj_m2", "_db",
                 "_hz", "_c", "_k")


class ToolError(ValueError):
    """Raised when a request lies outside a method's validity or is self-contradictory."""


@dataclass
class Tool:
    name: str
    chapters: tuple[str, ...]          # e.g. ("16",) or ("16", "F") for an appendix
    book_ref: str                      # the LaTeX label the tool implements, e.g. "sec:ccm-components"
    summary: str                       # one line
    params: dict                       # JSON schema of the arguments (type: object)
    fn: Callable[..., dict]
    description: str = ""              # full text for the model: what, when, units, limits
    returns: dict = field(default_factory=dict)   # output key -> meaning with unit

    def schema(self, style: str = "anthropic") -> dict:
        desc = self.description or self.summary
        desc = f"{desc}\nBook: Chapter {', '.join(self.chapters)} ({self.book_ref})."
        if self.returns:
            desc += "\nReturns: " + "; ".join(f"{k}: {v}" for k, v in self.returns.items())
        if style == "anthropic":
            return {"name": self.name, "description": desc, "input_schema": self.params}
        if style == "mcp":
            return {"name": self.name, "description": desc, "inputSchema": self.params}
        return {"type": "function", "function": {"name": self.name, "description": desc, "parameters": self.params}}


REGISTRY: dict[str, Tool] = {}


def tool(name: str, *, chapters, book_ref: str, summary: str, params: dict, returns: dict | None = None):
    """Register a function as a tool. ``params`` is the ``properties`` dict, or a full object schema."""
    def wrap(fn):
        if name in REGISTRY and REGISTRY[name].fn is not fn:
            raise ValueError(f"duplicate tool name {name}")
        schema = params if params.get("type") == "object" else {
            "type": "object", "properties": params,
            "required": [k for k, v in params.items() if "default" not in v],
            "additionalProperties": False}
        chs = tuple(str(c) for c in (chapters if isinstance(chapters, (list, tuple)) else [chapters]))
        REGISTRY[name] = Tool(name, chs, book_ref, summary, schema, fn,
                              (fn.__doc__ or "").strip(), dict(returns or {}))
        return fn
    return wrap


_LOADED = False
_AUDIT_WARNED = False
LOAD_ERRORS: dict[str, str] = {}      # module -> error; a broken module does not stop the others loading
MODULE_OF: dict[str, str] = {}        # tool name -> module that registered it


def load_all() -> dict[str, Tool]:
    """Import every module in geo_platform.agent.tools (each registers its tools). A module that fails to import
    is recorded in LOAD_ERRORS and skipped; the tests require LOAD_ERRORS to be empty."""
    global _LOADED
    if not _LOADED:
        from . import tools as pkg
        for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
            if m.name.startswith("_"):
                continue
            before = set(REGISTRY)
            try:
                importlib.import_module(f"{pkg.__name__}.{m.name}")
            except Exception as e:                       # noqa: BLE001 - report, do not stop the others
                LOAD_ERRORS[m.name] = f"{type(e).__name__}: {e}"
                continue
            for n in set(REGISTRY) - before:
                MODULE_OF[n] = m.name
        _LOADED = True
    return REGISTRY


def _py(v: Any) -> Any:
    """numpy and tuples to plain JSON types; non-finite floats to None."""
    if isinstance(v, dict):
        return {str(k): _py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_py(x) for x in list(v)]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


def _guard(v: Any, path: str = "") -> None:
    if isinstance(v, dict):
        for k, x in v.items():
            _guard(x, f"{path}.{k}")
    elif isinstance(v, list):
        if len(v) > MAX_SERIES:
            raise ToolError(f"output {path or 'list'} has {len(v)} items; tools return at most {MAX_SERIES}")
        for i, x in enumerate(v):
            _guard(x, f"{path}[{i}]")


# The JSON-schema keywords the tools' argument schemas use. _check implements exactly these, with jsonschema's
# meaning and wording on JSON-decoded values (dict, list, str, int, float, bool, None; numpy numbers count as
# numbers); the core tests fail if a tool uses any other keyword, and they compare _check with jsonschema on every
# task's arguments and on altered ones. Importing jsonschema costs one to four seconds, which every lab command and
# the MCP server's start would pay, so it is used only by the tests.
SCHEMA_KEYWORDS = {"type", "description", "default", "enum", "minimum", "maximum", "exclusiveMinimum",
                   "exclusiveMaximum", "items", "minItems", "maxItems", "uniqueItems", "properties", "required",
                   "additionalProperties"}


class _SchemaError(Exception):
    def __init__(self, where: str, message: str):
        super().__init__(message)
        self.where, self.message = where, message


def _is_type(v: Any, x: str) -> bool:
    if x == "null":
        return v is None
    if x == "boolean":
        return isinstance(v, bool)
    if isinstance(v, (bool, np.bool_)):
        return False
    if x == "integer":
        return isinstance(v, numbers.Integral) or (isinstance(v, numbers.Real) and float(v).is_integer())
    if x == "number":
        return isinstance(v, numbers.Real)
    if x == "string":
        return isinstance(v, str)
    if x == "array":
        return isinstance(v, list)
    if x == "object":
        return isinstance(v, dict)
    return True


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _same(a: Any, b: Any) -> bool:
    """JSON equality: true and 1 differ, also inside lists and objects; 1 and 1.0 are equal."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return isinstance(a, (bool, np.bool_)) == isinstance(b, (bool, np.bool_)) and a == b


def _ints(s: dict, v: Any) -> Any:
    """Python ints where the schema says integer: JSON's 16.0 is the integer 16 (and so is numpy's 16.0 or int64
    16 from a caller in Python), and a tool that counts with it (range, list repetition) needs an int."""
    if s.get("type") == "integer" and _is_number(v) and not isinstance(v, int) and float(v).is_integer():
        return int(v)
    if isinstance(v, list) and isinstance(s.get("items"), dict):
        return [_ints(s["items"], x) for x in v]
    if isinstance(v, dict):
        props = s.get("properties", {})
        return {k: _ints(props[k], x) if k in props else x for k, x in v.items()}
    return v


def _items(n: int) -> str:
    return f"{n} item" + ("" if n == 1 else "s")


def _check(s: dict, v: Any, where: str = "") -> None:
    """Check v against schema s (the subset in SCHEMA_KEYWORDS). Raises _SchemaError with jsonschema's wording."""
    types = s.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else list(types)
        if not any(_is_type(v, x) for x in types):
            raise _SchemaError(where, f"{v!r} is not of type {', '.join(repr(x) for x in types)}")
    if "enum" in s and not any(_same(v, e) for e in s["enum"]):
        raise _SchemaError(where, f"{v!r} is not one of {s['enum']!r}")
    if _is_number(v):
        if "minimum" in s and v < s["minimum"]:
            raise _SchemaError(where, f"{v!r} is less than the minimum of {s['minimum']!r}")
        if "exclusiveMinimum" in s and v <= s["exclusiveMinimum"]:
            raise _SchemaError(where, f"{v!r} is less than or equal to the minimum of {s['exclusiveMinimum']!r}")
        if "maximum" in s and v > s["maximum"]:
            raise _SchemaError(where, f"{v!r} is greater than the maximum of {s['maximum']!r}")
        if "exclusiveMaximum" in s and v >= s["exclusiveMaximum"]:
            raise _SchemaError(where, f"{v!r} is greater than or equal to the maximum of {s['exclusiveMaximum']!r}")
    if isinstance(v, list):
        if "minItems" in s and len(v) < s["minItems"]:
            raise _SchemaError(where, f"{v!r} is too short (at least {_items(s['minItems'])})")
        if "maxItems" in s and len(v) > s["maxItems"]:
            raise _SchemaError(where, f"{v!r} is too long (at most {_items(s['maxItems'])})")
        if s.get("uniqueItems") and any(_same(x, y) for i, x in enumerate(v) for y in v[i + 1:]):
            raise _SchemaError(where, f"{v!r} has non-unique elements")
        if "items" in s:
            for i, x in enumerate(v):
                _check(s["items"], x, f"{where}/{i}" if where else str(i))
    if isinstance(v, dict):
        props = s.get("properties", {})
        for k in s.get("required", []):
            if k not in v:
                raise _SchemaError(where, f"{k!r} is a required property")
        extra = [k for k in v if k not in props]
        if extra and s.get("additionalProperties") is False:
            raise _SchemaError(where, "Additional properties are not allowed (" + ", ".join(repr(k) for k in extra)
                               + (" was" if len(extra) == 1 else " were") + " unexpected)")
        if extra and isinstance(s.get("additionalProperties"), dict):
            for k in extra:
                _check(s["additionalProperties"], v[k], f"{where}/{k}" if where else k)
        for k, x in v.items():
            if k in props:
                ps = props[k]
                if x is None and "default" in ps and ps["default"] is None:
                    continue                     # null stands for "not given" where the default is null
                _check(ps, x, f"{where}/{k}" if where else k)


def _check_args(t: Tool, args: dict) -> None:
    try:
        _check(t.params, args)
    except _SchemaError as e:
        raise ToolError(f"{t.name}: {e.where or 'arguments'}: {e.message}") from None


def _validate(t: Tool, args: dict) -> dict:
    _check_args(t, args)
    full = {k: v["default"] for k, v in t.params.get("properties", {}).items() if "default" in v}
    full.update(_ints(t.params, args))
    return full


def call(name: str, args: dict | None = None, *, audit: str | None = None) -> dict:
    """Validate the arguments, run the tool, convert and guard the output. Raises ToolError."""
    global _AUDIT_WARNED
    load_all()
    if not isinstance(name, str) or name not in REGISTRY:
        close = difflib.get_close_matches(name, list(REGISTRY), n=3) if isinstance(name, str) else []
        raise ToolError(f"unknown tool {name!r}" + (f"; did you mean {', '.join(close)}?" if close else ".") +
                        " Search the tools by topic (list_tools, or python -m geo_platform.agent list --query WORDS)")
    t = REGISTRY[name]
    if args is not None and not isinstance(args, dict):
        raise ToolError(f"{name}: the arguments must be a JSON object, {{\"name\": value, ...}}, not "
                        f"{type(args).__name__}")
    args = dict(args or {})
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": name, "args": args}
    try:
        out = _py(t.fn(**_validate(t, args)))
        if not isinstance(out, dict):
            raise ToolError(f"{name} returned {type(out).__name__}, not a dict")
        _guard(out)
        txt = json.dumps(out, sort_keys=True)
        rec.update(ok=True, sha256=hashlib.sha256(txt.encode()).hexdigest()[:16])
        return out
    except ToolError as e:
        rec.update(ok=False, error=str(e)[:300])
        raise
    except (ValueError, ZeroDivisionError, OverflowError, KeyError) as e:
        rec.update(ok=False, error=str(e)[:300])
        raise ToolError(f"{name}: {e}") from None
    except Exception as e:                       # a tool's own bug: raised as it is, but logged as a failed call
        rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300])
        raise
    finally:
        path = audit or os.environ.get("GEO_AGENT_AUDIT")
        if path:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
            except OSError as e:
                if not _AUDIT_WARNED:            # stderr: stdout carries the MCP protocol
                    print(f"warning: the audit log {path} cannot be written ({e.strerror or e}); "
                          "this call is not logged", file=sys.stderr)
                    _AUDIT_WARNED = True


def schemas(style: str = "anthropic", names=None) -> list[dict]:
    load_all()
    keep = set(names) if names else None
    return [t.schema(style) for n, t in sorted(REGISTRY.items()) if keep is None or n in keep]


def listing(chapter: str | None = None, query: str | None = None) -> list[dict]:
    """One line per tool, optionally filtered by chapter or by words in its name and summary."""
    load_all()
    out = []
    q = [w.lower() for w in str(query or "").split()]          # a model may send a number or a list
    for n, t in sorted(REGISTRY.items(), key=lambda kv: (_chap_key(kv[1].chapters[0]), kv[0])):
        if chapter and str(chapter) not in t.chapters:
            continue
        text = f"{n} {t.summary} {t.description}".lower()
        if q and not all(w in text for w in q):
            continue
        out.append({"name": n, "chapters": list(t.chapters), "summary": t.summary})
    return out


def _chap_key(c: str):
    return (0, int(c)) if c.isdigit() else (1, c)


def tools_for_chapters(chapters) -> list[str]:
    load_all()
    chs = {str(c) for c in chapters}
    return sorted(n for n, t in REGISTRY.items() if chs & set(t.chapters))
