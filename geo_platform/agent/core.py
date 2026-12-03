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

import hashlib
import importlib
import json
import math
import os
import pkgutil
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


_WARNED = False
_TYPES = {"number": (int, float), "integer": (int,), "string": (str,), "boolean": (bool,), "object": (dict,),
          "array": (list, tuple)}


def _basic_check(t: Tool, args: dict) -> None:
    """The checks the tools rely on, for an installation without jsonschema: required and unknown arguments,
    top-level types, enums and numeric bounds. Nested schemas are not checked."""
    props = t.params.get("properties", {})
    missing = [k for k in t.params.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"{t.name}: arguments: missing {missing}")
    if t.params.get("additionalProperties") is False:
        extra = [k for k in args if k not in props]
        if extra:
            raise ToolError(f"{t.name}: arguments: Additional properties are not allowed ({extra})")
    for k, v in args.items():
        s = props.get(k, {})
        if v is None and s.get("default", 0) is None:
            continue
        types = s.get("type")
        types = [types] if isinstance(types, str) else (types or [])
        if types and not any(isinstance(v, _TYPES.get(x, object)) and not (isinstance(v, bool) and x in
                                                                          ("number", "integer")) for x in types):
            raise ToolError(f"{t.name}: {k}: {v!r} is not of type {types}")
        if "enum" in s and v not in s["enum"]:
            raise ToolError(f"{t.name}: {k}: {v!r} is not one of {s['enum']}")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            for key, bad in (("minimum", lambda b: v < b), ("maximum", lambda b: v > b),
                             ("exclusiveMinimum", lambda b: v <= b), ("exclusiveMaximum", lambda b: v >= b)):
                if key in s and bad(s[key]):
                    raise ToolError(f"{t.name}: {k}: {v} violates {key} {s[key]}")


def _validate(t: Tool, args: dict) -> dict:
    global _WARNED
    try:
        import jsonschema
    except ImportError:
        if not _WARNED:
            import warnings
            warnings.warn("jsonschema is not installed: tool arguments get a basic check only "
                          "(pip install jsonschema)", RuntimeWarning, stacklevel=3)
            _WARNED = True
        _basic_check(t, args)
    else:
        try:
            jsonschema.validate(args, t.params)
        except jsonschema.ValidationError as e:
            where = "/".join(str(p) for p in e.path) or "arguments"
            raise ToolError(f"{t.name}: {where}: {e.message}") from None
    full = {k: v["default"] for k, v in t.params.get("properties", {}).items() if "default" in v}
    full.update(args)
    return full


def call(name: str, args: dict | None = None, *, audit: str | None = None) -> dict:
    """Validate the arguments, run the tool, convert and guard the output. Raises ToolError."""
    load_all()
    if name not in REGISTRY:
        raise ToolError(f"unknown tool {name}; use list_tools to see the tools")
    t = REGISTRY[name]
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
    finally:
        path = audit or os.environ.get("GEO_AGENT_AUDIT")
        if path:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
            except OSError:
                pass


def schemas(style: str = "anthropic", names=None) -> list[dict]:
    load_all()
    keep = set(names) if names else None
    return [t.schema(style) for n, t in sorted(REGISTRY.items()) if keep is None or n in keep]


def listing(chapter: str | None = None, query: str | None = None) -> list[dict]:
    """One line per tool, optionally filtered by chapter or by words in its name and summary."""
    load_all()
    out = []
    q = [w.lower() for w in (query or "").split()]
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
