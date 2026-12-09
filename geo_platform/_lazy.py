"""Functions and modules of heavy libraries, imported on first use.

Importing scipy.optimize and scipy.special takes about two seconds, and pandas about one. The book agent loads
every tool module to list its tools, so a lab command or the MCP server's start would pay for libraries that most
calls never use. A module binds the names it needs here instead:

    brentq = lazy("scipy.optimize", "brentq")
    pd = lazy_module("pandas")

and the library is imported the first time the function is called or an attribute of the module is used.
"""

from __future__ import annotations

import importlib


def lazy(module: str, name: str):
    """A function that imports ``module`` and calls its ``name`` on first use."""
    fn = None

    def call(*args, **kwargs):
        nonlocal fn
        if fn is None:
            fn = getattr(importlib.import_module(module), name)
        return fn(*args, **kwargs)

    call.__name__ = call.__qualname__ = name
    call.__doc__ = f"{module}.{name}, imported on first call."
    return call


class lazy_module:
    """A stand-in for a module that imports it on the first attribute access."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr):
        return getattr(importlib.import_module(self._name), attr)
