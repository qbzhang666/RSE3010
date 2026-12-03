"""Book agent for *Underground Design and Construction*: tested tools, a task bench, CLI and MCP server.

    python -m geo_platform.agent list                       # the tools, by chapter
    python -m geo_platform.agent call TOOL '{json}'         # run one tool
    python -m geo_platform.agent bench --agent scripted     # the task bench
    python -m geo_platform.agent mcp                        # serve the tools to an MCP client

See README.md in this folder.
"""

from .core import REGISTRY, ToolError, call, listing, load_all, schemas, tool  # noqa: F401

__version__ = "0.1.0"
