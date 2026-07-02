"""
PyTorch 2.12 docs MCP server — FastMCP instance and tool registration.

Foundation ships a minimal server that opens the resolved docs DB and registers
whatever tools are installed via :func:`register_all` (defensive imports, so the
server starts with any subset of tools). The server-wiring unit (U19) fleshes out
CLI flags (--http / --sample) and the stdio smoke test; individual tool units add
their ``register(mcp)`` functions under :mod:`pytorch_mcp.tools`.
"""

from __future__ import annotations

import importlib
from typing import Optional

from fastmcp import FastMCP

from .settings import resolve_db_path

INSTRUCTIONS = (
    "PyTorch 2.12 documentation retrieval. Call pytorch_manifest once at session "
    "start, then pytorch_search / pytorch_component / pytorch_compare for the fast "
    "path. Every response carries a `cite` block and `next_actions`."
)

# Tool modules to attempt to register. Each may expose ``register(mcp, db_path)``.
_TOOL_MODULES = [
    "manifest", "search", "list_module", "signature", "doc", "related",
    "note", "recipe", "component", "compare", "op_schema", "crosslang",
]


def create_server(db_path: Optional[str] = None) -> FastMCP:
    """Create a FastMCP server with all available docs tools registered."""
    mcp = FastMCP(name="PyTorch Docs MCP Server", instructions=INSTRUCTIONS, version="0.2.0")
    register_all(mcp, str(resolve_db_path(db_path)))
    return mcp


def register_all(mcp: FastMCP, db_path: str) -> list[str]:
    """Import each tool module and call its ``register`` if present.

    Returns the list of successfully registered module names. Missing or failing
    modules are skipped so the server tolerates partial installs.
    """
    registered: list[str] = []
    for name in _TOOL_MODULES:
        try:
            mod = importlib.import_module(f".tools.{name}", package=__package__)
        except Exception:
            continue
        register = getattr(mod, "register", None)
        if register is None:
            continue
        try:
            register(mcp, db_path)
            registered.append(name)
        except Exception:
            continue
    return registered


mcp = create_server()
