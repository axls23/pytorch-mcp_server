"""
Explicit failure modes for the docs MCP server (design doc §11).

Three error codes, each surfaced inside the response envelope so the agent can
self-correct without a second round trip:

- ``E_UNKNOWN_FQN``   : unknown fqn/id, with up to 3 nearest FTS matches.
- ``E_STALE_VERSION`` : agent asked for a version we don't have loaded.
- ``E_TIER_TOO_LARGE``: response would exceed the tool's token ceiling.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Optional

from .db import VERSION


class ToolError(Exception):
    """A structured, agent-facing error. ``to_dict()`` goes into ``Envelope.error``."""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.extra}

    # --- constructors for the three canonical codes -----------------------

    @classmethod
    def unknown_fqn(cls, fqn: str, nearest: Optional[list[str]] = None) -> "ToolError":
        return cls(
            "E_UNKNOWN_FQN",
            f"Unknown symbol: {fqn!r}",
            query=fqn,
            nearest_fqns=nearest or [],
        )

    @classmethod
    def stale_version(cls, requested: str, available: str = VERSION) -> "ToolError":
        return cls(
            "E_STALE_VERSION",
            f"Version {requested!r} not loaded; only {available!r} is available.",
            requested=requested,
            available=available,
        )

    @classmethod
    def tier_too_large(cls, tool: str, tokens: int, ceiling: int) -> "ToolError":
        return cls(
            "E_TIER_TOO_LARGE",
            f"{tool} response ~{tokens} tokens exceeds the {ceiling}-token ceiling; "
            f"use a narrower tool or a smaller tier.",
            tool=tool,
            tokens=tokens,
            ceiling=ceiling,
        )


def nearest_fqns(conn: sqlite3.Connection, query: str, k: int = 3) -> list[str]:
    """Return up to ``k`` nearest fqns via FTS, to help the agent fix typos.

    Falls back to a ``LIKE`` scan if the FTS table is unavailable or the query
    has no MATCH-able tokens. Never raises — a best-effort helper.
    """
    if not query:
        return []
    token = query.replace("::", ".").split(".")[-1]
    token = "".join(ch for ch in token if ch.isalnum() or ch == "_")
    # FTS5 prefix MATCH. Try progressively shorter prefixes so a typo'd or
    # over-long token (e.g. "LayerNormalize") still matches "LayerNorm".
    if token:
        for length in range(len(token), 2, -1):
            prefix = token[:length]
            try:
                rows = conn.execute(
                    "SELECT fqn FROM fts_nodes WHERE fts_nodes MATCH ? "
                    "ORDER BY rank LIMIT ?",
                    (prefix + "*", k),
                ).fetchall()
            except sqlite3.Error:
                break
            if rows:
                return [r["fqn"] if hasattr(r, "keys") else r[0] for r in rows]
    # LIKE fallback on progressively shorter prefixes of the token.
    if token:
        for length in range(len(token), 2, -1):
            try:
                rows = conn.execute(
                    "SELECT fqn FROM nodes WHERE fqn LIKE ? LIMIT ?",
                    (f"%{token[:length]}%", k),
                ).fetchall()
            except sqlite3.Error:
                return []
            if rows:
                return [r["fqn"] if hasattr(r, "keys") else r[0] for r in rows]
    return []
