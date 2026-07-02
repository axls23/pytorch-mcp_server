"""
Shared read helpers for tool implementations. Frozen contract (design doc §5-§6).

Tools use these to resolve a symbol, fetch a node, build the citation block, and
walk edges — so no tool re-implements DB access and they stay consistent.
"""

from __future__ import annotations

import sqlite3
from typing import Optional

from ..envelope import Cite
from ..errors import ToolError, nearest_fqns
from ..models import Edge, Node


def get_conn(db_path: str) -> sqlite3.Connection:
    """Open the docs DB read-only (thin wrapper over :func:`pytorch_mcp.db.connect`)."""
    from ..db import connect

    return connect(db_path, read_only=True)


def resolve_node(
    conn: sqlite3.Connection,
    *,
    id: Optional[str] = None,
    fqn: Optional[str] = None,
) -> Node:
    """Resolve a node by ``id`` or ``fqn``. Raises ``E_UNKNOWN_FQN`` if missing.

    ``id`` takes precedence when both are given. For ``fqn`` the first matching
    row (by language priority python < cpp < cuda < schema is not enforced;
    callers filter by lang when they care) is returned.
    """
    row = None
    if id:
        row = conn.execute("SELECT * FROM nodes WHERE id = ?", (id,)).fetchone()
    if row is None and fqn:
        row = conn.execute(
            "SELECT * FROM nodes WHERE fqn = ? ORDER BY "
            "CASE lang WHEN 'python' THEN 0 WHEN 'schema' THEN 1 "
            "WHEN 'cpp' THEN 2 ELSE 3 END LIMIT 1",
            (fqn,),
        ).fetchone()
    if row is None:
        target = id or fqn or ""
        raise ToolError.unknown_fqn(target, nearest_fqns(conn, target))
    return Node.from_row(row)


def get_node(conn: sqlite3.Connection, node_id: str) -> Optional[Node]:
    """Fetch a node by id, or ``None`` if it does not exist (no raise)."""
    row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
    return Node.from_row(row) if row else None


def neighbors(
    conn: sqlite3.Connection,
    node_id: str,
    *,
    edge_kinds: Optional[list[str]] = None,
    direction: str = "out",
) -> list[tuple[Edge, Node]]:
    """Return ``(edge, neighbor_node)`` pairs for a node.

    ``direction`` is ``"out"`` (src=node) or ``"in"`` (dst=node).
    """
    col, other = ("src_id", "dst_id") if direction == "out" else ("dst_id", "src_id")
    sql = f"SELECT * FROM edges WHERE {col} = ?"
    params: list[object] = [node_id]
    if edge_kinds:
        placeholders = ",".join("?" for _ in edge_kinds)
        sql += f" AND kind IN ({placeholders})"
        params.extend(edge_kinds)
    out: list[tuple[Edge, Node]] = []
    for erow in conn.execute(sql, params).fetchall():
        edge = Edge.from_row(erow)
        nbr = get_node(conn, erow[other])
        if nbr is not None:
            out.append((edge, nbr))
    return out


def build_cite(nodes: list[Node]) -> Cite:
    """Build a citation block from the URLs and source hashes of nodes."""
    urls: list[str] = []
    hashes: list[str] = []
    for n in nodes:
        if n.url and n.url not in urls:
            urls.append(n.url)
        if n.source_hash and n.source_hash not in hashes:
            hashes.append(n.source_hash)
    return Cite(urls=urls, doc_hashes=hashes)
