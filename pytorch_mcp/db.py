"""
SQLite storage layer for the PyTorch 2.12 docs MCP server.

This module is the **master contract** for the database. The DDL below defines
every table and column that ingestion writes and that tools read. After the
foundation lands, these column names and types are frozen — changing them
requires a coordinated migration and a regenerated sample DB.

Design doc references: §3 (data model), §4 (storage).

Tables
------
- ``nodes``        : one row per Module | Symbol | Note | Recipe | AtenOp node.
- ``edges``        : ``(src_id, dst_id, kind)`` graph edges.
- ``fts_nodes``    : FTS5 virtual table over ``fqn`` / ``tier1_summary`` / ``tier2_sig``.
- ``vec_nodes``    : semantic vectors (one row per node) as a raw float32 blob.
- ``components``   : runnable ``nn.Module`` blobs (``pytorch_component``).
- ``recipes``      : curated composition blobs (``pytorch_recipe``).
- ``manifest_meta``: single-row table with version, artifact hash, build time.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

# Pinned corpus version. Baked into every citation; never silently drifts.
VERSION = "2.12"

# Vector backend capability, probed at import time. ``search`` degrades to
# FTS-only when this is ``"none"``. Kept intentionally simple: presence of the
# optional ``sqlite_vss`` / ``faiss`` packages flips this, otherwise vectors are
# stored as blobs and compared in Python (fine at ~3k vectors).
try:  # pragma: no cover - depends on optional install
    import sqlite_vss  # noqa: F401

    VEC_BACKEND = "sqlite-vss"
except Exception:  # pragma: no cover
    try:
        import faiss  # noqa: F401

        VEC_BACKEND = "faiss"
    except Exception:
        VEC_BACKEND = "numpy"


SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id            TEXT PRIMARY KEY,   -- content-addressed, e.g. sym:torch.nn.LayerNorm@2.12
    fqn           TEXT NOT NULL,      -- torch.nn.LayerNorm | at::layer_norm | aten::layer_norm
    lang          TEXT NOT NULL,      -- python | cpp | cuda | schema
    kind          TEXT NOT NULL,      -- module|class|function|method|attribute|note|recipe|aten_op
    version       TEXT NOT NULL,      -- "2.12"
    module        TEXT,               -- owning module fqn (for containment / filtering)
    url           TEXT,               -- canonical https URL with anchor
    source_hash   TEXT,               -- sha256 of the raw source chunk
    tier1_summary TEXT,               -- <= 40 tokens
    tier2_sig     TEXT,               -- signature + one-paragraph description, <= 200 tokens
    tier3_full    TEXT,               -- params/returns/notes/examples, <= 2k tokens
    tags          TEXT,               -- JSON array of tag strings
    extra         TEXT                -- JSON blob for kind-specific fields (schema, dispatch, ...)
);

CREATE INDEX IF NOT EXISTS idx_nodes_fqn    ON nodes(fqn);
CREATE INDEX IF NOT EXISTS idx_nodes_module ON nodes(module);
CREATE INDEX IF NOT EXISTS idx_nodes_kind   ON nodes(kind);
CREATE INDEX IF NOT EXISTS idx_nodes_lang   ON nodes(lang);

CREATE TABLE IF NOT EXISTS edges (
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    kind   TEXT NOT NULL,  -- contains|related|extends|replaces|deprecated_by|cited_by_note
                           -- |binds|impl_of|kernel_of|derivative_of
    meta   TEXT,           -- JSON: e.g. {"dispatch_key": "CUDA"} for kernel_of
    PRIMARY KEY (src_id, dst_id, kind)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id, kind);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id, kind);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_nodes USING fts5(
    id UNINDEXED,
    fqn,
    tier1_summary,
    tier2_sig,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS vec_nodes (
    id     TEXT PRIMARY KEY,
    dim    INTEGER NOT NULL,
    vector BLOB NOT NULL       -- little-endian float32, length = dim * 4 bytes
);

CREATE TABLE IF NOT EXISTS components (
    slug           TEXT NOT NULL,
    variant        TEXT NOT NULL DEFAULT 'default',
    code           TEXT NOT NULL,
    hyperparams    TEXT,   -- JSON
    shape_contract TEXT,   -- JSON
    uses_symbols   TEXT,   -- JSON array of fqns
    known_variants TEXT,   -- JSON array of slugs
    caveats        TEXT,   -- JSON array
    url            TEXT,
    source_hash    TEXT,
    PRIMARY KEY (slug, variant)
);

CREATE TABLE IF NOT EXISTS recipes (
    slug         TEXT PRIMARY KEY,
    title        TEXT,
    one_line     TEXT,
    problem      TEXT,
    code         TEXT,
    uses_symbols TEXT,   -- JSON array of fqns
    caveats      TEXT,   -- JSON array
    url          TEXT,
    source_hash  TEXT
);

CREATE TABLE IF NOT EXISTS manifest_meta (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    version      TEXT NOT NULL,
    artifact_sha TEXT,
    built_at     TEXT,
    mode         TEXT,          -- "full" | "sample"
    clusters     TEXT           -- JSON snapshot of taxonomy clusters used at build
);
"""


def connect(path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a connection to the docs DB.

    ``read_only=True`` opens via a ``file:`` URI in ``mode=ro`` so tool servers
    can never mutate the frozen artifact. Rows are returned as ``sqlite3.Row``
    for name-based access. The ``sqlite-vss`` extension is loaded when available.
    """
    path = Path(path)
    if read_only:
        uri = f"file:{path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    _maybe_load_vss(conn)
    return conn


def _maybe_load_vss(conn: sqlite3.Connection) -> None:
    if VEC_BACKEND != "sqlite-vss":
        return
    try:  # pragma: no cover - depends on optional install
        import sqlite_vss

        conn.enable_load_extension(True)
        sqlite_vss.load(conn)
    except Exception:
        pass


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create all tables/indexes if they do not already exist (idempotent)."""
    conn.executescript(SCHEMA)
    conn.commit()


def init_db(path: str | Path) -> sqlite3.Connection:
    """Create (if needed) and open a writable DB with the schema applied."""
    conn = connect(path, read_only=False)
    apply_schema(conn)
    return conn


def write_manifest_meta(
    conn: sqlite3.Connection,
    *,
    version: str = VERSION,
    artifact_sha: Optional[str] = None,
    built_at: Optional[str] = None,
    mode: str = "sample",
    clusters_json: Optional[str] = None,
) -> None:
    """Upsert the single ``manifest_meta`` row."""
    conn.execute(
        """
        INSERT INTO manifest_meta (id, version, artifact_sha, built_at, mode, clusters)
        VALUES (1, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            version=excluded.version,
            artifact_sha=excluded.artifact_sha,
            built_at=excluded.built_at,
            mode=excluded.mode,
            clusters=excluded.clusters
        """,
        (version, artifact_sha, built_at, mode, clusters_json),
    )
    conn.commit()
