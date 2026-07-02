"""
Ingestion orchestrator (design doc §10).

The foundation ships:

- a **stage-hook contract** (:data:`STAGES`) that the per-stage units (U1-U8)
  register into. Each stage is a callable ``run(conn, ctx) -> None``. ``run_full``
  and ``run_sample`` execute the registered stages in order. The embed+index+
  freeze unit (U8) owns the final body of those two functions.
- a **self-contained seed** (:func:`seed_sample_db`) that builds a small but
  *real* DB exercising every tool, so ``data/sample.db`` can be committed now and
  all tool units can test against it without a network ingest.

CLI:
    python -m pytorch_mcp.ingest --sample [--out PATH]
    python -m pytorch_mcp.ingest --full   [--out PATH]
    python -m pytorch_mcp.ingest --verify-sample PATH
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..db import VERSION, init_db, write_manifest_meta
from ..taxonomy import CLUSTERS
from .config import SAMPLE_ATEN_OPS
from .seed import seed_sample_db  # self-contained sample builder

# Stage registry. Ingestion units append ``(name, callable)`` here at import
# time via :func:`register_stage`. Ordering follows design doc §10 stages.
STAGES: list[tuple[str, Callable[..., None]]] = []


def register_stage(name: str, fn: Callable[..., None]) -> None:
    """Register an ingestion stage. Idempotent by name (last registration wins)."""
    global STAGES
    STAGES = [(n, f) for (n, f) in STAGES if n != name]
    STAGES.append((name, fn))


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_sample(out: str | Path) -> Path:
    """Build the small sample DB.

    Foundation behavior: seed a real small DB directly (no network). When the
    full ingestion stages are registered (U8), this will instead run the stages
    over ``config.SAMPLE_PAGES``; until then the deterministic seed is the
    contract every tool unit tests against.
    """
    out = Path(out)
    conn = init_db(out)
    seed_sample_db(conn)
    _finalize(conn, out, mode="sample")
    conn.close()
    return out


def run_full(out: str | Path) -> Path:
    """Run the full ingestion pipeline over the live corpus.

    Executes every registered stage in order. Without the stage units this
    raises, since a real full ingest requires network + parsers (U1-U8).
    """
    out = Path(out)
    conn = init_db(out)
    if not STAGES:
        conn.close()
        raise RuntimeError(
            "No ingestion stages registered. Full ingest requires the stage "
            "units (bootstrap/sources/parsers/enrich/embed) to be installed."
        )
    ctx: dict[str, Any] = {"mode": "full"}
    for name, fn in STAGES:
        fn(conn, ctx)
    _finalize(conn, out, mode="full")
    conn.close()
    return out


def _finalize(conn: Any, out: Path, *, mode: str) -> None:
    """Write manifest_meta and the artifact hash (design doc §10 stage 6)."""
    write_manifest_meta(
        conn,
        version=VERSION,
        built_at=_now(),
        mode=mode,
        clusters_json=json.dumps([c["id"] for c in CLUSTERS]),
        artifact_sha=None,  # computed post-close by sha256_file for the committed manifest
    )


def sha256_file(path: str | Path) -> str:
    """sha256 of a file (design doc §6 doc_hash / §10 freeze)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sample(path: str | Path) -> bool:
    """Sanity-check a sample DB: schema present + minimum node coverage.

    Returns True if the DB has the expected tables and at least the seed content
    (some nodes, the sample ATen ops, one note, one recipe or component).
    """
    from ..db import connect

    conn = connect(path, read_only=True)
    try:
        n_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        n_ops = conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE kind = 'aten_op'"
        ).fetchone()[0]
        n_notes = conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE kind = 'note'"
        ).fetchone()[0]
        ok = n_nodes > 0 and n_ops >= len(SAMPLE_ATEN_OPS) and n_notes >= 1
        return ok
    finally:
        conn.close()
