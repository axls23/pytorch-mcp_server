"""
Runtime settings: DB path resolution and the pinned version.

The docs DB path is resolved (in priority order):
1. explicit argument to :func:`resolve_db_path`
2. ``PYTORCH_MCP_DB`` environment variable
3. the committed sample DB at ``pytorch_mcp/data/sample.db``
4. a full artifact at ``pytorch_mcp/data/pytorch_2_12.db`` if present
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .db import VERSION  # noqa: F401 - re-exported for convenience

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
SAMPLE_DB = DATA_DIR / "sample.db"
FULL_DB = DATA_DIR / "pytorch_2_12.db"

ENV_DB_VAR = "PYTORCH_MCP_DB"


def resolve_db_path(explicit: Optional[str] = None) -> Path:
    """Resolve which SQLite DB the server/tools should read."""
    if explicit:
        return Path(explicit)
    env = os.environ.get(ENV_DB_VAR)
    if env:
        return Path(env)
    if FULL_DB.exists():
        return FULL_DB
    return SAMPLE_DB
