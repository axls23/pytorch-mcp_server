"""
Shared pytest fixtures for the docs MCP server test suite.

The ``db`` fixture opens the committed sample DB read-only. If the sample DB is
missing (fresh worktree), it is built on the fly from the seed so tests never
require a network ingest.
"""

from __future__ import annotations

import sqlite3

import pytest

from pytorch_mcp.db import connect
from pytorch_mcp.ingest import run_sample
from pytorch_mcp.settings import SAMPLE_DB


@pytest.fixture(scope="session")
def sample_db_path() -> str:
    """Path to the committed sample DB, building it if absent."""
    if not SAMPLE_DB.exists():
        run_sample(SAMPLE_DB)
    return str(SAMPLE_DB)


@pytest.fixture()
def db(sample_db_path: str) -> sqlite3.Connection:
    """A read-only connection to the sample DB (closed after each test)."""
    conn = connect(sample_db_path, read_only=True)
    try:
        yield conn
    finally:
        conn.close()
