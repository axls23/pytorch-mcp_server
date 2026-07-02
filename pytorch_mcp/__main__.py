"""
Run the PyTorch docs MCP server.

    python -m pytorch_mcp            # stdio, resolves DB from PYTORCH_MCP_DB or data/
    python -m pytorch_mcp --sample  # force the committed sample DB
    python -m pytorch_mcp --http --port 8000
"""

from __future__ import annotations

import argparse

from .server import create_server
from .settings import SAMPLE_DB


def main() -> None:
    p = argparse.ArgumentParser(prog="pytorch_mcp")
    p.add_argument("--db", default=None, help="Path to the docs DB.")
    p.add_argument("--sample", action="store_true", help="Use the committed sample DB.")
    p.add_argument("--http", action="store_true", help="Serve over streamable HTTP instead of stdio.")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    db = str(SAMPLE_DB) if args.sample else args.db
    mcp = create_server(db)
    if args.http:
        mcp.run(transport="http", port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
