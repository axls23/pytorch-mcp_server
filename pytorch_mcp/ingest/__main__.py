"""
Ingestion CLI.

    python -m pytorch_mcp.ingest --sample [--out PATH]
    python -m pytorch_mcp.ingest --full   [--out PATH]
    python -m pytorch_mcp.ingest --verify-sample PATH
"""

from __future__ import annotations

import argparse
import sys

from ..settings import SAMPLE_DB
from . import run_full, run_sample, sha256_file, verify_sample


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pytorch_mcp.ingest", description="Build the docs DB.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample", action="store_true", help="Build the small sample DB.")
    g.add_argument("--full", action="store_true", help="Run the full ingestion pipeline.")
    g.add_argument("--verify-sample", metavar="PATH", help="Verify a sample DB and print its hash.")
    p.add_argument("--out", default=None, help="Output DB path.")
    args = p.parse_args(argv)

    if args.verify_sample:
        ok = verify_sample(args.verify_sample)
        print(f"{'OK' if ok else 'FAIL'} {args.verify_sample} sha256={sha256_file(args.verify_sample)}")
        return 0 if ok else 1

    out = args.out or str(SAMPLE_DB if args.sample else SAMPLE_DB.parent / "pytorch_2_12.db")
    if args.sample:
        path = run_sample(out)
    else:
        path = run_full(out)
    print(f"built {path} sha256={sha256_file(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
