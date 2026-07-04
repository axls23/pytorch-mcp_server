# PyTorch MCP Server - Test Report

**Date:** 2026-07-04
**Tested commit:** `d120fb3` (feat: foundation for PyTorch 2.12 docs-retrieval MCP server, U0)
**Environment:** Linux, Python 3.12 venv (created with `uv`)

## Summary

The server was cloned, set up, and tested on a fresh local machine. **It builds, boots, and speaks MCP correctly.** All tests pass. This is a clean foundation commit, but it currently registers **zero callable tools** (see Findings).

## What was done

1. Cloned the repository.
2. Created a Python 3.12 virtual environment and installed dependencies.
   - `torch` was intentionally **skipped** - the docs server never imports it (the only `import torch` is inside a code-snippet string in `pytorch_mcp/ingest/seed.py`), so installing PyTorch is unnecessary for this server.
   - Installed: `fastmcp`, `pydantic`, `pytest`, `pytest-asyncio`, plus the package itself with `--no-deps`.
3. Ran the test suite.
4. Ran MCP protocol smoke tests (in-memory client and real stdio subprocess).

## Results

### Test suite: 17/17 passed

Covers schema, models, envelope, errors, taxonomy, and sample-DB queries.

### MCP protocol checks: all passed

- In-memory client: handshake + `ping` + `list_tools` / `list_resources` / `list_prompts` all OK.
- Real stdio subprocess (`python -m pytorch_mcp --sample`, the Claude Desktop launch path): boots and completes the MCP handshake successfully.

## Findings / recommendations

1. **Stale README.** `README.md` describes the tensor-execution API (`zeros`, `matmul`, `conv2d`, etc.), but the current code (v0.2.0) is a PyTorch 2.12 **documentation-retrieval** server backed by SQLite. The tensor-execution code now lives under `pytorch_mcp/legacy/`. The README should be updated to match.

2. **Zero registered tools (expected for U0).** `server.py` lists tool modules to load (`manifest`, `search`, `component`, `compare`, etc.), but those modules do not exist yet in `pytorch_mcp/tools/` (only `_common.py` and `io_models.py` are present). `register_all` silently skips missing modules by design, so the server starts clean but exposes nothing callable. This is expected at this stage - just noting that there is nothing to invoke yet.

3. **`torch` dependency may be unnecessary.** Since the docs server does not import `torch`, consider moving it to the `legacy` extra or dropping it from the core dependencies to avoid a large, pointless install.

## How to run

```bash
cd pytorch-mcp_server
python -m venv .venv && source .venv/bin/activate
pip install fastmcp pydantic pytest pytest-asyncio
pip install -e . --no-deps

# run the server
python -m pytorch_mcp --sample                 # stdio
python -m pytorch_mcp --http --port 8000        # HTTP

# run tests
pytest
```

## Verdict

Foundation is solid: clean build, passing tests, correct MCP handshake over both in-memory and stdio transports. Next step is implementing the tool modules in `pytorch_mcp/tools/` so the server exposes callable tools.
