"""
Entry point for running the PyTorch MCP Server.

Usage:
    python -m pytorch_mcp

Or with uv:
    uv run python -m pytorch_mcp
"""

from .server import mcp

if __name__ == "__main__":
    mcp.run()