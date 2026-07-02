"""
PyTorch 2.12 docs retrieval MCP server.

A Model Context Protocol server that exposes the PyTorch 2.12 documentation
(Python + C++/ATen) as a tiered, citeable retrieval surface. See the design doc
``pytorch_docs_mcp_design (1).md`` and the plan for the tool taxonomy.

The legacy PyTorch *execution* server is preserved under
:mod:`pytorch_mcp.legacy`.
"""

__version__ = "0.2.0"
__author__ = "PyTorch MCP Server"

from .server import create_server, mcp

__all__ = ["mcp", "create_server", "__version__"]


def main() -> None:
    """Console-script entrypoint: run the docs server over stdio."""
    mcp.run()
