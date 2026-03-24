"""
PyTorch MCP Server - A Model Context Protocol server for PyTorch operations.

This package provides a modular implementation of an MCP server that exposes
PyTorch functionality as callable tools for AI assistants.
"""

__version__ = "0.1.0"
__author__ = "PyTorch MCP Server"

from .server import mcp, create_server

__all__ = ["mcp", "create_server"]