"""
Response envelope for every MCP tool (design doc §6).

Every tool returns ``Envelope{data, cite, next_actions}``:

- ``data``         : tool-specific payload (a model from :mod:`pytorch_mcp.tools.io_models`)
- ``cite``         : URLs + doc_hashes + version + retrieved_at for backtracking
- ``next_actions`` : tokenomics-aware suggested follow-up calls
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, Field

from .db import VERSION

T = TypeVar("T")


class Cite(BaseModel):
    """Citation block. ``doc_hashes`` make two responses provably identical."""

    urls: list[str] = Field(default_factory=list)
    doc_hashes: list[str] = Field(default_factory=list)
    version: str = Field(default=VERSION)
    retrieved_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


class NextAction(BaseModel):
    """A suggested follow-up tool call that keeps the agent on the token path."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    why: str = ""


class Envelope(BaseModel, Generic[T]):
    """Uniform wrapper returned by every tool."""

    data: Optional[T] = None
    cite: Cite = Field(default_factory=Cite)
    next_actions: list[NextAction] = Field(default_factory=list)
    # populated instead of ``data`` when a tool fails (see :mod:`pytorch_mcp.errors`)
    error: Optional[dict[str, Any]] = None


def ok(
    data: Any,
    *,
    urls: Optional[list[str]] = None,
    doc_hashes: Optional[list[str]] = None,
    next_actions: Optional[list[NextAction]] = None,
) -> Envelope:
    """Build a successful envelope."""
    return Envelope(
        data=data,
        cite=Cite(urls=urls or [], doc_hashes=doc_hashes or []),
        next_actions=next_actions or [],
    )


def err(error: dict[str, Any]) -> Envelope:
    """Build an error envelope. ``error`` is the dict from a :class:`ToolError`."""
    return Envelope(data=None, cite=Cite(), next_actions=[], error=error)


# Token-budget ceilings per tool (design doc §9). Used by ``guard_tier``.
TIER_CEILINGS: dict[str, int] = {
    "pytorch_manifest": 2000,
    "pytorch_search": 2500,
    "pytorch_list_module": 3000,
    "pytorch_signature": 300,
    "pytorch_doc": 2500,
    "pytorch_related": 800,
    "pytorch_note": 4000,
    "pytorch_recipe": 800,
    "pytorch_component": 1500,
    "pytorch_compare": 1200,
    "pytorch_op_schema": 1000,
    "pytorch_crosslang": 1200,
}


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Cheap and deterministic."""
    return max(1, len(text) // 4)


def guard_tier(text: str, tool: str) -> None:
    """Raise ``E_TIER_TOO_LARGE`` if a serialized response exceeds the ceiling.

    Imported lazily to avoid a circular import with :mod:`pytorch_mcp.errors`.
    """
    ceiling = TIER_CEILINGS.get(tool)
    if ceiling is None:
        return
    tokens = estimate_tokens(text)
    if tokens > ceiling:
        from .errors import ToolError

        raise ToolError.tier_too_large(tool, tokens, ceiling)
