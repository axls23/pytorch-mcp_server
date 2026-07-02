"""
Core data-model contract for the PyTorch 2.12 docs MCP server.

Pydantic models and enums that map 1:1 onto the ``nodes`` / ``edges`` columns in
:mod:`pytorch_mcp.db`. Frozen after the foundation lands. Design doc §3.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from .db import VERSION


class Lang(str, Enum):
    """Language surface a node belongs to."""

    PYTHON = "python"
    CPP = "cpp"
    CUDA = "cuda"
    SCHEMA = "schema"


class Kind(str, Enum):
    """Node kind. Mirrors the design-doc node taxonomy."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    ATTRIBUTE = "attribute"
    NOTE = "note"
    RECIPE = "recipe"
    ATEN_OP = "aten_op"


class EdgeKind(str, Enum):
    """Edge kind. Same-language structural/relational edges + cross-language edges."""

    # structural / relational (same language)
    CONTAINS = "contains"
    RELATED = "related"
    EXTENDS = "extends"
    REPLACES = "replaces"
    DEPRECATED_BY = "deprecated_by"
    CITED_BY_NOTE = "cited_by_note"
    # cross-language (the load-bearing edges, design doc §3)
    BINDS = "binds"
    IMPL_OF = "impl_of"
    KERNEL_OF = "kernel_of"
    DERIVATIVE_OF = "derivative_of"


# Controlled tag vocabulary (design doc §3). Not an exhaustive enum on purpose —
# tags are stored as a free JSON array — but these are the canonical strings that
# ingestion emits and that ``search`` filters on.
KNOWN_TAGS: frozenset[str] = frozenset(
    {
        "stable",
        "unstable",
        "cpu",
        "cuda",
        "mps",
        "xpu",
        "mtia",
        "meta",
        "inference",
        "training",
        "distributed",
        "compile-safe",
        "structured",
        "composite",
        "functional",
        "has_autograd_formula",
        "stable_abi",
    }
)


class Node(BaseModel):
    """One row of the ``nodes`` table."""

    id: str = Field(..., description="Content-addressed stable id, e.g. sym:torch.nn.LayerNorm@2.12")
    fqn: str = Field(..., description="Fully-qualified name")
    lang: Lang = Field(...)
    kind: Kind = Field(...)
    version: str = Field(default=VERSION)
    module: Optional[str] = Field(default=None, description="Owning module fqn")
    url: Optional[str] = Field(default=None, description="Canonical URL with anchor")
    source_hash: Optional[str] = Field(default=None, description="sha256 of raw source chunk")
    tier1_summary: Optional[str] = Field(default=None, description="<= 40 tokens")
    tier2_sig: Optional[str] = Field(default=None, description="signature + short description")
    tier3_full: Optional[str] = Field(default=None, description="full doc text")
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict, description="kind-specific fields")

    def to_row(self) -> dict[str, Any]:
        """Serialize to a dict of column -> value for insertion into ``nodes``."""
        return {
            "id": self.id,
            "fqn": self.fqn,
            "lang": self.lang.value,
            "kind": self.kind.value,
            "version": self.version,
            "module": self.module,
            "url": self.url,
            "source_hash": self.source_hash,
            "tier1_summary": self.tier1_summary,
            "tier2_sig": self.tier2_sig,
            "tier3_full": self.tier3_full,
            "tags": json.dumps(self.tags),
            "extra": json.dumps(self.extra),
        }

    @classmethod
    def from_row(cls, row: Any) -> "Node":
        """Build a Node from a ``sqlite3.Row`` (or any mapping)."""
        d = dict(row)
        return cls(
            id=d["id"],
            fqn=d["fqn"],
            lang=Lang(d["lang"]),
            kind=Kind(d["kind"]),
            version=d.get("version", VERSION),
            module=d.get("module"),
            url=d.get("url"),
            source_hash=d.get("source_hash"),
            tier1_summary=d.get("tier1_summary"),
            tier2_sig=d.get("tier2_sig"),
            tier3_full=d.get("tier3_full"),
            tags=json.loads(d["tags"]) if d.get("tags") else [],
            extra=json.loads(d["extra"]) if d.get("extra") else {},
        )


class Edge(BaseModel):
    """One row of the ``edges`` table."""

    src_id: str
    dst_id: str
    kind: EdgeKind
    meta: dict[str, Any] = Field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "kind": self.kind.value,
            "meta": json.dumps(self.meta) if self.meta else None,
        }

    @classmethod
    def from_row(cls, row: Any) -> "Edge":
        d = dict(row)
        return cls(
            src_id=d["src_id"],
            dst_id=d["dst_id"],
            kind=EdgeKind(d["kind"]),
            meta=json.loads(d["meta"]) if d.get("meta") else {},
        )


def make_node_id(kind: Kind, fqn: str, version: str = VERSION) -> str:
    """Build the content-addressed node id used throughout the graph.

    Examples: ``sym:torch.nn.LayerNorm@2.12``, ``op:aten::linear@2.12``,
    ``note:autograd-mechanics@2.12``, ``mod:torch.nn@2.12``.
    """
    prefix = {
        Kind.MODULE: "mod",
        Kind.NOTE: "note",
        Kind.RECIPE: "recipe",
        Kind.ATEN_OP: "op",
    }.get(kind, "sym")
    return f"{prefix}:{fqn}@{version}"
