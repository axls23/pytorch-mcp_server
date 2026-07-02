"""
Per-tool ``data`` payload models (design doc §5).

These are the ``data`` field of the :class:`~pytorch_mcp.envelope.Envelope`
returned by each tool. Frozen contract: both the tool units and the JSON-schema
unit depend on these, so they live here and neither side edits the other's code.

Each model mirrors the ``out`` block of its tool in the design doc.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


# --- shared sub-models -------------------------------------------------------

class Hit(BaseModel):
    """A single search hit (design doc §5.2)."""

    id: str
    fqn: str
    kind: str
    lang: str
    tier1_summary: Optional[str] = None
    score: float = 0.0
    tags: list[str] = Field(default_factory=list)


class SymbolRef(BaseModel):
    """A lightweight reference to a symbol used in list/related payloads."""

    id: str
    fqn: str
    kind: Optional[str] = None
    tier1_summary: Optional[str] = None


class ShapeExample(BaseModel):
    input: Optional[str] = None
    output: Optional[str] = None
    constraints: Optional[str] = None


# --- 5.1 pytorch_manifest ----------------------------------------------------

class ClusterEntry(BaseModel):
    id: str
    title: str
    purpose: str
    modules: list[str] = Field(default_factory=list)


class ManifestData(BaseModel):
    version: str
    clusters: list[ClusterEntry] = Field(default_factory=list)


# --- 5.2 pytorch_search ------------------------------------------------------

class SearchData(BaseModel):
    hits: list[Hit] = Field(default_factory=list)
    suggested_next: list[str] = Field(default_factory=list)


# --- 5.3 pytorch_list_module -------------------------------------------------

class ListModuleData(BaseModel):
    module: str
    symbols: list[SymbolRef] = Field(default_factory=list)
    page: int = 0
    has_more: bool = False


# --- 5.4 pytorch_signature ---------------------------------------------------

class SignatureData(BaseModel):
    id: str
    fqn: str
    kind: str
    signature: Optional[str] = None
    shape_example: ShapeExample = Field(default_factory=ShapeExample)
    description: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)


# --- 5.5 pytorch_doc ---------------------------------------------------------

class DocData(BaseModel):
    id: str
    fqn: str
    sections: dict[str, Any] = Field(default_factory=dict)
    related_ids: list[str] = Field(default_factory=list)


# --- 5.6 pytorch_related -----------------------------------------------------

class Neighbor(BaseModel):
    id: str
    fqn: str
    edge_kind: str
    tier1_summary: Optional[str] = None


class RelatedData(BaseModel):
    root: str
    neighbors: list[Neighbor] = Field(default_factory=list)


# --- 5.7 pytorch_note --------------------------------------------------------

class NoteData(BaseModel):
    slug: str
    title: Optional[str] = None
    sections: dict[str, Any] = Field(default_factory=dict)
    referenced_symbols: list[str] = Field(default_factory=list)


# --- 5.8 pytorch_recipe ------------------------------------------------------

class RecipeData(BaseModel):
    slug: str
    title: Optional[str] = None
    problem: Optional[str] = None
    code: Optional[str] = None
    uses_symbols: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


# --- 5.9 pytorch_component ---------------------------------------------------

class ComponentData(BaseModel):
    slug: str
    variant: str = "default"
    code: str
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    shape_contract: dict[str, Any] = Field(default_factory=dict)
    uses_symbols: list[str] = Field(default_factory=list)
    known_variants: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


# --- 5.10 pytorch_compare ----------------------------------------------------

class CompareData(BaseModel):
    targets: list[dict[str, Any]] = Field(default_factory=list)
    matrix: dict[str, dict[str, Any]] = Field(default_factory=dict)
    recommendation_hint: Optional[str] = None


# --- 5.11 pytorch_op_schema --------------------------------------------------

class OpSchemaData(BaseModel):
    op: str
    schema_str: Optional[str] = Field(default=None, description="ATen schema string")
    variants: list[str] = Field(default_factory=list)
    structured: Optional[str] = None  # structured|structured_delegate|composite|none
    dispatch: dict[str, str] = Field(default_factory=dict)
    autograd_formula: Optional[str] = None
    has_meta_kernel: bool = False
    fake_tensor_ok: bool = False
    python_bindings: list[str] = Field(default_factory=list)


# --- 5.12 pytorch_crosslang --------------------------------------------------

class ChainLink(BaseModel):
    lang: str
    fqn: str
    note: Optional[str] = None
    dispatch_key: Optional[str] = None
    role: Optional[str] = None


class CrosslangData(BaseModel):
    chain: list[ChainLink] = Field(default_factory=list)
