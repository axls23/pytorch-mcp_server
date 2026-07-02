"""
Self-contained sample-DB seed.

Builds a small but *real* graph that exercises every one of the 13 tools, using
only foundation modules (:mod:`pytorch_mcp.db`, :mod:`pytorch_mcp.models`). This
is the committed ``data/sample.db`` contract that all tool units test against.

The content is a faithful (if tiny) slice of PyTorch 2.12: ``torch.nn.LayerNorm``,
``F.linear`` and its cross-language chain down to ``aten::linear`` /
``at::linear`` / the linear-backward derivative, SDPA, ``torch.rsqrt``, the
``autograd.Function`` class, the ``autograd-mechanics`` note, one recipe, and one
runnable component (``rmsnorm``).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
from typing import Any, Optional

from ..models import Edge, EdgeKind, Kind, Lang, Node, make_node_id
from .config import page_url

EMBED_DIM = 64


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _embed(text: str, dim: int = EMBED_DIM) -> bytes:
    """Deterministic hash-based pseudo-embedding (float32 little-endian blob).

    Not semantically meaningful, but stable and dependency-free — good enough for
    the sample DB's vector table and for exercising the search vec path. The real
    embedder is wired in by the embed unit (U8) for full builds.
    """
    vec = []
    for i in range(dim):
        h = hashlib.sha256(f"{i}:{text}".encode()).digest()
        # map first 4 bytes to a float in [-1, 1)
        val = int.from_bytes(h[:4], "little") / 2**31 - 1.0
        vec.append(val)
    return struct.pack(f"<{dim}f", *vec)


def _insert_node(conn: sqlite3.Connection, node: Node) -> None:
    row = node.to_row()
    cols = ", ".join(row.keys())
    ph = ", ".join(f":{k}" for k in row)
    conn.execute(f"INSERT OR REPLACE INTO nodes ({cols}) VALUES ({ph})", row)
    conn.execute(
        "INSERT INTO fts_nodes (id, fqn, tier1_summary, tier2_sig) VALUES (?, ?, ?, ?)",
        (node.id, node.fqn, node.tier1_summary or "", node.tier2_sig or ""),
    )
    blob = _embed(f"{node.fqn} {node.tier1_summary or ''} {node.tier2_sig or ''}")
    conn.execute(
        "INSERT OR REPLACE INTO vec_nodes (id, dim, vector) VALUES (?, ?, ?)",
        (node.id, EMBED_DIM, blob),
    )


def _insert_edge(conn: sqlite3.Connection, edge: Edge) -> None:
    row = edge.to_row()
    conn.execute(
        "INSERT OR REPLACE INTO edges (src_id, dst_id, kind, meta) "
        "VALUES (:src_id, :dst_id, :kind, :meta)",
        row,
    )


def _node(
    fqn: str,
    lang: Lang,
    kind: Kind,
    *,
    module: Optional[str] = None,
    summary: str = "",
    sig: str = "",
    full: str = "",
    tags: Optional[list[str]] = None,
    url: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Node:
    return Node(
        id=make_node_id(kind, fqn),
        fqn=fqn,
        lang=lang,
        kind=kind,
        module=module,
        url=url or page_url("index", fqn.replace("::", ".")),
        source_hash=_hash(f"{fqn}|{summary}|{sig}|{full}"),
        tier1_summary=summary,
        tier2_sig=sig,
        tier3_full=full,
        tags=tags or [],
        extra=extra or {},
    )


def seed_sample_db(conn: sqlite3.Connection) -> None:
    """Populate ``conn`` with the sample graph. Idempotent-ish (INSERT OR REPLACE)."""

    # --- Modules ---
    mods = {
        "torch": _node("torch", Lang.PYTHON, Kind.MODULE, summary="Root PyTorch namespace."),
        "torch.nn": _node(
            "torch.nn", Lang.PYTHON, Kind.MODULE, module="torch",
            summary="Neural-network layers and containers.",
        ),
        "torch.nn.functional": _node(
            "torch.nn.functional", Lang.PYTHON, Kind.MODULE, module="torch.nn",
            summary="Stateless functional forms of nn ops.",
        ),
        "torch.nn.attention": _node(
            "torch.nn.attention", Lang.PYTHON, Kind.MODULE, module="torch.nn",
            summary="Attention backends: SDPA kernel selection and FlexAttention.",
        ),
        "torch.autograd": _node(
            "torch.autograd", Lang.PYTHON, Kind.MODULE, module="torch",
            summary="Reverse-mode automatic differentiation.",
        ),
        "at::": _node("at::", Lang.CPP, Kind.MODULE, summary="ATen C++ tensor library namespace."),
        "aten::": _node("aten::", Lang.SCHEMA, Kind.MODULE, summary="ATen op schema registry."),
    }
    for m in mods.values():
        _insert_node(conn, m)
    # containment edges module->parent
    for m in mods.values():
        if m.module:
            parent = mods.get(m.module)
            if parent:
                _insert_edge(conn, Edge(src_id=parent.id, dst_id=m.id, kind=EdgeKind.CONTAINS))

    # --- Symbols (python) ---
    layernorm = _node(
        "torch.nn.LayerNorm", Lang.PYTHON, Kind.CLASS, module="torch.nn",
        summary="Layer normalization over the last N dimensions.",
        sig="LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True) — normalizes activations per sample.",
        full="Applies Layer Normalization. Parameters: normalized_shape (int or list), "
        "eps (float, default 1e-5), elementwise_affine (bool). Input: (N, *, normalized_shape). "
        "Output: same shape. Example:\n>>> m = nn.LayerNorm(10)\n>>> m(torch.randn(2, 10)).shape",
        tags=["stable", "training", "compile-safe"],
        url=page_url("generated/torch.nn.LayerNorm", "torch.nn.LayerNorm"),
        extra={
            "shape_example": {"input": "(N, *, D)", "output": "(N, *, D)", "constraints": "last dims == normalized_shape"},
            "sections": {
                "params": "normalized_shape: input shape to normalize over; eps: numerical stability; "
                "elementwise_affine: learnable gain/bias.",
                "returns": "Tensor of the same shape as the input.",
                "notes": "Unlike BatchNorm, statistics are computed per-sample and identical at train/eval.",
                "examples": ">>> m = nn.LayerNorm(10)\n>>> m(torch.randn(2, 10)).shape",
            },
        },
    )
    flinear = _node(
        "torch.nn.functional.linear", Lang.PYTHON, Kind.FUNCTION, module="torch.nn.functional",
        summary="Affine transform y = x A^T + b.",
        sig="linear(input, weight, bias=None) -> Tensor — applies a linear transformation.",
        full="Applies a linear transformation: y = x @ weight.T + bias. "
        "input: (*, in_features), weight: (out_features, in_features), bias: (out_features,). "
        "Output: (*, out_features).",
        tags=["stable", "training", "inference", "compile-safe", "functional"],
        url=page_url("generated/torch.nn.functional.linear", "torch.nn.functional.linear"),
        extra={
            "shape_example": {"input": "(B, L, in)", "output": "(B, L, out)", "constraints": "weight is (out, in)"},
            "c_binding": "torch._C._nn.linear",
            "sections": {
                "params": "input: (*, in_features); weight: (out_features, in_features); bias: optional (out_features,).",
                "returns": "Tensor of shape (*, out_features).",
                "examples": ">>> F.linear(torch.randn(2, 3), torch.randn(5, 3)).shape",
            },
        },
    )
    sdpa = _node(
        "torch.nn.functional.scaled_dot_product_attention", Lang.PYTHON, Kind.FUNCTION,
        module="torch.nn.functional",
        summary="Fused scaled dot-product attention.",
        sig="scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False) -> Tensor",
        full="Computes attention = softmax(QK^T / sqrt(d)) V with optional mask/causal. "
        "Dispatches to flash / memory-efficient / math backends.",
        tags=["stable", "training", "inference", "cuda", "compile-safe", "functional"],
        url=page_url(
            "generated/torch.nn.functional.scaled_dot_product_attention",
            "torch.nn.functional.scaled_dot_product_attention",
        ),
        extra={"shape_example": {"input": "(B, H, L, E)", "output": "(B, H, L, E)"}},
    )
    rsqrt = _node(
        "torch.rsqrt", Lang.PYTHON, Kind.FUNCTION, module="torch",
        summary="Reciprocal of the square root, elementwise.",
        sig="rsqrt(input) -> Tensor — returns 1/sqrt(input) elementwise.",
        full="Returns a new tensor with the reciprocal of the square-root of each element.",
        tags=["stable", "training", "inference", "compile-safe"],
        url=page_url("generated/torch.rsqrt", "torch.rsqrt"),
    )
    autograd_fn = _node(
        "torch.autograd.Function", Lang.PYTHON, Kind.CLASS, module="torch.autograd",
        summary="Base class for custom differentiable ops.",
        sig="class Function — subclass and implement staticmethods forward()/backward().",
        full="Subclass to define custom autograd operations. Implement forward(ctx, *args) and "
        "backward(ctx, *grad_outputs). Use ctx.save_for_backward. Validate with torch.autograd.gradcheck.",
        tags=["stable", "training"],
        url=page_url("generated/torch.autograd.Function", "torch.autograd.Function"),
    )
    py_syms = [layernorm, flinear, sdpa, rsqrt, autograd_fn]
    for s in py_syms:
        _insert_node(conn, s)
        parent = mods.get(s.module or "")
        if parent:
            _insert_edge(conn, Edge(src_id=parent.id, dst_id=s.id, kind=EdgeKind.CONTAINS))

    # related edges (same-lang seealso)
    _insert_edge(conn, Edge(src_id=layernorm.id, dst_id=rsqrt.id, kind=EdgeKind.RELATED))
    _insert_edge(conn, Edge(src_id=sdpa.id, dst_id=mods["torch.nn.attention"].id, kind=EdgeKind.RELATED))

    # --- C++ + ATen symbols and cross-language chain for linear ---
    at_linear = _node(
        "at::linear", Lang.CPP, Kind.FUNCTION, module="at::",
        summary="C++ ATen linear function.",
        sig="Tensor at::linear(const Tensor& input, const Tensor& weight, const Tensor& bias = {})",
        tags=["stable"],
        url="https://docs.pytorch.org/cppdocs/api/function_namespaceat.html",
    )
    at_linear_bw = _node(
        "at::linear_backward", Lang.CPP, Kind.FUNCTION, module="at::",
        summary="Backward for at::linear (derivative).",
        sig="std::tuple<Tensor,Tensor,Tensor> at::linear_backward(...)",
        tags=["stable"],
    )
    aten_linear = _node(
        "aten::linear", Lang.SCHEMA, Kind.ATEN_OP, module="aten::",
        summary="ATen linear op schema.",
        sig="linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor",
        tags=["composite", "has_autograd_formula", "cpu", "cuda"],
        extra={
            "schema": "linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor",
            "variants": ["function"],
            "structured": "composite",
            "dispatch": {
                "CPU": "at::native::linear",
                "CUDA": "at::native::linear",
                "CompositeImplicitAutograd": "at::native::linear",
            },
            "autograd_formula": "grad_input = grad.matmul(weight); "
            "grad_weight = grad.transpose(-2,-1).matmul(input); grad_bias = grad.sum(0)",
            "has_meta_kernel": True,
            "fake_tensor_ok": True,
            "python_bindings": ["torch.nn.functional.linear"],
        },
    )
    aten_layer_norm = _node(
        "aten::layer_norm", Lang.SCHEMA, Kind.ATEN_OP, module="aten::",
        summary="ATen layer_norm op schema.",
        sig="layer_norm(Tensor input, int[] normalized_shape, Tensor? weight=None, "
        "Tensor? bias=None, float eps=1e-05, bool cudnn_enable=True) -> Tensor",
        tags=["composite", "cpu", "cuda"],
        extra={
            "schema": "layer_norm(Tensor input, int[] normalized_shape, Tensor? weight=None, "
            "Tensor? bias=None, float eps=1e-05, bool cudnn_enable=True) -> Tensor",
            "variants": ["function"],
            "structured": "composite",
            "dispatch": {"CompositeImplicitAutograd": "at::native::layer_norm"},
            "autograd_formula": None,
            "has_meta_kernel": True,
            "fake_tensor_ok": True,
            "python_bindings": ["torch.nn.functional.layer_norm", "torch.nn.LayerNorm"],
        },
    )
    for s in (at_linear, at_linear_bw, aten_linear, aten_layer_norm):
        _insert_node(conn, s)

    # cross-language edges (design doc §3)
    _insert_edge(conn, Edge(src_id=flinear.id, dst_id=aten_linear.id, kind=EdgeKind.BINDS,
                            meta={"via": "torch._C._nn.linear"}))
    _insert_edge(conn, Edge(src_id=at_linear.id, dst_id=aten_linear.id, kind=EdgeKind.IMPL_OF))
    _insert_edge(conn, Edge(src_id=aten_linear.id, dst_id=at_linear.id, kind=EdgeKind.KERNEL_OF,
                            meta={"dispatch_key": "CUDA"}))
    _insert_edge(conn, Edge(src_id=at_linear_bw.id, dst_id=aten_linear.id, kind=EdgeKind.DERIVATIVE_OF))
    _insert_edge(conn, Edge(src_id=layernorm.id, dst_id=aten_layer_norm.id, kind=EdgeKind.BINDS))

    # --- Note ---
    note = _node(
        "autograd-mechanics", Lang.PYTHON, Kind.NOTE, module="torch.autograd",
        summary="How autograd records operations and computes gradients.",
        sig="Conceptual note on autograd internals.",
        full="Autograd builds a DAG of Function objects during the forward pass and traverses it "
        "in reverse to accumulate gradients. Covers requires_grad propagation, in-place op caveats, "
        "and the .grad accumulation semantics.",
        url=page_url("notes/autograd", "autograd-mechanics"),
        extra={
            "slug": "autograd-mechanics",
            "title": "Autograd mechanics",
            "sections": {
                "overview": "Autograd records a DAG of Function nodes and replays it in reverse.",
                "requires_grad": "requires_grad propagates through operations; leaf tensors accumulate .grad.",
                "in_place": "In-place operations can invalidate saved tensors needed for backward.",
            },
            "referenced_symbols": ["torch.autograd.Function"],
        },
    )
    _insert_node(conn, note)
    _insert_edge(conn, Edge(src_id=note.id, dst_id=autograd_fn.id, kind=EdgeKind.CITED_BY_NOTE))

    # --- Recipe (row in recipes table) ---
    conn.execute(
        "INSERT OR REPLACE INTO recipes (slug, title, one_line, problem, code, uses_symbols, caveats, url, source_hash) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "custom-autograd-function",
            "Custom autograd Function",
            "Subclass torch.autograd.Function with save_for_backward and validate with gradcheck.",
            "You need a custom differentiable op whose backward is not composed of existing autograd primitives.",
            "class Square(torch.autograd.Function):\n"
            "    @staticmethod\n"
            "    def forward(ctx, x):\n"
            "        ctx.save_for_backward(x)\n"
            "        return x * x\n"
            "    @staticmethod\n"
            "    def backward(ctx, g):\n"
            "        (x,) = ctx.saved_tensors\n"
            "        return g * 2 * x\n",
            json.dumps(["torch.autograd.Function"]),
            json.dumps(["Test with torch.autograd.gradcheck using float64 inputs."]),
            page_url("notes/extending", "custom-autograd-function"),
            _hash("recipe:custom-autograd-function"),
        ),
    )

    # --- Component (row in components table) ---
    rmsnorm_code = (
        "import torch\n"
        "import torch.nn as nn\n\n"
        "class RMSNorm(nn.Module):\n"
        "    def __init__(self, dim: int, eps: float = 1e-6):\n"
        "        super().__init__()\n"
        "        self.eps = eps\n"
        "        self.weight = nn.Parameter(torch.ones(dim))\n\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)\n"
        "        return norm * self.weight\n"
    )
    conn.execute(
        "INSERT OR REPLACE INTO components "
        "(slug, variant, code, hyperparams, shape_contract, uses_symbols, known_variants, caveats, url, source_hash) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "rmsnorm",
            "default",
            rmsnorm_code,
            json.dumps({"dim": 4096, "eps": 1e-6}),
            json.dumps({"input": "(B, L, D)", "output": "(B, L, D)"}),
            json.dumps(["torch.rsqrt", "torch.nn.Parameter"]),
            json.dumps(["rmsnorm", "layernorm", "groupnorm"]),
            json.dumps(["No bias term.", "fp32 accumulation recommended in fp16 training."]),
            page_url("generated/torch.nn.LayerNorm", "rmsnorm"),
            _hash("component:rmsnorm"),
        ),
    )

    conn.commit()
