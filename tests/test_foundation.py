"""
Foundation contract tests: schema, models, envelope, errors, taxonomy, sample DB.

These lock the frozen contract that every other work unit builds against.
"""

from __future__ import annotations

import json

import pytest

from pytorch_mcp.db import VERSION, apply_schema, init_db
from pytorch_mcp.envelope import Cite, Envelope, NextAction, err, guard_tier, ok
from pytorch_mcp.errors import ToolError, nearest_fqns
from pytorch_mcp.models import Edge, EdgeKind, Kind, Lang, Node, make_node_id
from pytorch_mcp.taxonomy import build_manifest, module_to_cluster
from pytorch_mcp.tools._common import (
    build_cite,
    neighbors,
    resolve_node,
)


# --- schema ----------------------------------------------------------------

def test_schema_tables_exist(tmp_path):
    conn = init_db(tmp_path / "t.db")
    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert {"nodes", "edges", "vec_nodes", "components", "recipes", "manifest_meta"} <= tables
    # fts_nodes is a virtual table
    all_names = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master").fetchall()
    }
    assert "fts_nodes" in all_names
    conn.close()


def test_apply_schema_idempotent(tmp_path):
    conn = init_db(tmp_path / "t.db")
    apply_schema(conn)  # second application must not raise
    conn.close()


# --- models ----------------------------------------------------------------

def test_node_roundtrip(tmp_path):
    conn = init_db(tmp_path / "t.db")
    node = Node(
        id=make_node_id(Kind.CLASS, "torch.nn.LayerNorm"),
        fqn="torch.nn.LayerNorm",
        lang=Lang.PYTHON,
        kind=Kind.CLASS,
        tags=["stable", "training"],
        extra={"k": "v"},
    )
    row = node.to_row()
    cols = ", ".join(row.keys())
    ph = ", ".join(f":{k}" for k in row)
    conn.execute(f"INSERT INTO nodes ({cols}) VALUES ({ph})", row)
    got = Node.from_row(conn.execute("SELECT * FROM nodes WHERE id=?", (node.id,)).fetchone())
    assert got.fqn == node.fqn
    assert got.tags == ["stable", "training"]
    assert got.extra == {"k": "v"}
    conn.close()


def test_make_node_id_prefixes():
    assert make_node_id(Kind.CLASS, "torch.nn.LayerNorm") == "sym:torch.nn.LayerNorm@" + VERSION
    assert make_node_id(Kind.ATEN_OP, "aten::linear").startswith("op:")
    assert make_node_id(Kind.NOTE, "autograd-mechanics").startswith("note:")
    assert make_node_id(Kind.MODULE, "torch.nn").startswith("mod:")


def test_edge_roundtrip():
    e = Edge(src_id="a", dst_id="b", kind=EdgeKind.KERNEL_OF, meta={"dispatch_key": "CUDA"})
    row = e.to_row()
    assert json.loads(row["meta"]) == {"dispatch_key": "CUDA"}
    back = Edge.from_row({**row})
    assert back.kind == EdgeKind.KERNEL_OF and back.meta["dispatch_key"] == "CUDA"


# --- envelope --------------------------------------------------------------

def test_envelope_ok_and_err():
    e = ok({"x": 1}, urls=["u"], doc_hashes=["h"], next_actions=[NextAction(tool="t")])
    assert isinstance(e, Envelope)
    assert e.cite.version == VERSION and e.cite.urls == ["u"]
    assert e.next_actions[0].tool == "t"
    e2 = err({"code": "E_UNKNOWN_FQN", "message": "x"})
    assert e2.data is None and e2.error["code"] == "E_UNKNOWN_FQN"


def test_cite_default_version():
    assert Cite().version == VERSION


def test_guard_tier_raises_when_too_large():
    with pytest.raises(ToolError) as exc:
        guard_tier("x" * 100000, "pytorch_signature")
    assert exc.value.code == "E_TIER_TOO_LARGE"


def test_guard_tier_ok_small():
    guard_tier("small", "pytorch_signature")  # no raise


# --- errors ----------------------------------------------------------------

def test_tool_error_constructors():
    assert ToolError.unknown_fqn("torch.nn.Foo").code == "E_UNKNOWN_FQN"
    assert ToolError.stale_version("2.4").code == "E_STALE_VERSION"
    assert ToolError.tier_too_large("pytorch_doc", 9, 8).code == "E_TIER_TOO_LARGE"


def test_nearest_fqns_finds_similar(db):
    near = nearest_fqns(db, "torch.nn.LayerNormalize", k=3)
    assert any("LayerNorm" in f for f in near)


# --- taxonomy --------------------------------------------------------------

def test_manifest_has_22_clusters():
    m = build_manifest()
    assert m["version"] == VERSION
    assert len(m["clusters"]) == 22
    assert all(c["purpose"] for c in m["clusters"])


def test_module_to_cluster_maps_nn():
    mapping = module_to_cluster()
    assert mapping["torch.nn"] == "nn-blocks"
    assert mapping["aten::"] == "aten-registry"


# --- _common over the sample DB --------------------------------------------

def test_resolve_node_by_fqn(db):
    n = resolve_node(db, fqn="torch.nn.LayerNorm")
    assert n.kind == Kind.CLASS and n.lang == Lang.PYTHON


def test_resolve_node_unknown_raises(db):
    with pytest.raises(ToolError) as exc:
        resolve_node(db, fqn="torch.nn.DefinitelyNotAThing")
    assert exc.value.code == "E_UNKNOWN_FQN"


def test_neighbors_crosslang(db):
    flinear = resolve_node(db, fqn="torch.nn.functional.linear")
    binds = neighbors(db, flinear.id, edge_kinds=["binds"])
    assert any(nbr.fqn == "aten::linear" for _, nbr in binds)


def test_build_cite_dedups(db):
    n = resolve_node(db, fqn="torch.nn.LayerNorm")
    cite = build_cite([n, n])
    assert len(cite.urls) == 1 and cite.version == VERSION
