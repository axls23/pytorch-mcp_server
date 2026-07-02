"""
Ingestion configuration: pinned source URLs and the sample-mode page set.

Design doc §2 (source artifacts) and §10 (pipeline).
"""

from __future__ import annotations

from ..db import VERSION

DOCS_BASE = f"https://docs.pytorch.org/docs/{VERSION}"
CPPDOCS_BASE = "https://docs.pytorch.org/cppdocs"

# Sphinx / site artifacts (design doc §2).
OBJECTS_INV_URL = f"{DOCS_BASE}/objects.inv"
LLMS_TXT_URL = f"{DOCS_BASE}/llms.txt"
SITEMAP_URL = f"{DOCS_BASE}/sitemap.xml"
CPP_SITEMAP_URL = f"{CPPDOCS_BASE}/sitemap.xml"

# pytorch/pytorch @ v2.12 tag — sparse-checkout targets (design doc §2).
PYTORCH_GIT = "https://github.com/pytorch/pytorch.git"
PYTORCH_TAG = "v2.12.0"
NATIVE_FUNCTIONS_PATH = "aten/src/ATen/native/native_functions.yaml"
DERIVATIVES_PATH = "tools/autograd/derivatives.yaml"


def source_url(page: str) -> str:
    """URL of a Python page's raw MyST source (``_sources/<page>.md.txt``)."""
    return f"{DOCS_BASE}/_sources/{page}.md.txt"


def page_url(page: str, anchor: str | None = None) -> str:
    """Canonical HTML URL for a page (with optional anchor)."""
    url = f"{DOCS_BASE}/{page}.html"
    return f"{url}#{anchor}" if anchor else url


# ---------------------------------------------------------------------------
# SAMPLE_PAGES — the ~8 pages the ``--sample`` build ingests. Chosen to exercise
# every tool, including the cross-language chain (F.linear -> aten::linear ->
# at::linear -> derivative) and the recipe/component/note surfaces.
#
# Content-authoring units (recipes/components) may APPEND to this list; it is
# additive and never reordered/removed, so the sample DB stays a superset.
# ---------------------------------------------------------------------------
SAMPLE_PAGES: list[str] = [
    "generated/torch.nn.LayerNorm",
    "generated/torch.nn.functional.linear",
    "generated/torch.nn.functional.scaled_dot_product_attention",
    "generated/torch.rsqrt",
    "nn.attention",
    "generated/torch.autograd.Function",
]

# Notes ingested in sample mode (slug -> title).
SAMPLE_NOTES: dict[str, str] = {
    "autograd-mechanics": "Autograd mechanics",
}

# ATen ops seeded in sample mode (used by op_schema / crosslang).
SAMPLE_ATEN_OPS: list[str] = [
    "aten::linear",
    "aten::layer_norm",
]
