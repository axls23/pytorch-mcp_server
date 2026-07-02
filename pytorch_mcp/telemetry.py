"""
OpenTelemetry span helper for tool calls (design doc §11).

No-op when ``opentelemetry-api`` is not installed, so the server has no hard
dependency on OTel. Emits a span per tool call with ``tool.name``, ``args_hash``,
``bytes_out``, and ``cache_hit`` attributes.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from typing import Any, Iterator, Optional

try:  # pragma: no cover - depends on optional install
    from opentelemetry import trace

    _tracer = trace.get_tracer("pytorch_mcp")
except Exception:  # pragma: no cover
    _tracer = None


def args_hash(args: Any) -> str:
    """Stable short hash of tool args, for cache keys and span attributes."""
    try:
        blob = json.dumps(args, sort_keys=True, default=str)
    except TypeError:
        blob = str(args)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@contextmanager
def tool_span(name: str, args: Any = None) -> Iterator["SpanHandle"]:
    """Context manager yielding a handle to record ``bytes_out`` / ``cache_hit``."""
    handle = SpanHandle()
    if _tracer is None:
        yield handle
        return
    with _tracer.start_as_current_span(f"tool.{name}") as span:  # pragma: no cover
        span.set_attribute("tool.name", name)
        if args is not None:
            span.set_attribute("args_hash", args_hash(args))
        try:
            yield handle
        finally:
            if handle.bytes_out is not None:
                span.set_attribute("bytes_out", handle.bytes_out)
            span.set_attribute("cache_hit", bool(handle.cache_hit))


class SpanHandle:
    """Mutable handle the tool body fills in during a :func:`tool_span`."""

    def __init__(self) -> None:
        self.bytes_out: Optional[int] = None
        self.cache_hit: bool = False
