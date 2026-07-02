"""
MCP tool implementations for the PyTorch 2.12 docs server.

Individual tool modules are added by their respective work units. The
:func:`register_all` function (owned by the server-wiring unit) imports each
tool module defensively so the server still starts if some tools are absent.
"""
