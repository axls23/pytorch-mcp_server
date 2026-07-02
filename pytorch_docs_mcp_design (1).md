# PyTorch 2.12 Docs → MCP Server — Design Doc

**Target consumer:** an agentic harness building foundation model architectures.
**Corpus:** `https://docs.pytorch.org/docs/2.12/` (pinned version).
**Deliverable of *this* doc:** a spec crisp enough to hand to the harness for implementation. Not code.

---

## 1. Goals / Non-Goals

**Primary use case:** quick experimentation with foundational architectures. The dominant agent loop is *try variant A → try variant B → compare → iterate* — transformer blocks, attention variants, normalization schemes, MoE routers, position encodings, SSM cells. Reference lookup is the fallback, not the main flow.

**Goals**
- Optimize for the **fast path**: from "try RMSNorm instead of LayerNorm" or "swap SDPA for FlexAttention with a sliding-window mask" to *working code* in ≤ 2 tool calls.
- Every PyTorch 2.12 public API is *addressable* by a stable FQN. But intent-first queries ("swiglu", "rotary embedding", "grouped query attention") resolve without the agent knowing the FQN.
- Agent can go **manifest → module → symbol → full doc** in monotonically increasing token cost. No accidental full-page dumps.
- **Component-level answers, not API-level.** For common architectural primitives (attention, norms, GLU variants, RoPE, MoE routing, checkpointing), a single call returns a runnable `nn.Module` with clearly marked hyperparameters. Composition is the unit of experimentation.
- **Side-by-side comparison is a first-class operation.** "SDPA vs FlexAttention vs manual" is *one* call, not three.
- Every response carries a **`cite`** field (canonical URL + anchor + doc-hash) so the harness / agent can backtrack, deduplicate, and reproduce.
- Version-pinned. `2.12` is baked into the citation and never silently drifts to `stable`.
- Answers the five questions an experimenting agent actually asks:
  1. *"Give me a working X block."* → `component` **(dominant call)**
  2. *"How do these N options differ?"* → `compare`
  3. *"What API does X?"* → `search`
  4. *"What does this call look like / what shapes?"* → `signature`
  5. *"How do I use it / gotchas?"* → `doc` / `note` / `recipe`

**Non-Goals**
- Not a code-execution sandbox. If the agent needs to run torch, that's the harness's `python_exec` tool. **Rationale:** (a) *separation of concerns* — this server is a pure, idempotent read surface over frozen documentation; mixing it with execution breaks caching by `doc_hash` and makes every response non-deterministic. (b) *security posture* — execution requires the zero-trust Docker sandbox already specified in the Local Agent OS; duplicating that inside the docs server means two isolation boundaries to audit instead of one. (c) *resource model* — docs serving is CPU-cheap and memory-flat (SQLite + small vector index); a torch runtime pulls in CUDA, GPU memory, and a multi-GB image, which would dominate the server's footprint and startup time for a capability 90% of calls don't need. (d) *lifecycle* — docs are pinned to `2.12` and change on release cadence; a runtime is pinned to installed wheels and changes per environment. Coupling them forces version lockstep the harness explicitly wants to avoid.
- Not a tutorial generator. Tutorials live at `pytorch.org/tutorials`; out of scope for v1.
- Not a fuzzy Q&A layer. LLM synthesis happens agent-side; the MCP is a *retrieval + citation* surface.

---

## 2. Source Material — What We Ingest, and Why It's Cheap

PyTorch's Python docs are Sphinx-generated; the C++ docs are Doxygen-generated. Six artifacts remove ~all scraping:

| Artifact | URL / Path | Use |
|---|---|---|
| `llms.txt` | `docs/2.12/llms.txt`* | LLM-oriented site map, already curated by PyTorch. Bootstraps Python taxonomy. |
| `objects.inv` | `docs/2.12/objects.inv` | Sphinx intersphinx inventory. Binary; maps every Python FQN → relative URL + anchor + domain. **Canonical Python symbol table.** |
| `_sources/*.md.txt` | `docs/2.12/_sources/<page>.md.txt` | Raw Markdown/MyST source per Python page — cleanest text, no HTML noise. |
| Doxygen XML | `cppdocs/xml/*.xml` (regenerate from source, or scrape `cppdocs/`) | **Canonical C++ symbol table.** Doxygen's XML output enumerates every class, function, template, macro, and member with full signatures, param docs, and cross-refs. Structurally cleaner than the Sphinx `_sources` — one XML per compound. |
| `native_functions.yaml` | `pytorch/aten/src/ATen/native/native_functions.yaml` @ v2.12 tag | **Canonical ATen op registry.** Each entry: op name, schema, dispatch table (CPU/CUDA/Meta/…), `structured`/`structured_delegate` classification, `variants`, autograd status. This is the file that defines what an "op" *is* in PyTorch. |
| `derivatives.yaml` | `pytorch/tools/autograd/derivatives.yaml` @ v2.12 tag | ATen op → autograd formula. Feeds `derivative_of` edges. Essential for any custom-op agent that needs to know if an op has a hand-written backward or falls back to composite. |
| `sitemap.xml` | `docs/2.12/sitemap.xml` + `cppdocs/sitemap.xml` | Fallback coverage check. |

*Note: the site currently publishes `llms.txt` under `stable`; we normalize its links to `2.12` URLs at ingest.

**Consequence:** ingestion is a small number of deterministic passes — (1) parse `objects.inv` for the Python symbol graph, (2) parse Doxygen XML for the C++ symbol graph, (3) parse `native_functions.yaml` + `derivatives.yaml` for the ATen op registry and its autograd edges, (4) fetch each Python `_sources/*.md.txt` once and chunk, (5) walk cross-refs to build `binds` / `impl_of` / `kernel_of` / `derivative_of` edges. No JS rendering, no HTML → text heuristics.

The Doxygen XML is the important unlock here. Scraping `cppdocs/` HTML is painful (templated C++ names, overload sets, `<code>` soup); Doxygen XML gives clean structured `<compound>` / `<memberdef>` records that map one-to-one to symbol nodes.

---

## 3. Data Model

Five node types. One graph. **Bilingual: Python + C++.**

```
Module    (torch.nn, torch.autograd, ..., torch::, at::, c10::)          — ~120 nodes
 └── Symbol  (Class | Function | Method | Attr | AtenOp)                  — ~6500 nodes
       ├── Doc     (parameters, returns, notes, examples, warnings)
       └── related → Symbol (see-also, referenced-by)
Note      (developer notes: autograd, cuda, dispatcher, stable ABI, ...) — ~30 nodes
Recipe    (curated compositions — see §7)                                 — ~40 nodes
```

**Every node has:**
```
id            : stable, content-addressed (e.g. sym:torch.nn.LayerNorm@2.12,
                                                sym:at::layer_norm@2.12,
                                                op:aten::layer_norm@2.12)
fqn           : "torch.nn.LayerNorm" | "at::layer_norm" | "aten::layer_norm"
lang          : "python" | "cpp" | "cuda" | "schema"
kind          : module | class | function | method | attribute | note | recipe | aten_op
version       : "2.12"
url           : canonical https URL with anchor
source_hash   : sha256 of the raw source chunk (change detection)
tier1_summary : ≤ 40 tokens
tier2_sig     : signature + one-paragraph description, ≤ 200 tokens
tier3_full    : parameters, returns, notes, examples — variable, ≤ 2k tokens
tags          : {stable | unstable}, {cpu | cuda | mps | xpu | mtia | meta},
                {inference | training}, {distributed}, {compile-safe},
                {structured | composite | functional},   // ATen op classification
                {has_autograd_formula}, {stable_abi}, ...
```

**Cross-language edges** — the load-bearing addition:
- `binds` — Python symbol → C++ symbol it wraps (`torch.nn.functional.linear` → `at::linear`)
- `impl_of` — C++ symbol → ATen op schema (`at::linear` → `aten::linear`)
- `kernel_of` — dispatcher-registered kernel → ATen op, per DispatchKey (`aten::linear @ CUDA` → `aten::linear`)
- `derivative_of` — autograd formula (from `derivatives.yaml`) → ATen op

Query: *"what actually runs when I call `F.linear` on CUDA in fp16?"* becomes a 4-hop traversal from the Python node to the CUDA kernel node with the fp16-relevant dispatch entry. That's the query that isn't answerable from either the Python docs *or* the C++ docs in isolation, and is exactly what an agent doing custom-op or fusion work needs.

Tags are the discriminator that lets `search` filter aggressively — critical for foundation-model work where "compile-safe attention op that works with FSDP" or "structured ATen op with a CUDA kernel and an autograd formula" is a real query.

---

## 4. Storage

Single artifact: `pytorch_2_12.db` (SQLite).

- **`nodes`** — the table above.
- **`edges`** — `(src_id, dst_id, kind)` where `kind ∈ {contains, related, extends, replaces, deprecated_by, cited_by_note}`.
- **`fts_nodes`** — SQLite FTS5 virtual table over `fqn`, `tier1_summary`, `tier2_sig` for lexical search.
- **`vec_nodes`** — either sqlite-vss or a sidecar `.npy` + faiss for semantic. Vectors from a small local embedder (BGE-small-en-v1.5 or `Qwen3-Embedding-0.6B`) computed on `fqn + tier1_summary + tier2_sig` — never on full docs (embedding a 2k-token page dilutes signal).
- **`recipes/*.md`** — separate directory, checked into the repo (not scraped).

One file. Ships as an OCI-mountable read-only volume. Matches the zero-trust Docker sandboxing model in the Local Agent OS design.

---

## 5. MCP Tool Surface

Nine tools. Deliberately thin. Every tool returns a JSON envelope with `cite` and `next_actions` so the agent can chain without guessing.

### 5.1 `pytorch_manifest`
Returns the top-level taxonomy (see §8). ~1.5k tokens. Called **at most once per session** — agents cache it.

```
in : { }
out: {
  version: "2.12",
  clusters: [ {id, title, modules: [fqn], purpose} ... ],
  cite: {url, doc_hash}
}
```

**Tool description shown to the agent** (this is the tokenomics-critical string):
> Returns the top-level map of PyTorch 2.12 organized by *what you're building*
> (tensor ops, autograd, nn primitives, attention, distributed/parallelism,
> compile & export, quantization, profiling, custom ops). Call this **once** at
> session start. Do **not** call again unless the session changes topic radically.

### 5.2 `pytorch_search`
Hybrid lexical (FTS5) + semantic (vec_nodes) with tag filtering.

```
in : {
  query        : string,
  kinds?       : ["class"|"function"|"method"|"note"|"recipe"|"aten_op"],
  langs?       : ["python"|"cpp"|"cuda"|"schema"],     // default: all
  modules?     : [fqn prefix],   // works for both `torch.nn` and `at::`
  tags?        : [tag],
  k?           : int (default 8, max 25),
  tier?        : "peek" (default) | "sig"
}
out: {
  hits: [ { id, fqn, kind, lang, tier1_summary, score, tags, cite } ],
  suggested_next: ["pytorch_signature(id=...)", ...]
}
```

Tool description (verbatim to agent):
> Search PyTorch 2.12 API. Default returns 8 hits at **peek** tier (~40 tokens
> each = ~350 tokens total). Use `tier="sig"` only when the search is the final
> lookup (~200 tokens/hit). Filter with `modules=["torch.nn"]`, `langs=["cpp"]`,
> or `tags=["compile-safe","training"]` to reduce noise. For ATen op work use
> `kinds=["aten_op"]`. Prefer *multiple narrow searches* over one broad one.

### 5.3 `pytorch_list_module`
Lists symbols under a module at peek tier.

```
in : { module: fqn, kind_filter?: [...], page?: int, page_size?: int (default 50, max 200) }
out: { module, symbols: [ {id, fqn, kind, tier1_summary} ], page, has_more, cite }
```

### 5.4 `pytorch_signature`
Cheap targeted lookup. One symbol → signature + short description + **shape/dtype example** (~200–250 tokens). Shape example is essential for experimentation — agents building blocks think in `(B, L, D)`, not in `Tensor`.

```
in : { id | fqn }
out: {
  id, fqn, kind, signature,
  shape_example: { input: "(B, L, D)", output: "(B, L, D)", constraints: "L % 2 == 0 if ..." },
  description, tags, related_ids: [...], cite
}
```

### 5.5 `pytorch_doc`
Full docs for a symbol or note. Includes parameters table, returns, notes, warnings, and up to 2 examples. ~1–2k tokens.

```
in : {
  id | fqn,
  sections? : ["params","returns","notes","warnings","examples"] // default = all
}
out: { id, fqn, sections: {...}, related_ids, cite }
```

`sections` is the escape hatch. Once the agent knows what it needs (usually just `params + notes`), it drops `examples` and cuts response by ~40%.

### 5.6 `pytorch_related`
Graph traversal from one symbol.

```
in : { id | fqn, edge_kinds?: [...], hops?: 1|2 (default 1) }
out: { root, neighbors: [ {id, fqn, edge_kind, tier1_summary} ], cite }
```

Use case: "I'm using `F.scaled_dot_product_attention` — what else is in `torch.nn.attention`?" or "what's the autograd-side of this op?"

### 5.7 `pytorch_note`
Developer notes are semantically different from API docs — they're *conceptual* (autograd mechanics, CUDA semantics, DDP internals, reproducibility). Separate tool = correct discoverability.

```
in : { id | slug }   // slug: "autograd-mechanics", "cuda-semantics", ...
out: { slug, title, sections: {...}, referenced_symbols: [...], cite }
```

### 5.8 `pytorch_recipe`
Curated compositions. Not scraped — hand-authored (or LLM-authored + reviewed) at ingest. Each recipe is a small worked pattern with citations back into the API graph. Examples in §7.

```
in  : { id | slug }
out : { slug, title, problem, code, uses_symbols: [...], caveats, cite }
```

### 5.9 `pytorch_component` — **the fast-path tool**
Returns a **runnable, self-contained `nn.Module`** for a common architectural primitive, with hyperparameters explicit and defaults sane. This is the tool that makes "quick experimentation" actually quick.

```
in : {
  slug            : string,           // "rmsnorm", "rope", "swiglu", "gqa", ...
  variant?        : string,           // e.g. "flex" | "sdpa" | "manual" for attention
  hyperparams?    : { dim, heads, ... } // overrides for the returned code
}
out: {
  slug, variant,
  code           : "class RMSNorm(nn.Module): ...",   // <= 60 lines, importable as-is
  hyperparams    : { dim: 4096, eps: 1e-6, ... },     // resolved values
  shape_contract : { input: "(B, L, D)", output: "(B, L, D)" },
  uses_symbols   : ["torch.rsqrt", "torch.nn.Parameter", ...],
  known_variants : ["rmsnorm", "layernorm", "groupnorm"],   // for follow-up compare
  caveats        : ["no bias term", "fp32 accumulation recommended in fp16 training"],
  cite           : {...}
}
```

Tool description (verbatim to agent):
> Returns a working `nn.Module` for a foundation-model primitive (attention
> variants, norms, GLU variants, positional encodings, MoE routers, SSM cells,
> etc.). Prefer this over composing from raw APIs when you're iterating on
> architecture. The returned code is drop-in runnable. Use `variant` to pick
> among implementations (e.g. attention: `sdpa` | `flex` | `manual`) and
> `hyperparams` to override defaults. Follow up with `pytorch_compare` if you
> want to see multiple variants side-by-side.

Component slugs for v1 (each has 1–4 variants):
- Attention: `mha`, `gqa`, `mqa`, `sliding_window_attention`, `sink_attention`
- Norms: `layernorm`, `rmsnorm`, `groupnorm`, `qk_norm`
- Position: `rope`, `alibi`, `learned_pos`, `nope`
- FFN: `mlp`, `swiglu`, `geglu`, `moe_ffn`
- MoE: `top_k_router`, `expert_choice_router`, `switch_router`
- SSM / recurrent: `mamba_block`, `retnet_msr`, `gla_block`
- Diffusion: `timestep_embedding`, `adaln_zero`
- Blocks: `pre_norm_transformer_block`, `post_norm_transformer_block`, `parallel_block`
- Training-side: `activation_checkpoint_wrapper`, `ema_wrapper`

Components are **generated at ingest**, LLM-drafted + human-reviewed + unit-tested (each ships with a `test_shapes.py`). They live in the DB as blobs alongside the API graph and are versioned with the same `doc_hash` mechanism.

### 5.10 `pytorch_compare` — **side-by-side, one call**
The "which of these should I use" question. Returns a compact matrix over up to 5 symbols or components.

```
in : {
  targets    : [ {kind: "symbol"|"component", id_or_slug: "..."} , ... ],   // 2–5
  axes?      : ["signature", "shape_contract", "compile_safe", "backward",
                "memory", "flops_note", "caveats"]                          // default: all
}
out: {
  targets      : [...],
  matrix       : { <axis>: { <target_id>: "..." } },
  recommendation_hint: "flex for custom masks; sdpa for the fused fast path; manual for teaching.",
  cite         : {...}
}
```

Tool description (verbatim to agent):
> Compare 2–5 APIs or components side-by-side on shape, compile safety, backward
> behavior, memory profile, and caveats. Use this **instead of** N × `pytorch_doc`
> calls when you're choosing between options. Typical: comparing attention
> variants, norm variants, or optimizer choices.

### 5.11 `pytorch_op_schema` — **ATen op registry lookup**
For custom-op work: given an op name, return its schema, dispatch table, structured/composite classification, and autograd status. Backed by `native_functions.yaml` + `derivatives.yaml`.

```
in : { op: "aten::linear" | "aten::_scaled_dot_product_flash_attention" | ... }
out: {
  op, schema,                               // "linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor"
  variants           : ["function", "method"],
  structured         : "structured" | "structured_delegate" | "composite" | "none",
  dispatch           : { CPU: "at::native::linear", CUDA: "at::native::linear",
                         Meta: "...", CompositeImplicitAutograd: "...", ... },
  autograd_formula   : "grad_input = grad.mm(weight); grad_weight = grad.t().mm(input); ..."
                     | null,   // null = composite, autograd falls out of primitives
  has_meta_kernel    : true,
  fake_tensor_ok     : true,
  python_bindings    : ["torch.nn.functional.linear", "torch.Tensor.matmul (partial)"],
  cite               : {...}
}
```

Tool description (verbatim to agent):
> Return the ATen op schema, dispatch table (which C++ function runs per device
> and per DispatchKey), structured/composite classification, and autograd
> formula for a given ATen op. Use this before writing a custom op, a meta
> kernel, or a fake-tensor rule — it tells you whether the op has a hand-written
> backward, which device kernels exist, and what Python entry points wrap it.

### 5.12 `pytorch_crosslang` — **Python ↔ C++ ↔ ATen traversal**
The killer query: "what actually runs?" Follows `binds`, `impl_of`, `kernel_of`, `derivative_of` edges from any node.

```
in : {
  id | fqn,                                 // start from any language
  direction? : "down" (default) | "up",     // Python→C++→kernel, or kernel→Python
  device?    : "CPU" | "CUDA" | "Meta" | ... // filter dispatch traversal
}
out: {
  chain: [
    { lang: "python", fqn: "torch.nn.functional.linear", ... },
    { lang: "python", fqn: "torch._C._nn.linear", note: "C binding" },
    { lang: "schema", fqn: "aten::linear", ... },
    { lang: "cpp",    fqn: "at::linear", ... },
    { lang: "cpp",    fqn: "at::native::linear",  dispatch_key: "CUDA", ... },
    { lang: "cpp",    fqn: "at::linear_backward", role: "derivative" }
  ],
  cite: {...}
}
```

Tool description (verbatim to agent):
> Trace what actually executes when a Python call is made — from the Python
> entry point through the C binding, ATen op schema, C++ implementation,
> dispatcher-registered device kernel, and autograd formula. Use `direction="up"`
> to go the other way (starting from a kernel, find the Python API). Essential
> for kernel fusion, custom-op replacement, and debugging `torch.compile`
> lowering.

### 5.13 `pytorch_diff` *(v1.1, optional)*
Compare 2.12 API against a previous version. Useful when the agent's training data thinks it's 2.4. Requires ingesting `objects.inv` for prior versions — small cost, big value. Punt to v1.1.

---

## 6. Response Envelope & Backtracking

Every tool returns:

```json
{
  "data":  { ... tool-specific ... },
  "cite":  {
    "urls":       ["https://docs.pytorch.org/docs/2.12/nn.html#torch.nn.LayerNorm"],
    "doc_hashes": ["sha256:..."],
    "version":    "2.12",
    "retrieved_at": "2026-07-02T00:00:00Z"
  },
  "next_actions": [           // suggested follow-ups, tokenomics-aware
    { "tool": "pytorch_doc", "args": {"fqn": "..."}, "why": "..." }
  ]
}
```

`doc_hash` is the sha256 of the raw `_sources` chunk the tier came from. Two agents citing the same hash provably read the same text. The harness can build an audit log by just concatenating hashes — no need to re-fetch.

`next_actions` is the mechanism that keeps agents on the tokenomic path. A `search` result tells the agent *"here's the FQN, next call `signature`, not `doc`, unless you're about to write code"*.

---

## 7. Recipes — Why They Exist

An agent building a foundation model asks *"give me a compile-safe MoE forward with expert parallelism."* No single API answers that. Recipes are ≤ 300-line hand-authored patterns keyed to real APIs. They're the closest thing to institutional knowledge the MCP surfaces.

Minimum v1 recipe set (each ≤ 500 tokens, each cites 3–8 symbols):

- `custom-autograd-function` — subclass `torch.autograd.Function`, save_for_backward, testing with `gradcheck`.
- `higher-order-grads-with-func` — `torch.func.grad`, `vmap`, composing with `functional_call`.
- `fsdp2-fully-shard` — `torch.distributed.fsdp.fully_shard` module wrap, mixed precision policy, checkpointing.
- `tensor-parallel-attention` — `torch.distributed.tensor.parallel.parallelize_module`, `ColwiseParallel` / `RowwiseParallel`.
- `pipeline-parallel-basic` — `torch.distributed.pipelining` schedules.
- `flex-attention-block-mask` — `torch.nn.attention.flex_attention` with score/mask mods.
- `sdpa-backend-selection` — `torch.nn.attention.sdpa_kernel` context, memory-efficient vs flash vs cudnn.
- `torch-compile-training-loop` — `torch.compile` w/ dynamic shapes, guards, cache reuse.
- `torch-export-for-inference` — `torch.export.export`, `Dim`, decomposition passes.
- `custom-op-with-torch-library` — `torch.library.custom_op`, fake tensor, `torch.library.opcheck`.
- `activation-checkpointing` — `torch.utils.checkpoint`, selective activation checkpointing with `create_selective_checkpoint_contexts`.
- `mixed-precision-scaler` — `torch.amp.autocast`, `torch.amp.GradScaler`.
- `dtensor-basics` — `torch.distributed.tensor.DTensor`, placements, redistribution.
- `nested-jagged-tensor` — `torch.nested`, variable-length sequences without padding.
- `flop-count-and-profile` — `torch.utils.flop_counter.FlopCounterMode`, `torch.profiler`.
- `deterministic-training` — `torch.use_deterministic_algorithms`, seeding, `torch.utils.deterministic`.
- `dynamo-graph-break-triage` — reading `torch._logging` output, `torch._dynamo.explain`.
- `custom-cuda-kernel-via-cpp-extension` — `torch.utils.cpp_extension`, `load_inline`.

**C++ / dispatcher / custom-op recipes (v1):**
- `torch-library-custom-op-full` — end-to-end: `TORCH_LIBRARY` schema declaration, `TORCH_LIBRARY_IMPL` per-backend kernels, autograd registration via `torch::autograd::Function`, meta kernel, fake-tensor rule, `torch.library.opcheck` validation.
- `fused-rmsnorm-cuda` — vectorized load, warp-reduce, welford variance not needed (RMS only), Python binding, backward derived analytically, dispatched via TORCH_LIBRARY.
- `fused-rope-kernel` — CUDA kernel for rotary embedding fused with the QK projection output, meta kernel for shape prop, torch.compile compatibility check.
- `custom-attention-kernel-with-flex-fallback` — write a CUDA kernel for a novel mask pattern, register with dispatcher, use `flex_attention` as the reference/fallback path, `opcheck` for equivalence.
- `structured-kernel-conversion` — take a composite op and rewrite as a structured ATen op with a meta function; entry in `native_functions.yaml`, generated boilerplate, correctness under `torch.compile` and `export`.
- `stable-abi-op-for-deployment` — write a custom op against `libtorch_stable_abi` so it survives major-version bumps of the runtime; see `torch/csrc/stable/*` and the `libtorch_stable_abi` note.
- `aotinductor-package-and-load` — compile a model with AOTInductor, package as `.so`, load from C++ (LibTorch) without a Python runtime.
- `libtorch-inference-only-cpp` — LibTorch-only inference binary: load a compiled model, run a forward, no Python. For minimal deployment targets.
- `autograd-function-in-cpp` — subclass `torch::autograd::Function`, `save_for_backward`, use in a Python `nn.Module` transparently.
- `dispatch-key-selective-override` — register a kernel for a subset of DispatchKeys (e.g. only `AutogradCUDA`) while letting others fall through to composite.

Every recipe has a small header agents can `search` against:

```yaml
slug: fsdp2-fully-shard
one_line: Shard a transformer with fully_shard, mixed precision, and activation checkpointing.
uses: [torch.distributed.fsdp.fully_shard, torch.distributed.fsdp.MixedPrecisionPolicy,
       torch.utils.checkpoint.checkpoint]
gotchas: [param_dtype vs reduce_dtype, foreach vs fused optim interaction,
          state_dict sharding format]
```

---

## 8. Taxonomy (Cluster Layer over 2.12 Modules)

The manifest exposes clusters, not raw module names, because that's how architecture-building thinking is organized. Direct grounding in the 2.12 module list from `docs/2.12/index.html`:

1. **Core tensor & math** — `torch`, `torch.Tensor`, tensor_attributes, tensor_view, `torch.linalg`, `torch.fft`, `torch.special`, `torch.signal`, `torch.masked`, `torch.nested`, `torch.sparse`, `torch.random`, complex_numbers, named_tensor.
2. **Autograd & functional transforms** — `torch.autograd`, `torch.func`, notes/autograd, notes/gradcheck.
3. **Neural-network building blocks** — `torch.nn`, `torch.nn.functional`, `torch.nn.init`, `torch.nn.attention`, notes/modules.
4. **Optimization** — `torch.optim`, `torch.distributed.optim`.
5. **Mixed precision & numerics** — `torch.amp`, notes/amp_examples, notes/numerical_accuracy.
6. **Devices & accelerators** — `torch.accelerator`, `torch.cpu`, `torch.cuda`, `torch.cuda.memory`, `torch.mps`, `torch.xpu`, `torch.mtia`, meta device, `torch.backends`, notes/cuda, notes/mps, notes/hip, notes/mkldnn.
7. **Distributed & parallelism** — `torch.distributed`, `torch.distributed.tensor`, `torch.distributed.fsdp`, `torch.distributed.fsdp.fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`, `torch.distributed.elastic`, `torch.distributed.checkpoint`, symmetric_memory, DDP comm hooks, notes/ddp, RPC.
8. **Compile, export & FX** — `torch.compiler`, `torch.export`, `torch.fx`, `torch.fx.experimental`, `torch.nativert`, `torch.package`.
9. **Custom ops & extensions** — `torch.library`, `torch.utils.cpp_extension`, `torch.overrides`, notes/extending, notes/custom_operators, notes/libtorch_stable_abi.
10. **Quantization & deployment** — `torch.quantization`, `torch.onnx`, `torch.utils.mobile_optimizer`.
11. **Data pipeline** — `torch.utils.data`, `torch.utils.dlpack`.
12. **Profiling & observability** — `torch.profiler`, `torch.utils.benchmark`, `torch.utils.flop_counter`, `torch.utils.module_tracker`, `torch.monitor`, `torch._logging`.
13. **Checkpointing & serialization** — `torch.utils.checkpoint`, notes/serialization, `torch.hub`, `torch.utils.model_zoo`.
14. **Reproducibility & environment** — `torch.utils.deterministic`, notes/randomness, `torch.__config__`, `torch.__future__`, torch_environment_variables.
15. **Distributions & probabilistic** — `torch.distributions`.
16. **Utility** — `torch.futures`, `torch.testing`, `torch.Size`, `torch.Storage`, type_info.

**C++ / native layer clusters (17–22):**

17. **LibTorch core** — `at::Tensor`, `at::TensorOptions`, `at::Scalar`, factory functions in `at::`, `torch::Tensor` (frontend wrapper), `c10::TensorImpl`, `c10::Storage`, `c10::Device`, `c10::TensorTypeSet`.
18. **ATen op registry** — `native_functions.yaml` entries as first-class nodes (`aten_op` kind). Structured / composite / functional classification, dispatch tables, autograd formulas from `derivatives.yaml`.
19. **Dispatcher** — `c10::Dispatcher`, `DispatchKey`, `DispatchKeySet`, `TORCH_LIBRARY`, `TORCH_LIBRARY_IMPL`, `TORCH_LIBRARY_FRAGMENT`, `Library::impl`, key semantics (`AutogradCUDA`, `CompositeImplicitAutograd`, `Meta`, `FakeTensorMode`).
20. **C++ autograd** — `torch::autograd::Function`, `torch::autograd::Variable`, `AutogradMeta`, custom `Node` subclasses, saved-variable mechanics.
21. **CUDA C++ surface** — `at::cuda::CUDAStream`, `at::cuda::CUDAEvent`, `at::cuda::getCurrentCUDAStream`, `c10::cuda::CUDACachingAllocator`, launch bounds patterns, `TORCH_CHECK` in kernels, `AT_DISPATCH_*` macros for dtype dispatch.
22. **Native runtime & deployment** — `torch::jit::Module`, `torch::deploy` (deprecated in 2.12), `torch::export::load` (nativert), AOTInductor C++ ABI, `libtorch_stable_abi`, `torch::inductor` runtime.

Each cluster in the manifest carries a ~30-token `purpose` string so the agent can pick without expanding the module list.

---

## 9. Tokenomics — Explicit Budget

Approximate token budget per call, so the harness can plan:

| Tool | Peek | Typical | Ceiling |
|---|---:|---:|---:|
| `pytorch_manifest` | — | 1.5k | 2k |
| `pytorch_search` (k=8, peek) | 400 | 600 | 1k |
| `pytorch_search` (k=8, sig) | 1.2k | 1.8k | 2.5k |
| `pytorch_list_module` (page=50) | 1.5k | 2k | 3k |
| `pytorch_signature` | 150 | 200 | 300 |
| `pytorch_doc` (all sections) | 800 | 1.5k | 2.5k |
| `pytorch_doc` (params+notes only) | 400 | 700 | 1.2k |
| `pytorch_related` (hop=1) | 300 | 500 | 800 |
| `pytorch_note` | 1k | 2k | 4k |
| `pytorch_recipe` | 300 | 500 | 800 |
| `pytorch_component` | 500 | 900 | 1.5k |
| `pytorch_compare` (3 targets) | 400 | 700 | 1.2k |
| `pytorch_op_schema` | 400 | 600 | 1k |
| `pytorch_crosslang` (chain depth 4–6) | 500 | 800 | 1.2k |

Rules baked into the tool descriptions the agent sees:
- **Fast-path first.** If the query maps to a component slug, call `pytorch_component` — do not compose from raw APIs. One call ≈ 900 tokens vs 3–5 raw-API calls ≈ 3–5k tokens for the same output.
- **Compare, don't triangulate.** For "which of N should I use?" call `pytorch_compare` once, not `pytorch_doc` N times. Saves ~3–4× tokens.
- **Never** call `pytorch_doc` before `pytorch_signature` unless you've already committed to using the symbol.
- **Never** call `pytorch_list_module` if `pytorch_search` with `modules=[...]` would do.

**Fast-path workflow** (the target loop for quick experimentation):
```
pytorch_component(slug="gqa", variant="sdpa")     → ~900 tok, note known_variants
pytorch_component(slug="gqa", variant="flex")     → ~900 tok
pytorch_compare(targets=[both])                    → ~700 tok
# agent now has 2 runnable modules + a decision matrix in ~2.5k tokens
```

Compare against the reference-lookup path (search → doc × 2 → related): same information at ~4–6k tokens, and no runnable code.

A typical "try a component variant" iteration costs **~2–3k tokens**. A "design a whole architecture" session, **~15–25k**. Fits comfortably in an 8B/7B local model context with room for the actual reasoning trace.

---

## 10. Ingestion Pipeline (for the Harness)

```
Stage 1: bootstrap
  - fetch objects.inv (~500KB) → parse with sphobjinv or custom decoder
  - fetch llms.txt          → normalize URLs to /2.12/
  - fetch sitemap.xml       → coverage set (Python)
  - fetch cppdocs/sitemap.xml → coverage set (C++)
  - clone pytorch/pytorch @ v2.12 tag, sparse-checkout:
      aten/src/ATen/native/native_functions.yaml
      tools/autograd/derivatives.yaml
      docs/cpp/source/**       (Doxygen config + inputs, if regenerating)
  - diff coverage sets, log gaps

Stage 2: fetch/generate structured sources
  - Python: for each unique page in objects.inv + sitemap:
      GET /docs/2.12/_sources/<page>.md.txt, store raw + sha256
  - C++: run doxygen with XML output on the v2.12 tag (or scrape cppdocs/xml/
      if the site publishes it). Output: one XML per compound.
  - ATen: parse native_functions.yaml → op nodes with schema, dispatch, variants,
      structured classification
  - Autograd: parse derivatives.yaml → derivative_of edges + formula strings

Stage 3: parse
  - Python: MyST → AST → per-symbol chunks
  - C++:    Doxygen XML → per-compound / per-member chunks (fully signature-
            preserving, templates and overloads distinct)
  - Build containment: (Module → Symbol) for both langs
  - Build cross-lang edges:
      binds        : match Python C-bindings (torch._C.*) to ATen op names,
                     then to at:: functions by naming convention +
                     PyMethodDef tables in torch/csrc/
      impl_of      : at::foo → aten::foo via native_functions.yaml dispatch
                     entries
      kernel_of    : each dispatch entry (per DispatchKey) → aten op
      derivative_of: derivatives.yaml entry → aten op
  - Build same-lang related edges from :meth:/:class:/:func:/`.. seealso::`
    (Python) and Doxygen `\ref` / `\see` (C++)

Stage 4: enrich (LLM-in-the-loop, one-shot)
  - tier1_summary : ≤ 40 tokens per node, generated by local model, human-
    spot-checked. For ATen ops, seed from schema; for C++ symbols, seed from
    Doxygen brief.
  - tags          : rule-based first (module → tag map, DispatchKey → device
    tag, structured flag → structured tag), LLM fallback

Stage 5: index
  - populate SQLite: nodes, edges, fts_nodes
  - embed tier1+tier2 → vec_nodes
  - author recipes (§7) — including the C++/dispatcher recipe set
  - author components (§5.9) — LLM-drafted, human-reviewed, each ships with
    test_shapes.py that must pass under torch 2.12 before ingest completes.
    C++-flavored components (e.g. `fused_rmsnorm` variant) additionally ship
    with an `opcheck` test.

Stage 6: freeze
  - SQLite VACUUM → pytorch_2_12.db (~120–180 MB with C++/ATen layer)
  - sign with cosign / sha256 the artifact
  - ship as read-only OCI volume
```

Re-run on every 2.x point release. Store one DB per version; the MCP process holds a version→DB map for `pytorch_diff` (v1.1).

---

## 11. Harness Integration Notes

- **Protocol:** MCP over stdio for local, streamable-HTTP for daemon mode. No auth needed for local; use bearer for daemon.
- **Grammar-constrained JSON:** every tool's output schema is small and closed — publish JSON Schemas alongside the server so the harness can constrain decoding on the *agent* side too.
- **Idempotence:** all reads are pure. Cache aggressively by `(tool, args_hash, doc_hash)` — a warm cache turns most calls into memory reads.
- **Determinism:** freeze `objects.inv` per version. `search` results should be stable given identical DB + query.
- **Failure modes to surface explicitly:**
  - `E_UNKNOWN_FQN` — with 3 nearest FQNs from FTS (helps agent self-correct typos like `torch.nn.LayerNormalize`).
  - `E_STALE_VERSION` — agent asked for 2.4 but only 2.12 loaded.
  - `E_TIER_TOO_LARGE` — response would exceed the tier ceiling; suggests a narrower tool.
- **Observability:** emit OpenTelemetry spans per tool call with `tool.name`, `args_hash`, `bytes_out`, `cache_hit`. Slots into the existing OTel layer in the Local Agent OS.

---

## 12. Open Design Questions (for the harness to weigh in on)

1. **Vector index location** — bake into the SQLite (sqlite-vss) vs sidecar faiss? sqlite-vss keeps it one file, faiss is faster past ~50k vectors. We're at ~3k — sqlite-vss wins.
2. **Recipe authoring** — hand-write all v1 recipes, or seed with LLM drafts + manual review? Recommend the latter, given the recipe list is ~30 items.
3. **Should `pytorch_search` also cover developer notes?** Yes — tagged as `kind:"note"`. The agent shouldn't have to know a concept lives in notes vs API.
4. **Cross-project (torchvision, torchaudio, torchao) later?** Same design generalizes — add a `project` field, ingest each `objects.inv`. Punt to v2 unless the harness needs it now.

---

## 13. Summary — What the Harness Gets

- One SQLite artifact per PyTorch version (~120–180 MB), covering **both** the Python and C++ (LibTorch / ATen / dispatcher) surface.
- **Thirteen** MCP tools, tiered by cost, self-describing to agents.
  - Fast path for experimentation: `pytorch_component`, `pytorch_compare`.
  - Reference lookup: `pytorch_manifest`, `pytorch_search`, `pytorch_list_module`, `pytorch_signature`, `pytorch_doc`, `pytorch_related`, `pytorch_note`, `pytorch_recipe`.
  - C++ / custom-op layer: `pytorch_op_schema`, `pytorch_crosslang`.
  - v1.1: `pytorch_diff`.
- Cross-language graph: `binds` / `impl_of` / `kernel_of` / `derivative_of` edges make "what actually runs when I call `F.linear` on CUDA in fp16?" a single tool call.
- Every response cite-able and cache-keyable by `doc_hash`.
- ~40 recipes + ~30 runnable components as institutional knowledge over the raw API. Components ship with shape tests (and `opcheck` for C++ variants) that must pass under torch 2.12 at ingest.
- Fast-path cost for a single "try variant A vs B" iteration: **~2–3k tokens**. Custom-op design session (schema lookup + crosslang trace + kernel recipe): **~4–6k tokens**. Whole-architecture session: **~15–25k tokens** — leaves plenty of context on a local 7–8B model for the actual design reasoning.

Ready to hand off.
