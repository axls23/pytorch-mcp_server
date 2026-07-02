"""
Cluster taxonomy for ``pytorch_manifest`` (design doc §8).

22 clusters (16 Python + 6 C++/native) over the PyTorch 2.12 module list. Each
carries a ~30-token ``purpose`` so the agent can pick a cluster without
expanding the module list. This is data, not scraped content — checked in.
"""

from __future__ import annotations

from typing import Any

from .db import VERSION

# Each cluster: id, title, purpose (<= ~30 tokens), modules (fqn list).
CLUSTERS: list[dict[str, Any]] = [
    {
        "id": "core-tensor-math",
        "title": "Core tensor & math",
        "purpose": "Tensor creation, elementwise/linear-algebra/FFT math, sparse/nested/masked tensors, RNG.",
        "modules": [
            "torch", "torch.Tensor", "torch.linalg", "torch.fft", "torch.special",
            "torch.signal", "torch.masked", "torch.nested", "torch.sparse", "torch.random",
        ],
    },
    {
        "id": "autograd-func",
        "title": "Autograd & functional transforms",
        "purpose": "Reverse-mode autograd and functional transforms (grad, vmap, functional_call).",
        "modules": ["torch.autograd", "torch.func"],
    },
    {
        "id": "nn-blocks",
        "title": "Neural-network building blocks",
        "purpose": "Layers, functional ops, init, and the attention subpackage (SDPA, FlexAttention).",
        "modules": ["torch.nn", "torch.nn.functional", "torch.nn.init", "torch.nn.attention"],
    },
    {
        "id": "optim",
        "title": "Optimization",
        "purpose": "Optimizers and distributed optimizers.",
        "modules": ["torch.optim", "torch.distributed.optim"],
    },
    {
        "id": "amp-numerics",
        "title": "Mixed precision & numerics",
        "purpose": "Autocast, GradScaler, and numerical-accuracy guidance.",
        "modules": ["torch.amp"],
    },
    {
        "id": "devices",
        "title": "Devices & accelerators",
        "purpose": "CPU/CUDA/MPS/XPU/MTIA/meta device management, memory, and backends.",
        "modules": [
            "torch.accelerator", "torch.cpu", "torch.cuda", "torch.cuda.memory",
            "torch.mps", "torch.xpu", "torch.mtia", "torch.backends",
        ],
    },
    {
        "id": "distributed",
        "title": "Distributed & parallelism",
        "purpose": "DTensor, FSDP, tensor/pipeline parallelism, checkpointing, elastic, RPC.",
        "modules": [
            "torch.distributed", "torch.distributed.tensor", "torch.distributed.fsdp",
            "torch.distributed.fsdp.fully_shard", "torch.distributed.tensor.parallel",
            "torch.distributed.pipelining", "torch.distributed.elastic",
            "torch.distributed.checkpoint",
        ],
    },
    {
        "id": "compile-export-fx",
        "title": "Compile, export & FX",
        "purpose": "torch.compile, export, FX graph transforms, nativert, package.",
        "modules": [
            "torch.compiler", "torch.export", "torch.fx", "torch.fx.experimental",
            "torch.nativert", "torch.package",
        ],
    },
    {
        "id": "custom-ops",
        "title": "Custom ops & extensions",
        "purpose": "torch.library, cpp_extension, overrides; extending/custom-op/stable-ABI notes.",
        "modules": ["torch.library", "torch.utils.cpp_extension", "torch.overrides"],
    },
    {
        "id": "quant-deploy",
        "title": "Quantization & deployment",
        "purpose": "Quantization, ONNX export, mobile optimization.",
        "modules": ["torch.quantization", "torch.onnx", "torch.utils.mobile_optimizer"],
    },
    {
        "id": "data",
        "title": "Data pipeline",
        "purpose": "Datasets, dataloaders, and dlpack interchange.",
        "modules": ["torch.utils.data", "torch.utils.dlpack"],
    },
    {
        "id": "profiling",
        "title": "Profiling & observability",
        "purpose": "Profiler, benchmark, FLOP counting, module tracking, monitor, logging.",
        "modules": [
            "torch.profiler", "torch.utils.benchmark", "torch.utils.flop_counter",
            "torch.utils.module_tracker", "torch.monitor",
        ],
    },
    {
        "id": "checkpoint-serial",
        "title": "Checkpointing & serialization",
        "purpose": "Activation checkpointing, serialization, hub, model zoo.",
        "modules": ["torch.utils.checkpoint", "torch.hub", "torch.utils.model_zoo"],
    },
    {
        "id": "repro-env",
        "title": "Reproducibility & environment",
        "purpose": "Determinism, randomness, config, future flags, environment variables.",
        "modules": ["torch.utils.deterministic", "torch.__config__", "torch.__future__"],
    },
    {
        "id": "distributions",
        "title": "Distributions & probabilistic",
        "purpose": "Probability distributions and reparameterized sampling.",
        "modules": ["torch.distributions"],
    },
    {
        "id": "utility",
        "title": "Utility",
        "purpose": "Futures, testing helpers, Size/Storage, type info.",
        "modules": ["torch.futures", "torch.testing", "torch.Size", "torch.Storage"],
    },
    # --- C++ / native layer clusters (17-22) ---
    {
        "id": "libtorch-core",
        "title": "LibTorch core",
        "purpose": "at::Tensor/TensorOptions/Scalar, torch::Tensor wrapper, c10 TensorImpl/Storage/Device.",
        "modules": ["at::", "torch::", "c10::"],
    },
    {
        "id": "aten-registry",
        "title": "ATen op registry",
        "purpose": "native_functions.yaml ops: schema, dispatch, structured/composite, autograd formulas.",
        "modules": ["aten::"],
    },
    {
        "id": "dispatcher",
        "title": "Dispatcher",
        "purpose": "c10::Dispatcher, DispatchKey(Set), TORCH_LIBRARY(_IMPL/_FRAGMENT), key semantics.",
        "modules": ["c10::Dispatcher", "DispatchKey"],
    },
    {
        "id": "cpp-autograd",
        "title": "C++ autograd",
        "purpose": "torch::autograd::Function/Variable, AutogradMeta, custom Node, saved-variable mechanics.",
        "modules": ["torch::autograd"],
    },
    {
        "id": "cuda-cpp",
        "title": "CUDA C++ surface",
        "purpose": "CUDAStream/Event, current stream, caching allocator, AT_DISPATCH macros, TORCH_CHECK.",
        "modules": ["at::cuda", "c10::cuda"],
    },
    {
        "id": "native-runtime",
        "title": "Native runtime & deployment",
        "purpose": "jit::Module, nativert load, AOTInductor C++ ABI, libtorch_stable_abi, inductor runtime.",
        "modules": ["torch::jit", "torch::inductor"],
    },
]


def build_manifest() -> dict[str, Any]:
    """Return the manifest payload (design doc §5.1): version + clusters."""
    return {
        "version": VERSION,
        "clusters": [
            {
                "id": c["id"],
                "title": c["title"],
                "purpose": c["purpose"],
                "modules": c["modules"],
            }
            for c in CLUSTERS
        ],
    }


def module_to_cluster() -> dict[str, str]:
    """Map each module fqn -> cluster id (used by ingestion for tagging/manifest)."""
    out: dict[str, str] = {}
    for c in CLUSTERS:
        for m in c["modules"]:
            out[m] = c["id"]
    return out
