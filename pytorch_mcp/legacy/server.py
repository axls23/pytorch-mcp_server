"""
PyTorch MCP Server - Main server implementation.

This module provides the FastMCP server instance and all tool implementations
for PyTorch operations.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Union, Any
from fastmcp import FastMCP

from .models import (  # noqa: F401 - legacy imports preserved verbatim
    # Enums
    DType, Device, Reduction,
    # Tensor creation inputs
    ZerosInput, OnesInput, RandInput, RandnInput, TensorInput,
    EmptyInput, ArangeInput, LinspaceInput,
    # Tensor manipulation inputs
    ReshapeInput, ViewInput, TransposeInput, PermuteInput,
    SqueezeInput, UnsqueezeInput, FlattenInput, SplitInput,
    ChunkInput, CatInput, StackInput,
    # Math operation inputs
    BinaryOpInput, ScalarOpInput, MatmulInput, PowInput, ClampInput,
    # Reduction inputs
    ReductionInput, ArgMaxMinInput,
    # Indexing inputs
    IndexSelectInput, MaskedSelectInput, IndexAddInput,
    # Neural network inputs
    LinearInput, Conv2dInput, BatchNormInput, DropoutInput,
    ReLUInput, SoftmaxInput, SigmoidInput, TanhInput, LeakyReLUInput, GELUInput,
    # Loss function inputs
    MSELossInput, CrossEntropyLossInput, NLLLossInput, BCELossInput,
    # Autograd inputs
    GradientInput, BackwardInput,
    # Utility inputs
    ToDeviceInput, ToDtypeInput, CloneInput, DetachInput, NormInput,
    # Results
    TensorResult, MultiTensorResult, TensorInfo,
)


# Type mapping from enum to torch dtype
DTYPE_MAP = {
    DType.FLOAT32: torch.float32,
    DType.FLOAT64: torch.float64,
    DType.FLOAT16: torch.float16,
    DType.BFLOAT16: torch.bfloat16,
    DType.INT8: torch.int8,
    DType.INT16: torch.int16,
    DType.INT32: torch.int32,
    DType.INT64: torch.int64,
    DType.UINT8: torch.uint8,
    DType.BOOL: torch.bool,
}

# Device mapping
DEVICE_MAP = {
    Device.CPU: "cpu",
    Device.CUDA: "cuda",
}


def _get_dtype(dtype: Optional[DType]) -> Optional[torch.dtype]:
    """Convert DType enum to torch dtype."""
    if dtype is None:
        return None
    return DTYPE_MAP.get(dtype)


def _get_device(device: Optional[Device]) -> str:
    """Convert Device enum to string."""
    if device is None:
        return "cpu"
    return DEVICE_MAP.get(device, "cpu")


def _tensor_to_list(t: torch.Tensor) -> list:
    """Convert a tensor to a nested list."""
    return t.detach().cpu().tolist()


def _create_tensor_result(tensor: torch.Tensor, success: bool = True, error: Optional[str] = None) -> TensorResult:
    """Create a TensorResult from a tensor."""
    if error:
        return TensorResult(success=False, error=error)
    return TensorResult(
        success=True,
        data=_tensor_to_list(tensor),
        shape=list(tensor.shape),
        dtype=str(tensor.dtype).replace("torch.", ""),
        device=str(tensor.device),
    )


# ============================================================================
# FastMCP Server Instance
# ============================================================================

mcp = FastMCP(
    name="PyTorch MCP Server",
    instructions="A Model Context Protocol server for PyTorch operations. Provides tools for tensor creation, manipulation, mathematical operations, neural network layers, loss functions, and autograd.",
    version="0.1.0",
)


def create_server() -> FastMCP:
    """Factory function to create a new FastMCP server instance."""
    return FastMCP(
        name="PyTorch MCP Server",
        instructions="A Model Context Protocol server for PyTorch operations. Provides tools for tensor creation, manipulation, mathematical operations, neural network layers, loss functions, and autograd.",
        version="0.1.0",
    )


# ============================================================================
# Tensor Creation Tools
# ============================================================================

@mcp.tool()
def zeros(input_data: ZerosInput) -> TensorResult:
    """Create a tensor filled with zeros.

    Args:
        input_data: Shape, dtype, device, and requires_grad settings.

    Returns:
        Tensor filled with zeros of the specified shape.
    """
    try:
        if input_data.seed is not None:
            torch.manual_seed(input_data.seed)
        tensor = torch.zeros(
            input_data.shape,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
            requires_grad=input_data.requires_grad,
        )
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def ones(input_data: OnesInput) -> TensorResult:
    """Create a tensor filled with ones.

    Args:
        input_data: Shape, dtype, device, and requires_grad settings.

    Returns:
        Tensor filled with ones of the specified shape.
    """
    try:
        tensor = torch.ones(
            input_data.shape,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
            requires_grad=input_data.requires_grad,
        )
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def rand(input_data: RandInput) -> TensorResult:
    """Create a tensor with random values from uniform distribution.

    Args:
        input_data: Shape, bounds, dtype, device, and seed settings.

    Returns:
        Tensor with random uniform values.
    """
    try:
        if input_data.seed is not None:
            torch.manual_seed(input_data.seed)
        tensor = torch.rand(
            input_data.shape,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
        )
        tensor = tensor * (input_data.high - input_data.low) + input_data.low
        tensor.requires_grad = input_data.requires_grad
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def randn(input_data: RandnInput) -> TensorResult:
    """Create a tensor with random values from normal distribution.

    Args:
        input_data: Shape, mean, std, dtype, device, and seed settings.

    Returns:
        Tensor with random normal values.
    """
    try:
        if input_data.seed is not None:
            torch.manual_seed(input_data.seed)
        tensor = torch.randn(
            input_data.shape,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
        )
        tensor = tensor * input_data.std + input_data.mean
        tensor.requires_grad = input_data.requires_grad
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def tensor(input_data: TensorInput) -> TensorResult:
    """Create a tensor from data.

    Args:
        input_data: Data, dtype, device, and requires_grad settings.

    Returns:
        Tensor created from the provided data.
    """
    try:
        tensor = torch.tensor(
            input_data.data,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
            requires_grad=input_data.requires_grad,
        )
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def empty(input_data: EmptyInput) -> TensorResult:
    """Create an uninitialized tensor.

    Args:
        input_data: Shape, dtype, device, and requires_grad settings.

    Returns:
        Uninitialized tensor of the specified shape.
    """
    try:
        tensor = torch.empty(
            input_data.shape,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
            requires_grad=input_data.requires_grad,
        )
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def arange(input_data: ArangeInput) -> TensorResult:
    """Create a tensor with values from start to end with given step.

    Args:
        input_data: Start, end, step, dtype, device settings.

    Returns:
        1D tensor with evenly spaced values.
    """
    try:
        end = input_data.end if input_data.end is not None else input_data.start
        start = input_data.start if input_data.end is not None else 0

        tensor = torch.arange(
            start,
            end,
            input_data.step,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
        )
        tensor.requires_grad = input_data.requires_grad
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def linspace(input_data: LinspaceInput) -> TensorResult:
    """Create a tensor with linearly spaced values.

    Args:
        input_data: Start, end, steps, dtype, device settings.

    Returns:
        1D tensor with linearly spaced values.
    """
    try:
        tensor = torch.linspace(
            input_data.start,
            input_data.end,
            input_data.steps,
            dtype=_get_dtype(input_data.dtype),
            device=_get_device(input_data.device),
        )
        tensor.requires_grad = input_data.requires_grad
        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Tensor Manipulation Tools
# ============================================================================

@mcp.tool()
def reshape(input_data: ReshapeInput) -> TensorResult:
    """Reshape a tensor to a new shape.

    Args:
        input_data: Tensor data and new shape.

    Returns:
        Reshaped tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.reshape(input_data.new_shape)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def view(input_data: ViewInput) -> TensorResult:
    """View a tensor with a different shape.

    Args:
        input_data: Tensor data and new shape.

    Returns:
        Tensor with new view.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.view(input_data.new_shape)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def transpose(input_data: TransposeInput) -> TensorResult:
    """Transpose two dimensions of a tensor.

    Args:
        input_data: Tensor data and dimensions to transpose.

    Returns:
        Transposed tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.transpose(input_data.dim0, input_data.dim1)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def permute(input_data: PermuteInput) -> TensorResult:
    """Permute the dimensions of a tensor.

    Args:
        input_data: Tensor data and new dimension order.

    Returns:
        Tensor with permuted dimensions.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.permute(input_data.dims)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def squeeze(input_data: SqueezeInput) -> TensorResult:
    """Remove dimensions of size 1 from a tensor.

    Args:
        input_data: Tensor data and optional dimension to squeeze.

    Returns:
        Squeezed tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        if input_data.dim is not None:
            result = tensor.squeeze(input_data.dim)
        else:
            result = tensor.squeeze()
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def unsqueeze(input_data: UnsqueezeInput) -> TensorResult:
    """Add a dimension of size 1 to a tensor.

    Args:
        input_data: Tensor data and dimension to insert.

    Returns:
        Tensor with new dimension.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.unsqueeze(input_data.dim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def flatten(input_data: FlattenInput) -> TensorResult:
    """Flatten a tensor.

    Args:
        input_data: Tensor data and start/end dimensions.

    Returns:
        Flattened tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.flatten(input_data.start_dim, input_data.end_dim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def split(input_data: SplitInput) -> MultiTensorResult:
    """Split a tensor into chunks.

    Args:
        input_data: Tensor data and split size or sections.

    Returns:
        List of tensor chunks.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        results = tensor.split(input_data.split_size_or_sections, dim=input_data.dim)
        return MultiTensorResult(
            success=True,
            tensors=[{"data": _tensor_to_list(r), "shape": list(r.shape)} for r in results],
        )
    except Exception as e:
        return MultiTensorResult(success=False, error=str(e))


@mcp.tool()
def chunk(input_data: ChunkInput) -> MultiTensorResult:
    """Split a tensor into a specific number of chunks.

    Args:
        input_data: Tensor data and number of chunks.

    Returns:
        List of tensor chunks.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        results = tensor.chunk(input_data.chunks, dim=input_data.dim)
        return MultiTensorResult(
            success=True,
            tensors=[{"data": _tensor_to_list(r), "shape": list(r.shape)} for r in results],
        )
    except Exception as e:
        return MultiTensorResult(success=False, error=str(e))


@mcp.tool()
def cat(input_data: CatInput) -> TensorResult:
    """Concatenate tensors along a dimension.

    Args:
        input_data: List of tensor data and dimension.

    Returns:
        Concatenated tensor.
    """
    try:
        tensors = [torch.tensor(t) for t in input_data.tensors_data]
        result = torch.cat(tensors, dim=input_data.dim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def stack(input_data: StackInput) -> TensorResult:
    """Stack tensors along a new dimension.

    Args:
        input_data: List of tensor data and dimension.

    Returns:
        Stacked tensor.
    """
    try:
        tensors = [torch.tensor(t) for t in input_data.tensors_data]
        result = torch.stack(tensors, dim=input_data.dim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Mathematical Operation Tools
# ============================================================================

@mcp.tool()
def add(input_data: BinaryOpInput) -> TensorResult:
    """Add two tensors element-wise.

    Args:
        input_data: Two tensor data arrays.

    Returns:
        Element-wise sum tensor.
    """
    try:
        a = torch.tensor(input_data.tensor_a)
        b = torch.tensor(input_data.tensor_b)
        result = a + b
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def sub(input_data: BinaryOpInput) -> TensorResult:
    """Subtract two tensors element-wise.

    Args:
        input_data: Two tensor data arrays.

    Returns:
        Element-wise difference tensor.
    """
    try:
        a = torch.tensor(input_data.tensor_a)
        b = torch.tensor(input_data.tensor_b)
        result = a - b
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def mul(input_data: BinaryOpInput) -> TensorResult:
    """Multiply two tensors element-wise.

    Args:
        input_data: Two tensor data arrays.

    Returns:
        Element-wise product tensor.
    """
    try:
        a = torch.tensor(input_data.tensor_a)
        b = torch.tensor(input_data.tensor_b)
        result = a * b
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def div(input_data: BinaryOpInput) -> TensorResult:
    """Divide two tensors element-wise.

    Args:
        input_data: Two tensor data arrays.

    Returns:
        Element-wise quotient tensor.
    """
    try:
        a = torch.tensor(input_data.tensor_a)
        b = torch.tensor(input_data.tensor_b)
        result = a / b
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def matmul(input_data: MatmulInput) -> TensorResult:
    """Matrix multiply two tensors.

    Args:
        input_data: Two matrix data arrays.

    Returns:
        Matrix product tensor.
    """
    try:
        a = torch.tensor(input_data.tensor_a)
        b = torch.tensor(input_data.tensor_b)
        result = torch.matmul(a, b)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def pow(input_data: PowInput) -> TensorResult:
    """Raise tensor to a power.

    Args:
        input_data: Tensor data and exponent.

    Returns:
        Tensor raised to the power.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        if isinstance(input_data.exponent, list):
            exponent = torch.tensor(input_data.exponent)
            result = tensor ** exponent
        else:
            result = tensor ** input_data.exponent
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def clamp(input_data: ClampInput) -> TensorResult:
    """Clamp tensor values between min and max.

    Args:
        input_data: Tensor data and min/max bounds.

    Returns:
        Clamped tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = torch.clamp(tensor, min=input_data.min_val, max=input_data.max_val)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Reduction Operation Tools
# ============================================================================

@mcp.tool()
def sum(input_data: ReductionInput) -> TensorResult:
    """Sum tensor elements.

    Args:
        input_data: Tensor data and reduction settings.

    Returns:
        Sum of tensor elements.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.sum(dim=input_data.dim, keepdim=input_data.keepdim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def mean(input_data: ReductionInput) -> TensorResult:
    """Compute mean of tensor elements.

    Args:
        input_data: Tensor data and reduction settings.

    Returns:
        Mean of tensor elements.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.mean(dim=input_data.dim, keepdim=input_data.keepdim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def max(input_data: ReductionInput) -> TensorResult:
    """Find maximum of tensor elements.

    Args:
        input_data: Tensor data and reduction settings.

    Returns:
        Maximum values.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.max(dim=input_data.dim, keepdim=input_data.keepdim)
        if isinstance(result, torch.return_types.max):
            result = result.values
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def min(input_data: ReductionInput) -> TensorResult:
    """Find minimum of tensor elements.

    Args:
        input_data: Tensor data and reduction settings.

    Returns:
        Minimum values.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.min(dim=input_data.dim, keepdim=input_data.keepdim)
        if isinstance(result, torch.return_types.min):
            result = result.values
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def argmax(input_data: ArgMaxMinInput) -> TensorResult:
    """Find indices of maximum values.

    Args:
        input_data: Tensor data and dimension settings.

    Returns:
        Indices of maximum values.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.argmax(dim=input_data.dim, keepdim=input_data.keepdim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def argmin(input_data: ArgMaxMinInput) -> TensorResult:
    """Find indices of minimum values.

    Args:
        input_data: Tensor data and dimension settings.

    Returns:
        Indices of minimum values.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.argmin(dim=input_data.dim, keepdim=input_data.keepdim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Indexing Tools
# ============================================================================

@mcp.tool()
def index_select(input_data: IndexSelectInput) -> TensorResult:
    """Select elements along a dimension using indices.

    Args:
        input_data: Tensor data, dimension, and indices.

    Returns:
        Selected tensor elements.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        indices = torch.tensor(input_data.indices, dtype=torch.long)
        result = tensor.index_select(input_data.dim, indices)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def masked_select(input_data: MaskedSelectInput) -> TensorResult:
    """Select elements using a boolean mask.

    Args:
        input_data: Tensor data and boolean mask.

    Returns:
        Selected tensor elements.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        mask = torch.tensor(input_data.mask, dtype=torch.bool)
        result = tensor.masked_select(mask)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def index_add(input_data: IndexAddInput) -> TensorResult:
    """Add values to tensor at specific indices.

    Args:
        input_data: Tensor data, dimension, indices, and source.

    Returns:
        Modified tensor with added values.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        indices = torch.tensor(input_data.indices, dtype=torch.long)
        source = torch.tensor(input_data.source)
        result = tensor.index_add_(input_data.dim, indices, source)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Neural Network Layer Tools
# ============================================================================

@mcp.tool()
def linear(input_data: LinearInput) -> TensorResult:
    """Apply a linear transformation to input data.

    Args:
        input_data: Input data, weight matrix, and optional bias.

    Returns:
        Linearly transformed tensor.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        weight = torch.tensor(input_data.weight, dtype=torch.float32)
        bias = torch.tensor(input_data.bias, dtype=torch.float32) if input_data.bias else None
        result = F.linear(input_tensor, weight, bias)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def conv2d(input_data: Conv2dInput) -> TensorResult:
    """Apply 2D convolution to input data.

    Args:
        input_data: Input tensor, weight, bias, and convolution parameters.

    Returns:
        Convolved tensor.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        weight = torch.tensor(input_data.weight, dtype=torch.float32)
        bias = torch.tensor(input_data.bias, dtype=torch.float32) if input_data.bias else None

        padding = input_data.padding
        if isinstance(padding, int):
            padding = (padding, padding)
        elif isinstance(padding, list):
            padding = tuple(padding)

        result = F.conv2d(
            input_tensor, weight, bias,
            stride=tuple(input_data.stride) if input_data.stride else 1,
            padding=padding if padding else 0,
            dilation=tuple(input_data.dilation) if input_data.dilation else 1,
            groups=input_data.groups,
        )
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def batch_norm(input_data: BatchNormInput) -> TensorResult:
    """Apply batch normalization to input data.

    Args:
        input_data: Input tensor and normalization parameters.

    Returns:
        Normalized tensor.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        weight = torch.tensor(input_data.weight, dtype=torch.float32) if input_data.weight else None
        bias = torch.tensor(input_data.bias, dtype=torch.float32) if input_data.bias else None
        running_mean = torch.tensor(input_data.running_mean, dtype=torch.float32) if input_data.running_mean else None
        running_var = torch.tensor(input_data.running_var, dtype=torch.float32) if input_data.running_var else None

        result = F.batch_norm(
            input_tensor, running_mean, running_var, weight, bias,
            training=input_data.training, momentum=input_data.momentum, eps=input_data.eps,
        )
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def dropout(input_data: DropoutInput) -> TensorResult:
    """Apply dropout to input data.

    Args:
        input_data: Input tensor and dropout probability.

    Returns:
        Tensor with dropout applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = F.dropout(input_tensor, p=input_data.p, training=input_data.training, inplace=input_data.inplace)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def relu(input_data: ReLUInput) -> TensorResult:
    """Apply ReLU activation to input data.

    Args:
        input_data: Input tensor.

    Returns:
        Tensor with ReLU applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = F.relu(input_tensor, inplace=input_data.inplace)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def softmax(input_data: SoftmaxInput) -> TensorResult:
    """Apply softmax activation to input data.

    Args:
        input_data: Input tensor and dimension.

    Returns:
        Tensor with softmax applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = F.softmax(input_tensor, dim=input_data.dim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def sigmoid(input_data: SigmoidInput) -> TensorResult:
    """Apply sigmoid activation to input data.

    Args:
        input_data: Input tensor.

    Returns:
        Tensor with sigmoid applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = torch.sigmoid(input_tensor)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def tanh(input_data: TanhInput) -> TensorResult:
    """Apply tanh activation to input data.

    Args:
        input_data: Input tensor.

    Returns:
        Tensor with tanh applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = torch.tanh(input_tensor)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def leaky_relu(input_data: LeakyReLUInput) -> TensorResult:
    """Apply LeakyReLU activation to input data.

    Args:
        input_data: Input tensor and negative slope.

    Returns:
        Tensor with LeakyReLU applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = F.leaky_relu(input_tensor, negative_slope=input_data.negative_slope)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def gelu(input_data: GELUInput) -> TensorResult:
    """Apply GELU activation to input data.

    Args:
        input_data: Input tensor.

    Returns:
        Tensor with GELU applied.
    """
    try:
        input_tensor = torch.tensor(input_data.input_data, dtype=torch.float32)
        result = F.gelu(input_tensor)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Loss Function Tools
# ============================================================================

@mcp.tool()
def mse_loss(input_data: MSELossInput) -> TensorResult:
    """Compute mean squared error loss.

    Args:
        input_data: Predictions, targets, and reduction method.

    Returns:
        MSE loss tensor.
    """
    try:
        prediction = torch.tensor(input_data.prediction, dtype=torch.float32)
        target = torch.tensor(input_data.target, dtype=torch.float32)
        result = F.mse_loss(prediction, target, reduction=input_data.reduction.value)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def cross_entropy_loss(input_data: CrossEntropyLossInput) -> TensorResult:
    """Compute cross entropy loss.

    Args:
        input_data: Predictions, targets, and loss parameters.

    Returns:
        Cross entropy loss tensor.
    """
    try:
        prediction = torch.tensor(input_data.prediction, dtype=torch.float32)
        target = torch.tensor(input_data.target, dtype=torch.long)
        weight = torch.tensor(input_data.weight, dtype=torch.float32) if input_data.weight else None

        result = F.cross_entropy(
            prediction, target, weight=weight,
            reduction=input_data.reduction.value, ignore_index=input_data.ignore_index,
        )
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def nll_loss(input_data: NLLLossInput) -> TensorResult:
    """Compute negative log likelihood loss.

    Args:
        input_data: Log probabilities, targets, and parameters.

    Returns:
        NLL loss tensor.
    """
    try:
        log_probability = torch.tensor(input_data.log_probability, dtype=torch.float32)
        target = torch.tensor(input_data.target, dtype=torch.long)
        weight = torch.tensor(input_data.weight, dtype=torch.float32) if input_data.weight else None

        result = F.nll_loss(
            log_probability, target, weight=weight,
            reduction=input_data.reduction.value,
        )
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def bce_loss(input_data: BCELossInput) -> TensorResult:
    """Compute binary cross entropy loss.

    Args:
        input_data: Predictions, targets, and parameters.

    Returns:
        BCE loss tensor.
    """
    try:
        prediction = torch.tensor(input_data.prediction, dtype=torch.float32)
        target = torch.tensor(input_data.target, dtype=torch.float32)
        weight = torch.tensor(input_data.weight, dtype=torch.float32) if input_data.weight else None

        result = F.binary_cross_entropy(
            prediction, target, weight=weight,
            reduction=input_data.reduction.value,
        )
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Autograd Tools
# ============================================================================

@mcp.tool()
def backward(input_data: BackwardInput) -> TensorResult:
    """Compute gradients via backpropagation.

    Args:
        input_data: Tensor data (must have grad enabled) and optional gradient.

    Returns:
        Original tensor with computed gradients.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data, dtype=torch.float32, requires_grad=True)

        # Forward pass - just use the tensor itself for scalar backward
        if input_data.gradient is not None:
            grad = torch.tensor(input_data.gradient, dtype=torch.float32)
            tensor.backward(grad)
        else:
            # For scalar backward, tensor must be scalar
            if tensor.numel() != 1:
                tensor = tensor.sum()
            tensor.backward()

        return _create_tensor_result(tensor)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def get_grad(input_data: GradientInput) -> TensorResult:
    """Get gradient information for a tensor.

    Args:
        input_data: Tensor data to get gradient from.

    Returns:
        Gradient tensor data if available.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data, dtype=torch.float32, requires_grad=input_data.requires_grad)

        if tensor.grad is not None:
            return _create_tensor_result(tensor.grad)
        else:
            return TensorResult(
                success=True,
                data=None,
                shape=list(tensor.shape),
                dtype=str(tensor.dtype).replace("torch.", ""),
                device=str(tensor.device),
                error="No gradient computed yet. Call backward() first.",
            )
    except Exception as e:
        return TensorResult(success=False, error=str(e))


# ============================================================================
# Utility Tools
# ============================================================================

@mcp.tool()
def get_info(tensor_data: list) -> TensorInfo:
    """Get information about a tensor.

    Args:
        tensor_data: Nested list representing tensor data.

    Returns:
        Tensor information including shape, dtype, device, etc.
    """
    try:
        tensor = torch.tensor(tensor_data)
        return TensorInfo(
            shape=list(tensor.shape),
            dtype=str(tensor.dtype).replace("torch.", ""),
            device=str(tensor.device),
            requires_grad=tensor.requires_grad,
            num_elements=tensor.numel(),
            nbytes=tensor.numel() * tensor.element_size(),
            is_sparse=tensor.is_sparse,
            is_contiguous=tensor.is_contiguous(),
        )
    except Exception as e:
        raise ValueError(f"Failed to create tensor from data: {e}")


@mcp.tool()
def to_device(input_data: ToDeviceInput) -> TensorResult:
    """Move tensor to a different device.

    Args:
        input_data: Tensor data and target device.

    Returns:
        Tensor on the target device.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.to(_get_device(input_data.device), non_blocking=input_data.non_blocking)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def to_dtype(input_data: ToDtypeInput) -> TensorResult:
    """Convert tensor to a different dtype.

    Args:
        input_data: Tensor data and target dtype.

    Returns:
        Tensor with the new dtype.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.to(_get_dtype(input_data.dtype))
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def clone(input_data: CloneInput) -> TensorResult:
    """Create a copy of a tensor.

    Args:
        input_data: Tensor data to clone.

    Returns:
        Cloned tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.clone()
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def detach(input_data: DetachInput) -> TensorResult:
    """Detach tensor from computation graph.

    Args:
        input_data: Tensor data to detach.

    Returns:
        Detached tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data)
        result = tensor.detach()
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))


@mcp.tool()
def norm(input_data: NormInput) -> TensorResult:
    """Compute the norm of a tensor.

    Args:
        input_data: Tensor data and norm parameters.

    Returns:
        Norm tensor.
    """
    try:
        tensor = torch.tensor(input_data.tensor_data, dtype=torch.float32)

        # Handle different norm types
        p = input_data.p
        if isinstance(p, str):
            if p == "fro":
                p = "fro"
            elif p == "nuc":
                p = "nuc"

        result = torch.norm(tensor, p=p, dim=input_data.dim, keepdim=input_data.keepdim)
        return _create_tensor_result(result)
    except Exception as e:
        return TensorResult(success=False, error=str(e))