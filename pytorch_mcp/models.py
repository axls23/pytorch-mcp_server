"""
Pydantic models for input/output validation in the PyTorch MCP server.

These models provide type-safe interfaces for all MCP tools and ensure
proper validation of tensor specifications and operations.
"""

from typing import Any, Optional, Union
from pydantic import BaseModel, Field, field_validator
from enum import Enum


# ============================================================================
# Enums for common PyTorch types
# ============================================================================

class DType(str, Enum):
    """Supported tensor data types."""
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    INT8 = "int8"
    INT16 = "int16"
    INT32 = "int32"
    INT64 = "int64"
    UINT8 = "uint8"
    BOOL = "bool"


class Device(str, Enum):
    """Supported device types."""
    CPU = "cpu"
    CUDA = "cuda"


class PaddingMode(str, Enum):
    """Padding modes for convolution operations."""
    ZEROS = "zeros"
    REFLECT = "reflect"
    REPLICATE = "replicate"
    CIRCULAR = "circular"


class Reduction(str, Enum):
    """Reduction modes for loss functions."""
    NONE = "none"
    MEAN = "mean"
    SUM = "sum"


# ============================================================================
# Base Models
# ============================================================================

class TensorSpec(BaseModel):
    """Specification for a tensor in JSON-serializable format."""
    data: list = Field(..., description="Nested list representing tensor data")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type of tensor elements")
    device: Optional[Device] = Field(default=Device.CPU, description="Device to place tensor on")

    @field_validator('data')
    @classmethod
    def validate_data(cls, v):
        if not isinstance(v, list):
            raise ValueError("Data must be a list")
        return v


class ShapeSpec(BaseModel):
    """Specification for tensor shape."""
    dimensions: list[int] = Field(..., description="List of dimension sizes")


class TensorResult(BaseModel):
    """Result containing a tensor in JSON-serializable format."""
    success: bool = Field(..., description="Whether the operation succeeded")
    data: Optional[list] = Field(default=None, description="Nested list representing tensor data")
    shape: Optional[list[int]] = Field(default=None, description="Shape of the resulting tensor")
    dtype: Optional[str] = Field(default=None, description="Data type of the tensor")
    device: Optional[str] = Field(default=None, description="Device the tensor is on")
    error: Optional[str] = Field(default=None, description="Error message if operation failed")


class MultiTensorResult(BaseModel):
    """Result containing multiple tensors."""
    success: bool = Field(..., description="Whether the operation succeeded")
    tensors: list[dict] = Field(default_factory=list, description="List of tensor results")
    error: Optional[str] = Field(default=None, description="Error message if operation failed")


# ============================================================================
# Tensor Creation Models
# ============================================================================

class ZerosInput(BaseModel):
    """Input for creating a zeros tensor."""
    shape: list[int] = Field(..., description="Shape of the tensor to create")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")


class OnesInput(BaseModel):
    """Input for creating an ones tensor."""
    shape: list[int] = Field(..., description="Shape of the tensor to create")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")


class RandInput(BaseModel):
    """Input for creating a random uniform tensor."""
    shape: list[int] = Field(..., description="Shape of the tensor to create")
    low: Optional[float] = Field(default=0.0, description="Lower bound of uniform distribution")
    high: Optional[float] = Field(default=1.0, description="Upper bound of uniform distribution")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class RandnInput(BaseModel):
    """Input for creating a random normal tensor."""
    shape: list[int] = Field(..., description="Shape of the tensor to create")
    mean: Optional[float] = Field(default=0.0, description="Mean of normal distribution")
    std: Optional[float] = Field(default=1.0, description="Standard deviation of normal distribution")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class TensorInput(BaseModel):
    """Input for creating a tensor from data."""
    data: list = Field(..., description="Nested list or flat list of data")
    dtype: Optional[DType] = Field(default=None, description="Data type (None for auto-detect)")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")


class EmptyInput(BaseModel):
    """Input for creating an uninitialized tensor."""
    shape: list[int] = Field(..., description="Shape of the tensor to create")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")


class ArangeInput(BaseModel):
    """Input for creating a range tensor."""
    start: float = Field(..., description="Start of range")
    end: Optional[float] = Field(default=None, description="End of range (if start=0, this is the end)")
    step: Optional[float] = Field(default=1, description="Step size")
    dtype: Optional[DType] = Field(default=None, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")


class LinspaceInput(BaseModel):
    """Input for creating a linearly spaced tensor."""
    start: float = Field(..., description="Start value")
    end: float = Field(..., description="End value")
    steps: int = Field(..., description="Number of steps")
    dtype: Optional[DType] = Field(default=DType.FLOAT32, description="Data type")
    device: Optional[Device] = Field(default=Device.CPU, description="Device")
    requires_grad: Optional[bool] = Field(default=False, description="If gradients need to be computed")


# ============================================================================
# Tensor Manipulation Models
# ============================================================================

class ReshapeInput(BaseModel):
    """Input for reshaping a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    new_shape: list[int] = Field(..., description="New shape for the tensor")


class ViewInput(BaseModel):
    """Input for viewing a tensor with different shape."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    new_shape: list[int] = Field(..., description="New shape for the view")


class TransposeInput(BaseModel):
    """Input for transposing a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    dim0: int = Field(..., description="First dimension to transpose")
    dim1: int = Field(..., description="Second dimension to transpose")


class PermuteInput(BaseModel):
    """Input for permuting tensor dimensions."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    dims: list[int] = Field(..., description="New order of dimensions")


class SqueezeInput(BaseModel):
    """Input for squeezing a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    dim: Optional[int] = Field(default=None, description="Dimension to squeeze (None for all)")


class UnsqueezeInput(BaseModel):
    """Input for unsqueezing a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    dim: int = Field(..., description="Dimension to insert")


class FlattenInput(BaseModel):
    """Input for flattening a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    start_dim: Optional[int] = Field(default=0, description="Start dimension for flattening")
    end_dim: Optional[int] = Field(default=-1, description="End dimension for flattening")


class SplitInput(BaseModel):
    """Input for splitting a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    split_size_or_sections: Union[int, list[int]] = Field(..., description="Size of each split or list of split sizes")
    dim: Optional[int] = Field(default=0, description="Dimension along which to split")


class ChunkInput(BaseModel):
    """Input for chunking a tensor."""
    tensor_data: list = Field(..., description="Nested list representing tensor data")
    chunks: int = Field(..., description="Number of chunks to return")
    dim: Optional[int] = Field(default=0, description="Dimension along which to split")


class CatInput(BaseModel):
    """Input for concatenating tensors."""
    tensors_data: list[list] = Field(..., description="List of nested lists representing tensors")
    dim: Optional[int] = Field(default=0, description="Dimension along which to concatenate")


class StackInput(BaseModel):
    """Input for stacking tensors."""
    tensors_data: list[list] = Field(..., description="List of nested lists representing tensors")
    dim: Optional[int] = Field(default=0, description="Dimension along which to stack")


# ============================================================================
# Mathematical Operation Models
# ============================================================================

class BinaryOpInput(BaseModel):
    """Input for binary operations on two tensors."""
    tensor_a: list = Field(..., description="First tensor data")
    tensor_b: list = Field(..., description="Second tensor data")


class ScalarOpInput(BaseModel):
    """Input for operations between a tensor and a scalar."""
    tensor_data: list = Field(..., description="Tensor data")
    scalar: float = Field(..., description="Scalar value")


class MatmulInput(BaseModel):
    """Input for matrix multiplication."""
    tensor_a: list = Field(..., description="First matrix data")
    tensor_b: list = Field(..., description="Second matrix data")


class PowInput(BaseModel):
    """Input for power operation."""
    tensor_data: list = Field(..., description="Tensor data")
    exponent: Union[float, list] = Field(..., description="Exponent value or tensor")


class ClampInput(BaseModel):
    """Input for clamping a tensor."""
    tensor_data: list = Field(..., description="Tensor data")
    min_val: Optional[float] = Field(default=None, description="Minimum value")
    max_val: Optional[float] = Field(default=None, description="Maximum value")


# ============================================================================
# Reduction Operation Models
# ============================================================================

class ReductionInput(BaseModel):
    """Input for reduction operations."""
    tensor_data: list = Field(..., description="Tensor data")
    dim: Optional[Union[int, list[int]]] = Field(default=None, description="Dimension(s) to reduce")
    keepdim: Optional[bool] = Field(default=False, description="Keep reduced dimensions")


class ArgMaxMinInput(BaseModel):
    """Input for argmax/argmin operations."""
    tensor_data: list = Field(..., description="Tensor data")
    dim: Optional[int] = Field(default=None, description="Dimension to find argmax/argmin along")
    keepdim: Optional[bool] = Field(default=False, description="Keep reduced dimensions")


# ============================================================================
# Indexing Models
# ============================================================================

class IndexSelectInput(BaseModel):
    """Input for index_select operation."""
    tensor_data: list = Field(..., description="Tensor data")
    dim: int = Field(..., description="Dimension to select from")
    indices: list[int] = Field(..., description="Indices to select")


class MaskedSelectInput(BaseModel):
    """Input for masked_select operation."""
    tensor_data: list = Field(..., description="Tensor data")
    mask: list = Field(..., description="Boolean mask tensor")


class IndexAddInput(BaseModel):
    """Input for index_add operation."""
    tensor_data: list = Field(..., description="Tensor to modify")
    dim: int = Field(..., description="Dimension along which to add")
    indices: list[int] = Field(..., description="Indices where to add")
    source: list = Field(..., description="Source tensor to add from")


# ============================================================================
# Neural Network Layer Models
# ============================================================================

class LinearInput(BaseModel):
    """Input for Linear layer."""
    input_data: list = Field(..., description="Input tensor data")
    weight: list = Field(..., description="Weight matrix")
    bias: Optional[list] = Field(default=None, description="Bias vector")


class Conv2dInput(BaseModel):
    """Input for Conv2d layer."""
    input_data: list = Field(..., description="Input tensor (N, C, H, W)")
    weight: list = Field(..., description="Weight tensor")
    bias: Optional[list] = Field(default=None, description="Bias vector")
    stride: Optional[list[int]] = Field(default=[1, 1], description="Stride of convolution")
    padding: Optional[Union[int, list[int]]] = Field(default=0, description="Padding added to all sides")
    dilation: Optional[list[int]] = Field(default=[1, 1], description="Spacing between kernel elements")
    groups: Optional[int] = Field(default=1, description="Number of groups")


class BatchNormInput(BaseModel):
    """Input for BatchNorm layer."""
    input_data: list = Field(..., description="Input tensor")
    weight: Optional[list] = Field(default=None, description="Scale parameter (gamma)")
    bias: Optional[list] = Field(default=None, description="Shift parameter (beta)")
    running_mean: Optional[list] = Field(default=None, description="Running mean")
    running_var: Optional[list] = Field(default=None, description="Running variance")
    training: Optional[bool] = Field(default=False, description="Whether in training mode")
    momentum: Optional[float] = Field(default=0.1, description="Momentum for running stats")
    eps: Optional[float] = Field(default=1e-5, description="Epsilon for numerical stability")


class DropoutInput(BaseModel):
    """Input for Dropout layer."""
    input_data: list = Field(..., description="Input tensor")
    p: Optional[float] = Field(default=0.5, description="Probability of element being zeroed")
    training: Optional[bool] = Field(default=True, description="Whether in training mode")
    inplace: Optional[bool] = Field(default=False, description="Do operation in-place")


class ReLUInput(BaseModel):
    """Input for ReLU activation."""
    input_data: list = Field(..., description="Input tensor")
    inplace: Optional[bool] = Field(default=False, description="Do operation in-place")


class SoftmaxInput(BaseModel):
    """Input for Softmax activation."""
    input_data: list = Field(..., description="Input tensor")
    dim: int = Field(..., description="Dimension along which softmax is computed")


class SigmoidInput(BaseModel):
    """Input for Sigmoid activation."""
    input_data: list = Field(..., description="Input tensor")


class TanhInput(BaseModel):
    """Input for Tanh activation."""
    input_data: list = Field(..., description="Input tensor")


class LeakyReLUInput(BaseModel):
    """Input for LeakyReLU activation."""
    input_data: list = Field(..., description="Input tensor")
    negative_slope: Optional[float] = Field(default=0.01, description="Slope for negative values")


class GELUInput(BaseModel):
    """Input for GELU activation."""
    input_data: list = Field(..., description="Input tensor")


# ============================================================================
# Loss Function Models
# ============================================================================

class MSELossInput(BaseModel):
    """Input for MSELoss."""
    prediction: list = Field(..., description="Predicted values")
    target: list = Field(..., description="Target values")
    reduction: Optional[Reduction] = Field(default=Reduction.MEAN, description="Reduction method")


class CrossEntropyLossInput(BaseModel):
    """Input for CrossEntropyLoss."""
    prediction: list = Field(..., description="Predicted logits (N, C)")
    target: list = Field(..., description="Target class indices or probabilities")
    weight: Optional[list] = Field(default=None, description="Class weights")
    reduction: Optional[Reduction] = Field(default=Reduction.MEAN, description="Reduction method")
    ignore_index: Optional[int] = Field(default=-100, description="Target value to ignore")


class NLLLossInput(BaseModel):
    """Input for NLLLoss."""
    log_probability: list = Field(..., description="Log probabilities")
    target: list = Field(..., description="Target class indices")
    weight: Optional[list] = Field(default=None, description="Class weights")
    reduction: Optional[Reduction] = Field(default=Reduction.MEAN, description="Reduction method")


class BCELossInput(BaseModel):
    """Input for BCELoss."""
    prediction: list = Field(..., description="Predicted probabilities")
    target: list = Field(..., description="Target values (0 or 1)")
    weight: Optional[list] = Field(default=None, description="Element-wise weights")
    reduction: Optional[Reduction] = Field(default=Reduction.MEAN, description="Reduction method")


# ============================================================================
# Optimization Models
# ============================================================================

class SGDConfig(BaseModel):
    """Configuration for SGD optimizer."""
    lr: float = Field(..., description="Learning rate")
    momentum: Optional[float] = Field(default=0.0, description="Momentum factor")
    dampening: Optional[float] = Field(default=0.0, description="Dampening for momentum")
    weight_decay: Optional[float] = Field(default=0.0, description="Weight decay (L2 penalty)")
    nesterov: Optional[bool] = Field(default=False, description="Enable Nesterov momentum")


class AdamConfig(BaseModel):
    """Configuration for Adam optimizer."""
    lr: Optional[float] = Field(default=0.001, description="Learning rate")
    betas: Optional[tuple[float, float]] = Field(default=(0.9, 0.999), description="Coefficients for computing running averages")
    eps: Optional[float] = Field(default=1e-8, description="Term added to denominator for numerical stability")
    weight_decay: Optional[float] = Field(default=0.0, description="Weight decay (L2 penalty)")
    amsgrad: Optional[bool] = Field(default=False, description="Enable AMSGrad variant")


class AdamWConfig(BaseModel):
    """Configuration for AdamW optimizer."""
    lr: Optional[float] = Field(default=0.001, description="Learning rate")
    betas: Optional[tuple[float, float]] = Field(default=(0.9, 0.999), description="Coefficients for computing running averages")
    eps: Optional[float] = Field(default=1e-8, description="Term added to denominator for numerical stability")
    weight_decay: Optional[float] = Field(default=0.01, description="Weight decay coefficient")
    amsgrad: Optional[bool] = Field(default=False, description="Enable AMSGrad variant")


class RMSpropConfig(BaseModel):
    """Configuration for RMSprop optimizer."""
    lr: Optional[float] = Field(default=0.01, description="Learning rate")
    alpha: Optional[float] = Field(default=0.99, description="Smoothing constant")
    eps: Optional[float] = Field(default=1e-8, description="Term added to denominator for numerical stability")
    weight_decay: Optional[float] = Field(default=0.0, description="Weight decay (L2 penalty)")
    momentum: Optional[float] = Field(default=0.0, description="Momentum factor")
    centered: Optional[bool] = Field(default=False, description="If True, compute centered RMSProp")


# ============================================================================
# Autograd Models
# ============================================================================

class GradientInput(BaseModel):
    """Input for gradient computation."""
    tensor_data: list = Field(..., description="Tensor data")
    requires_grad: Optional[bool] = Field(default=True, description="Enable gradient computation")


class BackwardInput(BaseModel):
    """Input for backward pass."""
    tensor_data: list = Field(..., description="Tensor data (must have grad")
    gradient: Optional[list] = Field(default=None, description="Gradient to backpropagate (None for scalar)")


class GradInfo(BaseModel):
    """Information about gradients."""
    has_grad: bool = Field(..., description="Whether gradient exists")
    grad_data: Optional[list] = Field(default=None, description="Gradient tensor data")
    shape: Optional[list[int]] = Field(default=None, description="Gradient shape")


# ============================================================================
# Utility Models
# ============================================================================

class TensorInfo(BaseModel):
    """Information about a tensor."""
    shape: list[int] = Field(..., description="Tensor shape")
    dtype: str = Field(..., description="Data type")
    device: str = Field(..., description="Device")
    requires_grad: bool = Field(..., description="Whether gradients are tracked")
    num_elements: int = Field(..., description="Number of elements")
    nbytes: int = Field(..., description="Number of bytes")
    is_sparse: bool = Field(..., description="Whether tensor is sparse")
    is_contiguous: bool = Field(..., description="Whether tensor is contiguous")


class ToDeviceInput(BaseModel):
    """Input for moving tensor to device."""
    tensor_data: list = Field(..., description="Tensor data")
    device: Device = Field(..., description="Target device")
    non_blocking: Optional[bool] = Field(default=False, description="Whether to copy asynchronously")


class ToDtypeInput(BaseModel):
    """Input for converting tensor dtype."""
    tensor_data: list = Field(..., description="Tensor data")
    dtype: DType = Field(..., description="Target data type")


class CloneInput(BaseModel):
    """Input for cloning a tensor."""
    tensor_data: list = Field(..., description="Tensor data")


class DetachInput(BaseModel):
    """Input for detaching a tensor from computation graph."""
    tensor_data: list = Field(..., description="Tensor data")


class NormInput(BaseModel):
    """Input for computing tensor norm."""
    tensor_data: list = Field(..., description="Tensor data")
    p: Optional[Union[int, float, str]] = Field(default=2, description="Norm type (int, float, or 'fro', 'nuc')")
    dim: Optional[Union[int, list[int]]] = Field(default=None, description="Dimension(s) to reduce")
    keepdim: Optional[bool] = Field(default=False, description="Keep reduced dimensions")