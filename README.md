# PyTorch MCP Server

A Model Context Protocol (MCP) server that exposes PyTorch functionality as callable tools for AI assistants.

## Features

- **Tensor Creation**: `zeros`, `ones`, `rand`, `randn`, `tensor`, `empty`, `arange`, `linspace`
- **Tensor Manipulation**: `reshape`, `view`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `flatten`, `split`, `chunk`, `cat`, `stack`
- **Mathematical Operations**: `add`, `sub`, `mul`, `div`, `matmul`, `pow`, `clamp`
- **Reduction Operations**: `sum`, `mean`, `max`, `min`, `argmax`, `argmin`
- **Indexing**: `index_select`, `masked_select`, `index_add`
- **Neural Network Layers**: `linear`, `conv2d`, `batch_norm`, `dropout`, `relu`, `softmax`, `sigmoid`, `tanh`, `leaky_relu`, `gelu`
- **Loss Functions**: `mse_loss`, `cross_entropy_loss`, `nll_loss`, `bce_loss`
- **Autograd**: `backward`, `get_grad`
- **Utilities**: `get_info`, `to_device`, `to_dtype`, `clone`, `detach`, `norm`

## Installation

```bash
pip install pytorch-mcp
```

Or with uv:

```bash
uv pip install pytorch-mcp
```

## Usage

### Running the Server

```bash
python -m pytorch_mcp
```

Or use it programmatically:

```python
from pytorch_mcp import mcp

# The mcp instance is a FastMCP server
mcp.run()
```

### Integration with Claude Desktop

Add to your Claude Desktop configuration (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "pytorch": {
      "command": "python",
      "args": ["-m", "pytorch_mcp"]
    }
  }
}
```

## Development

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd pytorch-mcp_server

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest
```

### Code Style

This project uses Ruff for linting:

```bash
ruff check .
ruff format .
```

## API Reference

Each tool accepts a Pydantic model as input and returns a `TensorResult` or `MultiTensorResult`. See the `models.py` file for detailed input/output specifications.

### Example Tool Call

```json
{
  "name": "zeros",
  "arguments": {
    "input_data": {
      "shape": [3, 4],
      "dtype": "float32",
      "device": "cpu"
    }
  }
}
```

## License

MIT License