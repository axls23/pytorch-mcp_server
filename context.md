# FastMCP Context & API Reference

## Project Identity
FastMCP is a high-level framework for building Model Context Protocol (MCP) servers in Python. It is designed to be fast, intuitive, and feature-rich, enabling Large Language Models (LLMs) to interact with tools and data through a standardized interface.

## Tech Stack
- **Language**: Python 3.10+
- **Core Library**: `fastmcp` (Official MCP Python SDK compatible)
- **Dependencies**: Pydantic, FastAPI (optional for web-based transports)

---

## API Reference

### 1. The `FastMCP` Class
The main entry point for creating an MCP server.

```python
from fastmcp import FastMCP

mcp = FastMCP(
    name="MyServer",
    instructions="Optional system instructions for the LLM",
    version="1.0.0",
    website_url="https://example.com",
    icons=None,
    auth=None,
    lifespan=None
)
```

#### Running the Server
```python
mcp.run(transport="stdio", port=None)
```
- **Transports**: `stdio` (default), `http`, `sse` (Server-Sent Events).

---

### 2. Decorators

#### `@mcp.tool()`
Registers a Python function as an executable tool for the LLM.

```python
@mcp.tool(
    name="my_tool",
    description="Tool description",
    tags=["utils"],
    meta={"key": "value"},
    task=False  # Set to True for background processing
)
def my_tool(arg1: str, arg2: int) -> str:
    return f"Result: {arg1} - {arg2}"
```

#### `@mcp.resource()`
Provides read-only access to static or dynamic data.

```python
@mcp.resource(
    uri="resource://data/{id}",
    name="My Resource",
    description="Resource description",
    mime_type="text/plain",
    tags=["data"],
    meta=None,
    task=False
)
def get_data(id: str) -> str:
    return f"Data for {id}"
```

#### `@mcp.prompt()`
Defines a template for complex multi-turn or contextual prompts.

```python
@mcp.prompt(
    name="my_prompt",
    title="Prompt Title",
    description="Description of what this prompt does",
    tags=["prompts"],
    meta=None,
    task=False
)
def template(query: str) -> str:
    return f"Synthesize information for: {query}"
```

---

### 3. The `Context` Object (`fastmcp.Context`)
The `Context` object can be injected into any tool, resource, or prompt handler to access server-level functionality.

```python
from fastmcp import Context

@mcp.tool()
async def advanced_tool(query: str, ctx: Context):
    # Logging
    ctx.info(f"Running tool with {query}")
    ctx.debug("Detailed debug info")
    
    # Progress updates
    ctx.report_progress("Processing...", progress=50, total=100)
    
    # Session state
    ctx.set_session_state("last_query", query)
    
    # Resource & Prompt access
    resource_data = ctx.get_resource("resource://config")
    
    # LLM Sampling (Elicit text from the LLM)
    response = await ctx.sampling.create_message(
        messages=[{"role": "user", "content": "Help me with X"}]
    )
    
    # User Elicitation (Ask user for feedback/input)
    user_input = await ctx.elicit("Please confirm action Y")
    
    return f"Processed: {query}"
```

---

### 4. Dependency Injection
FastMCP supports FastAPI-style dependencies.

```python
from fastmcp import Depends, CurrentContext

def get_db():
    return "DB Connection"

@mcp.tool()
def db_tool(db=Depends(get_db), ctx=Depends(CurrentContext)):
    return f"Using {db} in context {ctx.session_id}"
```

---

### 5. Lifecycle Management
Use `@lifespan` for startup and shutdown logic.

```python
@mcp.server.lifespan
async def lifespan(mcp: FastMCP):
    # Startup logic
    print("Server starting...")
    yield
    # Shutdown logic
    print("Server shutting down...")
```

---

## Conventions
- **Naming**: Use snake_case for tool and parameter names to ensure LLM compatibility.
- **Type Hinting**: Always use Pydantic-compatible type hints to auto-generate JSON schemas.
- **Docstrings**: Provide clear docstrings for tools; FastMCP uses them to describe the tool to the LLM.

## Usage Guide
1. **Initialize**: Create a `FastMCP` instance.
2. **Register**: Add tools, resources, and prompts using decorators.
3. **Execute**: Run `mcp.run()` to start the server.
4. **Test**: Connect with an MCP-compatible client like Claude Desktop or `mcp-cli`.
