# NetworkX MCP Server

Graph analysis via the Model Context Protocol.

NetworkX MCP Server exposes [NetworkX](https://networkx.org/) through the
[Model Context Protocol](https://github.com/anthropics/mcp), giving Claude
Desktop and other MCP clients access to graph algorithms without writing Python.

## Capabilities

The default server exposes 40 tools. Use `tools/list` to check a running server.

- 33 graph tools cover graph management, algorithms, visualization, CSV input and JSON export.
- Seven academic tools cover citations, author metrics and bibliography export.

Six [workflow tools](../SECURITY.md#optional-github-workflow-controls) require
authenticated opt-in. Monitoring adds a health check when enabled.

## Architecture

```
MCP Client (Claude Desktop, etc.)
    |
    | stdio (JSON-RPC 2.0)
    |
NetworkX MCP Server
    |
    +-- Graph Manager (in-memory storage)
    +-- NetworkX library
    +-- CrossRef API (citation tools)
```

All graphs live in memory and are lost on server restart. There is no
persistence layer, no Redis, and no HTTP transport.

## Quick start

Use Python 3.11 or later in a virtual environment. From the repository
root, install this checkout and check the console command.

```bash
python -m pip install .
networkx-mcp --version
python -I tests/smoke_install.py
```

Use the absolute path of the environment's Python interpreter in
`claude_desktop_config.json`.

```json
{
  "mcpServers": {
    "networkx": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "networkx_mcp"]
    }
  }
}
```

Then ask Claude to create a graph:

> "Create a graph called 'demo', add edges Alice-Bob, Bob-Charlie,
> Alice-David, Charlie-Eve, then run community detection."

## Example tool calls

Create a graph and analyze it:

```
create_graph(name="social")

add_edges(graph="social", edges=[
    ["Alice", "Bob"], ["Bob", "Charlie"],
    ["Alice", "David"], ["Charlie", "Eve"]
])

get_info(graph="social")
# => {"nodes": 5, "edges": 4, "directed": false}

shortest_path(graph="social", source="Alice", target="Charlie")
# The shortest path goes through Bob.
```

## Running tests

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/working/
```

## Limitations

Graphs are held in process memory and can expire after an hour of inactivity.
The server handles one request at a time over stdio. Review the
[bulk request limits](../SECURITY.md#bulk-requests) before importing large graphs.

## Links

- [Source code](https://github.com/brightlikethelight/networkx-mcp-server)
- [NetworkX documentation](https://networkx.org/documentation/stable/)
- [MCP specification](https://spec.modelcontextprotocol.io/)
