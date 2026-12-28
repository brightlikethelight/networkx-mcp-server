# NetworkX MCP Server - Quick Start

Use Python 3.11+ in a fresh virtual environment. [Upgrading an existing client?](docs/MIGRATION.md)

## Install the published prerelease

```sh
python -m pip install networkx-mcp-server==4.0.0rc1
networkx-mcp --version
```

For this version, use distinct string IDs and a CSV header of exactly
`source,target` with no byte order mark. Avoid `id` on nodes and `source`
or `target` on edges. See the [data checks](docs/MIGRATION.md#check-data-before-export)
before relying on exported values.

## Run the Server

```bash
python -m networkx_mcp
```

The server uses stdio transport (JSON-RPC 2.0 over stdin/stdout).

## Test a source checkout

From the repository root in a separate virtual environment, run

```bash
python -m pip install -e ".[dev]"
pytest tests/working/ -v
```

## Claude Desktop Integration

Add the following to your `claude_desktop_config.json`:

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

## Features

- **Graph CRUD** -- create, read, update, delete graphs, nodes, and edges
- **Centrality algorithms** -- betweenness, closeness, eigenvector, degree
- **Community detection** -- Louvain
- **PageRank**
- **Visualization** -- graph rendering and export
- **Citation network analysis**
- [Optional GitHub tools](SECURITY.md#optional-github-workflow-controls) require authentication and explicit opt-in.

## Troubleshooting

**Import errors:** Run `python -m pip show networkx-mcp-server` with the interpreter configured in your client.

**Can't connect from Claude Desktop:** Verify the `claude_desktop_config.json` path and that `python -m networkx_mcp` runs without errors in your terminal first.
