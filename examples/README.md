# NetworkX MCP Server Examples

This directory contains example code for using the NetworkX MCP Server.

## Examples

### Who owns the service that depends on the database?

Use one stdio session and an unused graph name. Each line below is the
`params` object for one MCP `tools/call` request. Send the calls in order
after initialization. Check `tools/list` on your server first. Clients
expecting `add_node` or `query_graph` can use batch operations and filter
the export locally.

```jsonl
{"name":"create_graph","arguments":{"name":"demo","directed":true}}
{"name":"add_nodes","arguments":{"graph":"demo","nodes":["team","api","db"]}}
{"name":"add_edges","arguments":{"graph":"demo","edges":[["team","api"],["api","db"]]}}
{"name":"set_node_attributes","arguments":{"graph":"demo","attributes":{"team":{"kind":"team"},"api":{"kind":"service"},"db":{"kind":"store"}}}}
{"name":"set_edge_attributes","arguments":{"graph":"demo","attributes":[{"source":"team","target":"api","attr":"relationship","value":"owns"},{"source":"api","target":"db","attr":"relationship","value":"depends_on"}]}}
{"name":"get_neighbors","arguments":{"graph":"demo","node":"api"}}
{"name":"shortest_path","arguments":{"graph":"demo","source":"team","target":"db"}}
{"name":"export_json","arguments":{"graph":"demo"}}
```

The outgoing neighbors of `api` should contain only `db`. The path from
`team` to `db` should be `["team", "api", "db"]`. A path alone cannot tell
you who owns the service. In the exported graph, select nodes with
`kind == "service"`, then match the incoming `owns` and outgoing
`depends_on` edges by node ID. Here the owner is `team`.

Use this technique for small graphs that are safe to send to the client.
The export includes the whole graph and its attributes. Closing the server
ends this in-memory session.

### docker_client.py

A Python client that demonstrates how to communicate with the MCP server running in a Docker container.

**Features:**

- Starts the server in a Docker container
- Sends JSON-RPC requests via stdin/stdout
- Demonstrates all major operations:
  - Server initialization
  - Creating graphs
  - Adding nodes and edges
  - Finding shortest paths
  - Getting graph information

**Usage:**

```bash
# Make sure Docker is running and the image is built
docker build -t networkx-mcp:0.1.0 ..

# Run the example
python docker_client.py
```

## Writing Your Own Client

To create your own MCP client:

1. **Start the container** with stdin enabled:

   ```python
   subprocess.Popen(['docker', 'run', '-i', '--rm', 'networkx-mcp:0.1.0'], ...)
   ```

2. **Send JSON-RPC messages** as line-delimited JSON:

   ```python
   request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {...}}
   stdin.write(json.dumps(request) + '\n')
   ```

3. **Read responses** from stdout:

   ```python
   response = json.loads(stdout.readline())
   ```

4. **Follow the MCP protocol**:
   - Always send `initialize` first
   - Send `initialized` notification after receiving initialize response
   - Only then can you use tools via `tools/call`

## Protocol Flow

```
Client                          Server
  |                               |
  |-- initialize request -------->|
  |<-- initialize response -------|
  |                               |
  |-- initialized notification -->|
  |                               |
  |-- tools/list request -------->|
  |<-- tools/list response -------|
  |                               |
  |-- tools/call request -------->|
  |<-- tools/call response -------|
  |                               |
```
