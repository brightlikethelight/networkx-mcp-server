# Moving to NetworkX MCP 4

Use a second environment for the candidate. Keep the old server running
until you have checked the new one. Both servers keep graph state in memory.

NetworkX 3.2 or later is required. Remove older pins in the new
environment. On NetworkX 3.0 and 3.1, empty-graph community detection
can divide by zero, and drawing some graphs fails with NumPy 2.

## Save data and client settings

1. Record the interpreter, command and version with
   `python -m pip show networkx-mcp-server`. Module version strings
   in the 2.0.0 distribution can disagree with the package version.
2. Save the original data and graph construction steps. Use `export_json`
   where available to inspect node IDs, attributes and edge counts. The
   server has no general JSON restore tool. An edge list alone loses isolated
   nodes and may lose metadata.
3. Follow the [source installation and smoke test](../README.md#run-the-checked-out-version).
   Check `networkx-mcp --version` in the new environment.

## Update a 2.x client

- Use the absolute path to the new `networkx-mcp` executable or launch
  `python -m networkx_mcp` with the new interpreter. Remove
  `USE_MINIMAL_SERVER` and direct references to `server_minimal`.
  The full, enterprise and fortress commands have no equivalent here.
  Review any custom transport or access requirements before switching.
- Send `initialize`, then `notifications/initialized`, then `tools/list`.
  Expect the name `networkx-mcp-server`. Check top-level JSON-RPC errors
  as well as tool result errors. Each tool call uses `params.name` and
  `params.arguments`.
- Use a fresh graph name for each creation or import. Duplicate names are
  rejected. Use 1–100 letters, digits, underscores or hyphens.
- CSV import keeps node IDs as strings and skips a recognized first header
  such as `source,target`. In a fresh session, call `import_csv` with
  `{"graph":"probe","csv_data":"source,target\n01,1\n1,2"}`.
  Expect three distinct nodes and two edges. Calling `shortest_path` with
  `{"graph":"probe","source":"01","target":"2"}` should traverse
  `["01","1","2"]`. Normalize IDs first if numeric aliases are intentional.
  Include an explicit header if the first edge has labels that resemble one.

## Review the 3.x changes

- Split node batches at 10,000 entries and edge batches at 100,000. For a
  temporary compatibility window set `NETWORKX_MCP_MAX_NODES_PER_CALL=100000`
  and `NETWORKX_MCP_MAX_EDGES_PER_CALL=500000`, then restart. These settings
  are per call. CSV uses a separate 10,000,000 UTF-8 byte limit and a
  500,000-edge limit. See [bulk settings](../SECURITY.md#bulk-requests).
- Reading a graph refreshes its one-hour idle timer. Listing graphs or
  resources leaves the timer unchanged. Capacity and memory
  pressure may evict graphs sooner. Delete sensitive graphs explicitly.
- GitHub workflow controls are disabled by default. Graph users need no
  GitHub credentials. For a dedicated trusted deployment, review the
  [authentication and write requirements](../SECURITY.md#optional-github-workflow-controls).
- SciPy installs with the server. Budget for the extra dependency on
  machines that previously ran without it.

## Check data before export

For **4.0.0rc1**, compare the exported attributes to the original input.
The resource and JSON export share a serializer and can agree even when
metadata has been lost.

- Node-link output uses `id` for node identity and `source` and `target`
  for edge endpoints. Before closing the old session, retrieve conflicting
  values with `get_node_attributes` or `get_edge_attributes`. Save them as
  `external_id`, `origin` or `destination_label` when rebuilding.
- Keep node IDs distinct as strings across all calls. The number `1` and
  string `"1"` can coexist in the graph, but both become `"1"` as JSON
  object keys. Check the source before trusting a score map. Use distinct
  labels such as `number:1` and `text:1` if they represent different nodes.
- Decode spreadsheet exports with `utf-8-sig` and use exactly `source,target`
  on the first line. Inspect edge counts for an accidental header edge.
- After a failed batch in rc1, inspect the affected records. Earlier
  entries may already have been applied.

The development checkout rejects reserved attributes and ambiguous score
maps. It validates attribute batches before applying them and recognizes
a leading byte order mark and spaces in CSV headers. It also reports actual
changes for `added` and `removed`. Clients counting submitted entries should
use their input length instead.

## Switch or roll back

Rebuild a representative graph in the candidate. Compare directedness,
IDs, counts, attributes and a known path against the saved source.
Check both `export_json` and `resources/read` for the same node-link data
with a `links` array. Switch one client first. If the checks fail, restore
its previous executable path and configuration. Rebuild lost graphs from
the saved data if the old process has stopped.
