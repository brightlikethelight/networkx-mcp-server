# NetworkX MCP Server

Analyze an in-memory graph from an MCP client over standard input and output.
Import an edge list, compute paths and rankings, and export the graph as JSON.
Optional academic tools query external services such as Crossref. Check coverage
and attribution before interpreting results or sharing identifiers.

Upgrading from 2.x or a 3.x source checkout? Follow the
[migration and rollback guide](https://github.com/brightlikethelight/networkx-mcp-server/blob/python-4.0.0rc2/docs/MIGRATION.md) before stopping your server.

## Try the 4.0.0rc2 prerelease

Use a fresh Python 3.11+ virtual environment. Keep your previous environment
available for rollback. The version pin selects the candidate explicitly.

```sh
python -m pip install networkx-mcp-server==4.0.0rc2
networkx-mcp --version
```

Use that environment's Python executable in your MCP client configuration.

## Run the checked-out version

Use Python 3.11 or newer. To reproduce the published prerelease from source,
check out its tag first. Skip this step to test your current checkout.

```sh
git clone --branch python-4.0.0rc2 --depth 1 https://github.com/brightlikethelight/networkx-mcp-server.git
cd networkx-mcp-server
```

The [2.0.0 package](https://pypi.org/project/networkx-mcp-server/2.0.0/)
predates these changes and has different dependencies.

From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -I tests/smoke_install.py
```

On Windows use `py -3.12 -m venv .venv` with Python 3.12 installed and
replace `.venv/bin/python` with `.venv\Scripts\python.exe`.
The smoke test starts the installed server, imports a three-node graph and
checks its ranking. It needs no model or API key. SciPy is installed for
PageRank and Kamada-Kawai layout, with no explicit import at server startup.

Configure your client with the absolute path to that environment's interpreter.
For a client that uses an `mcpServers` object, adapt this example.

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

## Check a result by hand

Call these tools in the same session. Each JSON object is the tool's arguments.

1. **import_csv** with `{"graph":"path","csv_data":"source,target\na,b\nb,c\n"}`
2. **pagerank** with `{"graph":"path"}`

The graph is undirected by default. Both endpoints send all their outgoing
probability to the center. With damping 0.85, the center's score satisfies
`b = 0.15/3 + 0.85*(1-b)`, so expect about 0.486486 for b and 0.256757 each
for a and c. The tool returns at most ten ranked nodes. The output on larger
graphs can sum to less than one.

Graphs live in process memory. Reading a graph refreshes its one-hour idle
timer. Size or memory pressure can evict it earlier. Export important results
before closing your session. Use a trusted local client and review the
[bulk limits and optional workflow tools](https://github.com/brightlikethelight/networkx-mcp-server/blob/python-4.0.0rc2/SECURITY.md) before deployment.

## 📊 Available Operations

### 🔬 Academic Research Functions

- `resolve_doi` - Resolve DOI to publication metadata using CrossRef API
- `build_citation_network` - Build citation networks from seed DOIs
- `analyze_author_impact` - Calculate h-index and impact metrics for authors
- `find_collaboration_patterns` - Analyze co-authorship networks
- `detect_research_trends` - Identify publication and citation trends over time
- `recommend_papers` - Get paper recommendations based on citation patterns
- `export_bibtex` - Export citation networks in BibTeX format

### 📊 Core Graph Operations

- `create_graph` - Create directed or undirected graphs
- `add_nodes` / `remove_nodes` - Add or remove nodes
- `add_edges` / `remove_edges` - Add or remove edges
- `get_info` - Get basic graph statistics
- `list_graphs` - List all stored graphs
- `delete_graph` - Delete a graph from storage
- `shortest_path` - Find paths with the fewest edges, ignoring weights
- `get_neighbors` - List neighbors (outgoing successors for directed graphs)
- `set_node_attributes` / `get_node_attributes` - Manage node metadata
- `set_edge_attributes` / `get_edge_attributes` - Manage edge weights and metadata

### 🔍 Analysis Operations

- `degree_centrality` - Find the most connected nodes
- `betweenness_centrality` - Identify bridges and key connectors
- `centrality_measures` - Multiple centrality metrics at once
- `pagerank` - Google's PageRank algorithm for node importance
- `connected_components` - Find isolated subgraphs
- `community_detection` - Discover natural groupings
- `clustering_coefficients` - Measure local clustering
- `graph_statistics` - Comprehensive graph statistics
- `minimum_spanning_tree` - Find minimum spanning tree
- `cycles_detection` - Detect cycles in a graph
- `graph_coloring` - Greedy vertex coloring
- `matching` - Maximum weight matching
- `maximum_flow` - Maximum flow in directed graphs
- `topological_sort` - Topological ordering of DAGs
- `subgraph` - Extract induced subgraph as new graph
- `merge_graphs` - Compose two graphs into one

### 🎨 Visualization & I/O

- `visualize_graph` - Create PNG visualizations with multiple layouts
- `import_csv` - Load graphs from edge lists
- `export_json` - Export graphs in standard formats

## 🛠️ Development

### Running from Source

```bash
# Clone the repository
git clone https://github.com/brightlikethelight/networkx-mcp-server
cd networkx-mcp-server

# Install dependencies
pip install -e ".[dev]"

# Run the server
python -m networkx_mcp
```

### Running Tests

```bash
pytest tests/working/
```

## 📚 Documentation

- [API Reference](https://github.com/brightlikethelight/networkx-mcp-server/blob/python-4.0.0rc2/docs/API.md) - Detailed operation descriptions
- [Contributing](https://github.com/brightlikethelight/networkx-mcp-server/blob/python-4.0.0rc2/CONTRIBUTING.md) - How to contribute

## 🤝 Contributing

Include a minimal graph you can share, the expected result, the actual result and the server version. Omit private data and credentials. Useful contributions include

- Add more graph algorithms
- Improve visualization options
- Add graph file format support
- Optimize performance
- Write more examples

## 📄 License

MIT License - See [LICENSE](https://github.com/brightlikethelight/networkx-mcp-server/blob/python-4.0.0rc2/LICENSE) for details.

## 🙏 Acknowledgments

- [NetworkX](https://networkx.org/) - The amazing graph library that powers this server
- [Anthropic](https://anthropic.com/) - For creating the Model Context Protocol
- The MCP community - For inspiration and examples

---

**Built with ❤️ for the AI and Graph Analysis communities**
