"""Tool handler functions for NetworkX MCP Server.

Each handler takes an `args` dict and returns a result dict.
Exceptions propagate to the dispatcher in server.py for uniform error handling.
"""

from __future__ import annotations

import math
import os
from collections.abc import Collection
from typing import Any, Callable, Dict

import networkx as nx

from .graph_cache import graphs

# ── Underlying implementations ────────────────────────────────────────
from .core.algorithms import GraphAlgorithms
from .core.basic_operations import (
    DEFAULT_MAX_CSV_BYTES,
    betweenness_centrality as _betweenness_centrality,
    community_detection as _community_detection,
    connected_components as _connected_components,
    degree_centrality as _degree_centrality,
    export_json as _export_json,
    import_csv as _import_csv,
    pagerank as _pagerank,
    visualize_graph as _visualize_graph,
)
from .errors import (
    EdgeNotFoundError,
    ErrorCodes,
    GraphAlreadyExistsError,
    GraphNotFoundError,
    GraphOperationError,
    MCPError,
    NodeNotFoundError,
    ResourceLimitExceededError,
    ValidationError,
    validate_graph_id,
)


# ── Bulk operation limits (DoS protection) ────────────────────────────
def _positive_limit(name: str, default: int) -> int:
    """Reject invalid configuration at startup rather than silently disabling a cap."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


MAX_NODES_PER_CALL = _positive_limit("NETWORKX_MCP_MAX_NODES_PER_CALL", 10_000)
MAX_EDGES_PER_CALL = _positive_limit("NETWORKX_MCP_MAX_EDGES_PER_CALL", 100_000)
MAX_CSV_BYTES = _positive_limit("NETWORKX_MCP_MAX_CSV_BYTES", DEFAULT_MAX_CSV_BYTES)
MAX_VISUALIZATION_NODES = 10_000
MAX_ALGORITHM_NODES = 50_000


def _require_graph(graph_name: str) -> nx.Graph:
    """Look up a graph by name, raising GraphNotFoundError if not found."""
    if graph_name not in graphs:
        raise GraphNotFoundError(graph_name)
    return graphs[graph_name]


# ═══════════════════════════════════════════════════════════════════════
# Graph Management
# ═══════════════════════════════════════════════════════════════════════


def handle_create_graph(args: Dict[str, Any]) -> Dict[str, Any]:
    name = args["name"]
    validate_graph_id(name)
    if name in graphs:
        raise GraphAlreadyExistsError(name)
    directed = args.get("directed", False)
    graphs[name] = nx.DiGraph() if directed else nx.Graph()
    return {"created": name, "type": "directed" if directed else "undirected"}


def _valid_id(node: Any) -> bool:
    return (
        isinstance(node, str)
        or type(node) is int
        or (isinstance(node, float) and math.isfinite(node))
    )


def _validate_nodes(nodes: Any) -> None:
    if not isinstance(nodes, (list, tuple)) or not all(map(_valid_id, nodes)):
        raise ValidationError("nodes", None, "Expected string or numeric node IDs")


def _validate_edges(edges: Any) -> None:
    # NetworkX also accepts attribute-bearing tuples. MCP accepts pairs only.
    if not isinstance(edges, (list, tuple)) or not all(
        isinstance(e, (list, tuple)) and len(e) == 2 and all(map(_valid_id, e))
        for e in edges
    ):
        raise ValidationError(
            "edges", None, "Expected pairs of string or numeric node IDs"
        )


def _check_json_keys(keys: Collection[Any]) -> None:
    # JSON object keys are strings even when NetworkX node IDs are numbers.
    for node in keys:
        if not isinstance(node, str) and str(node) in keys:
            raise ValidationError(
                "graph",
                None,
                "Numeric and string node IDs have the same JSON key. "
                "Rebuild with distinct string IDs before requesting node maps.",
            )


def handle_add_nodes(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    nodes = args["nodes"]
    if len(nodes) > MAX_NODES_PER_CALL:
        raise ResourceLimitExceededError("nodes", MAX_NODES_PER_CALL, len(nodes))
    _validate_nodes(nodes)
    before = graph.number_of_nodes()
    graph.add_nodes_from(nodes)
    after = graph.number_of_nodes()
    return {"added": after - before, "total": after}


def handle_add_edges(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    edges = args["edges"]
    if len(edges) > MAX_EDGES_PER_CALL:
        raise ResourceLimitExceededError("edges", MAX_EDGES_PER_CALL, len(edges))
    _validate_edges(edges)
    before = graph.number_of_edges()
    graph.add_edges_from(edges)
    after = graph.number_of_edges()
    return {"added": after - before, "total": after}


def handle_get_info(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "directed": graph.is_directed(),
    }


def handle_list_graphs(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_list = []
    for name, g in graphs.items():
        graph_list.append(
            {
                "name": name,
                "nodes": g.number_of_nodes(),
                "edges": g.number_of_edges(),
                "directed": g.is_directed(),
            }
        )
    return {"graphs": graph_list, "total": len(graph_list)}


def handle_delete_graph(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    _require_graph(graph_name)
    del graphs[graph_name]
    return {"deleted": graph_name}


def handle_remove_nodes(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    nodes = args["nodes"]
    _validate_nodes(nodes)
    before = graph.number_of_nodes()
    graph.remove_nodes_from(nodes)
    after = graph.number_of_nodes()
    return {"removed": before - after, "total_nodes": after}


def handle_remove_edges(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    edges = args["edges"]
    _validate_edges(edges)
    before = graph.number_of_edges()
    graph.remove_edges_from(edges)
    after = graph.number_of_edges()
    return {"removed": before - after, "total_edges": after}


def handle_shortest_path(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    path = nx.shortest_path(graph, args["source"], args["target"])
    return {"path": path, "length": len(path) - 1}


def handle_get_neighbors(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    node = args["node"]
    if node not in graph:
        raise NodeNotFoundError(graph_name, str(node))
    neighbors = list(graph.neighbors(node))
    return {"node": node, "neighbors": neighbors, "count": len(neighbors)}


def handle_set_node_attributes(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    attributes = args["attributes"]  # {node: {attr: value}}
    if not isinstance(attributes, dict):
        raise ValidationError(
            "attributes", None, "Expected a map of node IDs to attributes"
        )
    for node, attrs in attributes.items():
        if node not in graph:
            raise NodeNotFoundError(graph_name, str(node))
        if not isinstance(attrs, dict) or "id" in attrs:
            raise ValidationError(
                "attributes",
                None,
                "Expected a node attribute map without reserved key 'id'. Use 'external_id' instead.",
            )
    for node, attrs in attributes.items():
        graph.nodes[node].update(attrs)
    return {"updated": len(attributes)}


def handle_get_node_attributes(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    node = args["node"]
    if node not in graph:
        raise NodeNotFoundError(graph_name, str(node))
    return {"node": node, "attributes": dict(graph.nodes[node])}


def handle_set_edge_attributes(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    attributes = args["attributes"]
    if not isinstance(attributes, list):
        raise ValidationError("attributes", None, "Expected a list of edge attributes")
    for entry in attributes:
        if (
            not isinstance(entry, dict)
            or not {"source", "target", "attr", "value"} <= entry.keys()
        ):
            raise ValidationError(
                "attributes", None, "Expected source, target, attr and value"
            )
        key = entry["attr"]
        if not isinstance(key, str) or key in ("source", "target"):
            raise ValidationError(
                "attributes",
                None,
                "Use a string attribute name other than 'source' or 'target'.",
            )
        s, t = entry["source"], entry["target"]
        if not _valid_id(s) or not _valid_id(t):
            raise ValidationError(
                "attributes", None, "Use string or numeric edge endpoints"
            )
        if not graph.has_edge(s, t):
            raise EdgeNotFoundError(graph_name, str(s), str(t))
    for entry in attributes:
        graph[entry["source"]][entry["target"]][entry["attr"]] = entry["value"]
    return {"updated": len(attributes)}


def handle_get_edge_attributes(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    source, target = args["source"], args["target"]
    if not graph.has_edge(source, target):
        raise EdgeNotFoundError(graph_name, str(source), str(target))
    return {
        "source": source,
        "target": target,
        "attributes": dict(graph[source][target]),
    }


# ═══════════════════════════════════════════════════════════════════════
# Algorithms
# ═══════════════════════════════════════════════════════════════════════


def _require_node_map_graph(graph_name: str) -> nx.Graph:
    graph = _require_graph(graph_name)
    if graph.number_of_nodes() > MAX_ALGORITHM_NODES:
        raise ResourceLimitExceededError(
            "algorithm_nodes", MAX_ALGORITHM_NODES, graph.number_of_nodes()
        )
    _check_json_keys(graph.nodes)
    return graph


def handle_degree_centrality(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    return _degree_centrality(graph_name, {graph_name: graph})


def handle_betweenness_centrality(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    return _betweenness_centrality(graph_name, {graph_name: graph})


def handle_connected_components(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if graph.number_of_nodes() > MAX_ALGORITHM_NODES:
        raise ResourceLimitExceededError(
            "algorithm_nodes", MAX_ALGORITHM_NODES, graph.number_of_nodes()
        )
    return _connected_components(graph_name, graphs)


def handle_pagerank(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    return _pagerank(graph_name, {graph_name: graph})


def handle_community_detection(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    if args.get("method", "louvain") != "louvain":
        raise ValidationError("method", None, "The MCP tool supports only louvain")
    return _community_detection(graph_name, {graph_name: graph})


# ═══════════════════════════════════════════════════════════════════════
# Advanced Algorithms (via GraphAlgorithms)
# ═══════════════════════════════════════════════════════════════════════


def handle_clustering_coefficients(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    return GraphAlgorithms.clustering_coefficients(graph)


def handle_graph_statistics(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if graph.number_of_nodes() > MAX_ALGORITHM_NODES:
        raise ResourceLimitExceededError(
            "algorithm_nodes", MAX_ALGORITHM_NODES, graph.number_of_nodes()
        )
    result = GraphAlgorithms.graph_statistics(graph)
    # Convert numpy scalars to Python types for JSON serialization
    for key in ("degree_stats", "in_degree_stats", "out_degree_stats"):
        if key in result:
            result[key] = {k: float(v) for k, v in result[key].items()}
    return result


def handle_minimum_spanning_tree(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if graph.is_directed():
        raise GraphOperationError(
            "minimum_spanning_tree", graph_name, "requires an undirected graph"
        )
    weight = args.get("weight", "weight")
    algorithm = args.get("algorithm", "kruskal")
    return GraphAlgorithms.minimum_spanning_tree(graph, weight, algorithm)


def handle_cycles_detection(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    return GraphAlgorithms.cycles_detection(graph)


def handle_graph_coloring(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    strategy = args.get("strategy", "largest_first")
    return GraphAlgorithms.graph_coloring(graph, strategy)


def handle_centrality_measures(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_node_map_graph(graph_name)
    measures = args.get("measures")
    return GraphAlgorithms.centrality_measures(graph, measures)


def handle_matching(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if graph.number_of_nodes() > MAX_ALGORITHM_NODES:
        raise ResourceLimitExceededError(
            "algorithm_nodes", MAX_ALGORITHM_NODES, graph.number_of_nodes()
        )
    max_cardinality = args.get("max_cardinality", True)
    return GraphAlgorithms.matching(graph, max_cardinality)


def handle_maximum_flow(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if not graph.is_directed():
        raise GraphOperationError(
            "maximum_flow", graph_name, "requires a directed graph"
        )
    source = args["source"]
    sink = args["sink"]
    capacity = args.get("capacity", "capacity")
    _check_json_keys(graph.nodes)
    # Each successor map becomes a separate JSON object in flow_dict.
    for neighbors in graph.adj.values():
        _check_json_keys(neighbors)
    return GraphAlgorithms.maximum_flow(graph, source, sink, capacity)


def handle_topological_sort(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if not graph.is_directed():
        raise GraphOperationError(
            "topological_sort", graph_name, "requires a directed graph"
        )
    if not nx.is_directed_acyclic_graph(graph):
        raise GraphOperationError(
            "topological_sort",
            graph_name,
            "graph contains cycles; topological sort requires a DAG",
        )
    order = list(nx.topological_sort(graph))  # type: ignore[func-returns-value]
    return {"graph": graph_name, "order": order, "count": len(order)}


def handle_subgraph(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    nodes = args["nodes"]
    new_graph_name = args["new_graph"]
    validate_graph_id(new_graph_name)
    if new_graph_name in graphs:
        raise GraphAlreadyExistsError(new_graph_name)
    missing = [n for n in nodes if n not in graph]
    if missing:
        raise NodeNotFoundError(graph_name, str(missing))
    sub = graph.subgraph(nodes).copy()
    graphs[new_graph_name] = sub
    return {
        "source": graph_name,
        "new_graph": new_graph_name,
        "nodes": sub.number_of_nodes(),
        "edges": sub.number_of_edges(),
    }


def handle_merge_graphs(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_a_name = args["graph_a"]
    graph_b_name = args["graph_b"]
    new_graph_name = args["new_graph"]
    validate_graph_id(graph_a_name)
    validate_graph_id(graph_b_name)
    validate_graph_id(new_graph_name)
    if new_graph_name in graphs:
        raise GraphAlreadyExistsError(new_graph_name)
    ga = _require_graph(graph_a_name)
    gb = _require_graph(graph_b_name)
    if type(ga) is not type(gb):
        raise GraphOperationError(
            "merge_graphs",
            new_graph_name,
            f"cannot merge different graph types: {type(ga).__name__} and {type(gb).__name__}",
        )
    merged = nx.compose(ga, gb)
    graphs[new_graph_name] = merged
    return {
        "new_graph": new_graph_name,
        "nodes": merged.number_of_nodes(),
        "edges": merged.number_of_edges(),
        "source_graphs": [graph_a_name, graph_b_name],
    }


# ═══════════════════════════════════════════════════════════════════════
# I/O & Visualization
# ═══════════════════════════════════════════════════════════════════════


def handle_visualize_graph(args: Dict[str, Any]) -> Dict[str, Any]:
    graph_name = args["graph"]
    graph = _require_graph(graph_name)
    if graph.number_of_nodes() > MAX_VISUALIZATION_NODES:
        raise ResourceLimitExceededError(
            "visualization_nodes", MAX_VISUALIZATION_NODES, graph.number_of_nodes()
        )
    layout = args.get("layout", "spring")
    viz_result = _visualize_graph(graph_name, layout, graphs)
    # Key rename: basic_operations returns 'image', MCP API exposes 'visualization'
    return {
        "visualization": viz_result["image"],
        "format": viz_result["format"],
        "layout": viz_result["layout"],
    }


def handle_import_csv(args: Dict[str, Any]) -> Dict[str, Any]:
    validate_graph_id(args["graph"])
    if args["graph"] in graphs:
        raise GraphAlreadyExistsError(args["graph"])
    return _import_csv(
        args["graph"],
        args["csv_data"],
        args.get("directed", False),
        graphs,
        max_csv_bytes=MAX_CSV_BYTES,
    )


def handle_export_json(args: Dict[str, Any]) -> Dict[str, Any]:
    return _export_json(args["graph"], graphs)


# ═══════════════════════════════════════════════════════════════════════
# Academic / Citation
# ═══════════════════════════════════════════════════════════════════════


def handle_build_citation_network(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import build_citation_network as _build_citation_network

    return _build_citation_network(
        args["graph"], args["seed_dois"], args.get("max_depth", 2), graphs
    )


def handle_analyze_author_impact(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import analyze_author_impact as _analyze_author_impact

    return _analyze_author_impact(args["graph"], args["author_name"], graphs)


def handle_find_collaboration_patterns(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import find_collaboration_patterns as _find_collaboration_patterns

    return _find_collaboration_patterns(args["graph"], graphs)


def handle_detect_research_trends(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import detect_research_trends as _detect_research_trends

    return _detect_research_trends(args["graph"], args.get("time_window", 5), graphs)


def handle_export_bibtex(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import export_bibtex as _export_bibtex

    return _export_bibtex(args["graph"], graphs)


def handle_recommend_papers(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import recommend_papers as _recommend_papers

    # Backward-compatible parameter handling
    seed = args.get("seed_doi") or args.get("seed_paper")
    max_recs = args.get("max_recommendations") or args.get("top_n", 10)
    if not seed:
        raise ValidationError("seed_doi", None, "required parameter missing")
    return _recommend_papers(args["graph"], seed, max_recs, graphs)


def handle_resolve_doi(args: Dict[str, Any]) -> Dict[str, Any]:
    from .academic import resolve_doi as _resolve_doi

    result, error = _resolve_doi(args["doi"])
    if result is None:
        error_msg = error or "Unknown error"
        raise GraphOperationError("resolve_doi", args["doi"], error_msg)
    return result


# ═══════════════════════════════════════════════════════════════════════
# CI/CD Control (async, lazy imports)
# ═══════════════════════════════════════════════════════════════════════


async def handle_trigger_workflow(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .tools import mcp_trigger_workflow
    except ImportError:
        raise MCPError(ErrorCodes.METHOD_NOT_FOUND, "CI/CD tools not available")
    return await mcp_trigger_workflow(
        args["workflow"], args.get("branch", "main"), args.get("inputs")
    )


async def handle_get_workflow_status(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .tools import mcp_get_workflow_status
    except ImportError:
        raise MCPError(ErrorCodes.METHOD_NOT_FOUND, "CI/CD tools not available")
    return await mcp_get_workflow_status(args.get("run_id"))


async def handle_cancel_workflow(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .tools import mcp_cancel_workflow
    except ImportError:
        raise MCPError(ErrorCodes.METHOD_NOT_FOUND, "CI/CD tools not available")
    return await mcp_cancel_workflow(args["run_id"])


async def handle_rerun_failed_jobs(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .tools import mcp_rerun_failed_jobs
    except ImportError:
        raise MCPError(ErrorCodes.METHOD_NOT_FOUND, "CI/CD tools not available")
    return await mcp_rerun_failed_jobs(args["run_id"])


async def handle_get_dora_metrics(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .tools import mcp_get_dora_metrics
    except ImportError:
        raise MCPError(ErrorCodes.METHOD_NOT_FOUND, "CI/CD tools not available")
    return await mcp_get_dora_metrics()


async def handle_analyze_workflow_failures(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from .tools import mcp_analyze_failures
    except ImportError:
        raise MCPError(ErrorCodes.METHOD_NOT_FOUND, "CI/CD tools not available")
    return await mcp_analyze_failures(args["run_id"])


# ═══════════════════════════════════════════════════════════════════════
# Monitoring
# ═══════════════════════════════════════════════════════════════════════


def make_health_handler(monitor: Any) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Create a health_status handler bound to a specific monitor instance."""

    def handle_health_status(args: Dict[str, Any]) -> Dict[str, Any]:
        if monitor:
            return monitor.get_health_status()
        return {"status": "monitoring_disabled"}

    return handle_health_status
