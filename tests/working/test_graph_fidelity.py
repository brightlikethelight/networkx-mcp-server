"""Guard data at the CSV, mutation and JSON boundaries."""

import json

import pytest

from networkx_mcp import handlers as h
from networkx_mcp.errors import EdgeNotFoundError, NodeNotFoundError, ValidationError
from networkx_mcp.server import NetworkXMCPServer


@pytest.mark.parametrize(
    "header",
    [
        '\ufeff"source","target"',
        " Source , target ",
        " FROM , To ",
        "\ufeffsource,target",
    ],
)
def test_header_is_not_an_edge(header):
    h.handle_import_csv(
        {
            "graph": "g",
            "csv_data": header + "\r\n01,1\r\nsource,target",
            "directed": True,
        }
    )
    assert set(h.graphs["g"].edges) == {("01", "1"), ("source", "target")}


def test_csv_marker_only_removed_at_start():
    h.handle_import_csv({"graph": "g", "csv_data": '\ufeff"a,b",\ufeffc\n'})
    assert h.graphs["g"].has_edge("a,b", "\ufeffc")


@pytest.fixture
def graph():
    h.handle_import_csv({"graph": "g", "csv_data": "01,1\n1,2", "directed": True})
    return h.graphs["g"]


@pytest.mark.parametrize(
    "node,attrs,error",
    [
        ("missing", {"ok": True}, NodeNotFoundError),
        ("1", {"id": "external"}, ValidationError),
        ("1", None, ValidationError),
    ],
)
def test_atomic_node_attributes(graph, node, attrs, error):
    with pytest.raises(error):
        h.handle_set_node_attributes(
            {"graph": "g", "attributes": {"01": {"color": "red"}, node: attrs}}
        )
    assert not graph.nodes["01"]
    assert not graph.nodes["1"]


@pytest.mark.parametrize(
    "change,error",
    [
        ({"target": "missing"}, EdgeNotFoundError),
        ({"attr": "source"}, ValidationError),
        ({"attr": "target"}, ValidationError),
        ({"attr": []}, ValidationError),
    ],
)
def test_atomic_edge_attributes(graph, change, error):
    entry = {"source": "01", "target": "1", "attr": "kind", "value": "ref"}
    with pytest.raises(error):
        h.handle_set_edge_attributes(
            {"graph": "g", "attributes": [entry, dict(entry, **change)]}
        )
    assert not graph["01"]["1"]


def test_structural_names_only_reserved_in_their_own_record(graph):
    h.handle_set_node_attributes(
        {"graph": "g", "attributes": {"01": {"source": "file", "external_id": 23}}}
    )
    h.handle_set_edge_attributes(
        {
            "graph": "g",
            "attributes": [
                {"source": "01", "target": "1", "attr": "id", "value": "ref"}
            ],
        }
    )
    exported = h.handle_export_json({"graph": "g"})["graph_data"]
    assert {"source": "file", "external_id": 23, "id": "01"} in exported["nodes"]
    assert {"source": "01", "target": "1", "id": "ref"} in exported["links"]


@pytest.mark.parametrize(
    "tool",
    [
        "degree_centrality",
        "betweenness_centrality",
        "pagerank",
        "community_detection",
        "clustering_coefficients",
        "graph_coloring",
        "centrality_measures",
        "maximum_flow",
    ],
)
async def test_mixed_ids_cannot_overwrite_json_scores(graph, tool):
    graph.add_edge("2", 1, capacity=3)
    result = await NetworkXMCPServer()._call_tool(
        {"name": tool, "arguments": {"graph": "g", "source": "2", "sink": 1}}
    )
    assert "JSON" in result["error"]["message"]
    assert set(graph) == {"01", "1", "2", 1}


async def test_unambiguous_mixed_ids_keep_scores(graph):
    graph.add_edge("2", 3)
    result = await NetworkXMCPServer()._call_tool(
        {"name": "pagerank", "arguments": {"graph": "g"}}
    )
    scores = json.loads(result["content"][0]["text"])["pagerank"]
    assert set(scores) == {"01", "1", "2", "3"}


def test_counts_follow_graph_not_batch_length():
    h.handle_create_graph({"name": "g"})
    nodes = {"graph": "g", "nodes": ["a", "a", "b"]}
    assert h.handle_add_nodes(nodes)["added"] == 2
    assert h.handle_add_nodes(nodes)["added"] == 0
    edges = {"graph": "g", "edges": [["a", "b"], ["b", "a"], ["b", "b"]]}
    assert h.handle_add_edges(edges)["added"] == 2
    assert h.handle_add_edges(edges)["added"] == 0
    assert h.handle_remove_edges(edges)["removed"] == 2
    assert h.handle_remove_edges(edges)["removed"] == 0
    assert h.handle_remove_nodes(nodes)["removed"] == 2
    assert h.handle_remove_nodes(nodes)["removed"] == 0


def test_bad_edge_shape_cannot_inject_metadata(graph):
    with pytest.raises(ValidationError):
        h.handle_add_edges(
            {"graph": "g", "edges": [["a", "b"], ["1", "2", {"source": "oops"}]]}
        )
    assert "a" not in graph
    assert not graph["1"]["2"]


def test_reverse_edges_are_distinct_when_directed(graph):
    updates = {"graph": "g", "edges": [["1", "01"], ["01", "1"]]}
    assert h.handle_add_edges(updates)["added"] == 1
    assert h.handle_remove_edges(updates)["removed"] == 2


@pytest.mark.parametrize("node", [True, None, [], ["a", {"id": "shadow"}]])
def test_invalid_node_does_not_partially_change_graph(graph, node):
    with pytest.raises(ValidationError):
        h.handle_add_nodes({"graph": "g", "nodes": ["a", node]})
    assert "a" not in graph


def test_community_algorithm_not_silently_substituted(graph):
    with pytest.raises(ValidationError, match="louvain"):
        h.handle_community_detection({"graph": "g", "method": "label_propagation"})


def test_bool_cannot_update_numeric_edge(graph):
    graph.add_edge(1, "2")
    entry = {"source": True, "target": "2", "attr": "kind", "value": "ref"}
    with pytest.raises(ValidationError):
        h.handle_set_edge_attributes({"graph": "g", "attributes": [entry]})
    assert not graph[1]["2"]


def test_spaced_quoted_header():
    h.handle_import_csv({"graph": "g", "csv_data": '"source", "target"\n"a,b", "c,d"'})
    assert list(h.graphs["g"].edges) == [("a,b", "c,d")]


def test_nested_flow_keys_must_be_distinct():
    h.handle_create_graph({"name": "flow", "directed": True})
    graph = h.graphs["flow"]
    # Equal numeric IDs may have different representations in adjacency maps.
    graph.add_nodes_from([1, "1.0", "a", "z"])
    graph.add_edges_from([("a", 1.0), ("a", "1.0"), (1, "z"), ("1.0", "z")], capacity=1)
    with pytest.raises(ValidationError, match="JSON"):
        h.handle_maximum_flow({"graph": "flow", "source": "a", "sink": "z"})
