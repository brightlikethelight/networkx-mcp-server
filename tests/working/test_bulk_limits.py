"""Per-call limits are inclusive and rejected calls leave no partial graph."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from networkx_mcp import handlers as h
from networkx_mcp.errors import ResourceLimitExceededError


@pytest.mark.parametrize(
    "handler,field,cap,entries",
    [
        (h.handle_add_nodes, "nodes", "MAX_NODES_PER_CALL", [1, 2, 3]),
        (h.handle_add_edges, "edges", "MAX_EDGES_PER_CALL", [[1, 2], [2, 3], [3, 4]]),
    ],
)
def test_batch_boundary(monkeypatch, handler, field, cap, entries):
    monkeypatch.setattr(h, cap, 2)
    h.handle_create_graph({"name": "g"})
    with pytest.raises(ResourceLimitExceededError) as exc:
        handler({"graph": "g", field: entries})
    assert exc.value.resource == field
    assert (exc.value.limit, exc.value.current) == (2, 3)
    assert len(h.graphs["g"]) == 0
    assert handler({"graph": "g", field: entries[:2]})["added"] == 2


def test_csv_utf8_boundary(monkeypatch):
    monkeypatch.setattr(h, "MAX_CSV_BYTES", 4)
    with pytest.raises(ResourceLimitExceededError) as exc:
        h.handle_import_csv({"graph": "g", "csv_data": "é,b\n"})
    assert (exc.value.limit, exc.value.current) == (4, 5)
    assert "g" not in h.graphs
    h.handle_import_csv({"graph": "g", "csv_data": "é,b"})
    assert h.graphs["g"].has_edge("é", "b")


def test_csv_short_first_row():
    h.handle_import_csv({"graph": "g", "csv_data": "source\na,b"})
    assert h.graphs["g"].has_edge("a", "b")


@pytest.mark.parametrize("raw", ["0", "-1", "abc", ""])
def test_invalid_config(monkeypatch, raw):
    monkeypatch.setenv("TEST_LIMIT", raw)
    with pytest.raises(ValueError, match="TEST_LIMIT"):
        h._positive_limit("TEST_LIMIT", 10)


def test_startup_configuration():
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(h.__file__).resolve().parents[1]),
        NETWORKX_MCP_MAX_NODES_PER_CALL="3",
        NETWORKX_MCP_MAX_EDGES_PER_CALL="7",
        NETWORKX_MCP_MAX_CSV_BYTES="11",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from networkx_mcp import handlers as h; "
            "print(h.MAX_NODES_PER_CALL, h.MAX_EDGES_PER_CALL, h.MAX_CSV_BYTES)",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.stdout.strip() == "3 7 11"
