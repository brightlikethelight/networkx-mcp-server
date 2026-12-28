"""Exercise the installed console script without development dependencies."""

import json
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    executable = Path(sys.executable).with_name(
        "networkx-mcp.exe" if sys.platform == "win32" else "networkx-mcp"
    )
    installed_version = version("networkx-mcp-server")
    for command in ([str(executable)], [sys.executable, "-I", "-m", "networkx_mcp"]):
        info = subprocess.run(
            [*command, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert info.stdout.split()[-1:] == [installed_version], info

    requests = [
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "install-check", "version": "1"},
            },
        },
        {"method": "notifications/initialized"},
    ]
    for name, arguments in [
        ("import_csv", {"graph": "path", "csv_data": "source,target\na,b\nb,c\n"}),
        ("pagerank", {"graph": "path"}),
        ("export_json", {"graph": "path"}),
    ]:
        requests.append(
            {
                "id": len(requests),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
    requests.append(
        {"id": 5, "method": "resources/read", "params": {"uri": "graph://path"}}
    )
    proc = subprocess.run(
        [str(executable)],
        input="".join(json.dumps({"jsonrpc": "2.0", **r}) + "\n" for r in requests),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5], replies
    assert all("result" in r for r in replies), replies
    assert replies[0]["result"]["serverInfo"]["version"] == installed_version
    exported = json.loads(replies[3]["result"]["content"][0]["text"])["graph_data"]
    resource = json.loads(replies[4]["result"]["contents"][0]["text"])
    assert exported == resource
    assert {frozenset((e["source"], e["target"])) for e in exported["links"]} == {
        frozenset(("a", "b")),
        frozenset(("b", "c")),
    }
    ranks = json.loads(replies[2]["result"]["content"][0]["text"])["pagerank"]
    # Both leaves send all their mass to b. With damping 0.85,
    # b = 0.15/3 + 0.85*(1-b), and the two leaves are symmetric.
    expected = {"a": 19 / 74, "b": 18 / 37, "c": 19 / 74}
    assert ranks.keys() == expected.keys(), ranks
    for node, value in expected.items():
        assert math.isclose(ranks[node], value, abs_tol=3e-6), ranks
    print("Installed CSV to PageRank workflow passed", ranks)


if __name__ == "__main__":
    main()
