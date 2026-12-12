#!/usr/bin/env python3
"""Code-only client for the Graphify Python library.

The PyPI distribution is graphifyy. The import name is graphify.
This script pins the call shape of graphifyy 0.9.129
(Graphify-Labs/graphify @ 464e551a0dea57f821965c5b2085ab0aa99dfc53).

extract, collect_files, build_from_json, and to_json are the public library
API. Query calls graphify.serve._query_graph_text, the same function the
graphify CLI uses. There is no second traversal implemented here.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

PINNED_VERSION = "0.9.129"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphify_client")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="AST-extract code and write graphify-out/graph.json")
    index.add_argument("--root", required=True)
    reindex = sub.add_parser("reindex", help="full code re-extract; not the CLI incremental update")
    reindex.add_argument("--root", required=True)

    query = sub.add_parser("query", help="BFS query of graphify-out/graph.json")
    query.add_argument("--root", required=True)
    query.add_argument("--question", required=True)
    query.add_argument("--budget", type=int, default=2000)
    query.add_argument("--depth", type=int, default=2)

    args = parser.parse_args(argv)
    try:
        if args.command == "query":
            payload = run_query(Path(args.root), args.question, args.budget, args.depth)
        else:
            payload = run_index(Path(args.root), full_reextract=args.command == "reindex")
    except Exception as exc:
        print(f"graphify python client: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(json.dumps(payload) + "\n")
    return 0


def run_index(root: Path, *, full_reextract: bool) -> dict:
    root = root.resolve()
    out = root / "graphify-out"
    out.mkdir(parents=True, exist_ok=True)

    note_installed_version()

    def build():
        # Bind the public functions before calling any of them. graphify also
        # has an extract module, and importing it replaces graphify.extract
        # with that module. A from-import does the same thing.
        import graphify

        extract = graphify.extract
        collect_files = graphify.collect_files
        build_from_json = graphify.build_from_json
        to_json = graphify.to_json
        files = collect_files(root, root=root)
        extraction = extract(files, cache_root=out, root=root)
        graph = build_from_json(extraction, directed=False, root=root)
        graph_path = out / "graph.json"
        to_json(graph, {}, str(graph_path), force=True)
        return {
            "action": "reindex" if full_reextract else "index",
            "incremental": False,
            "graph": str(graph_path),
            "files_scanned": len(files),
            "nodes": graph.number_of_nodes(),
        }

    return capture_library_stdout(build)


def run_query(root: Path, question: str, budget: int, depth: int) -> dict:
    root = root.resolve()
    graph_path = root / "graphify-out" / "graph.json"
    if not graph_path.is_file():
        raise FileNotFoundError(f"graph file not found: {graph_path}")
    if depth < 1 or depth > 6:
        raise ValueError("--depth must be an integer from 1 to 6")
    note_installed_version()

    def ask():
        from networkx.readwrite import json_graph

        from graphify.paths import consumed_graph_rows, read_graph_json
        from graphify.serve import _QUERY_NO_MATCH, _query_graph_text

        raw = read_graph_json(graph_path)
        if "links" not in raw and "edges" in raw:
            raw = dict(raw, links=raw["edges"])
        rows = consumed_graph_rows(dict(raw, links=raw.get("links", [])))
        graph = json_graph.node_link_graph(rows, edges="links")
        graph._graphify_one_shot_query = graph.graph.get("_trigram_index") is None
        text = _query_graph_text(
            graph,
            question,
            mode="bfs",
            depth=depth,
            token_budget=budget,
            graph_path=str(graph_path),
            demote_docs=True,
        )
        matched = text != _QUERY_NO_MATCH and not text.startswith("No unique node match")
        return {
            "action": "query",
            "query_text": text,
            "source_files": cited_source_files(graph, text),
            "matched": matched,
        }

    return capture_library_stdout(ask)


def cited_source_files(graph, text: str) -> list[str]:
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for _, data in graph.nodes(data=True):
        raw = data.get("source_file")
        if not isinstance(raw, str) or not raw.strip():
            continue
        rel = raw.replace("\\", "/").lstrip("./")
        base = rel.rsplit("/", 1)[-1]
        if rel in text or (base and base in text):
            if rel not in seen:
                seen.add(rel)
                found.append(rel)
    return found


def note_installed_version() -> None:
    try:
        from importlib.metadata import version

        installed = version("graphifyy")
    except Exception:
        return
    if installed != PINNED_VERSION:
        print(
            f"graphify python client: installed graphifyy {installed}; this client is pinned to {PINNED_VERSION}",
            file=sys.stderr,
        )


def capture_library_stdout(fn):
    """Keep library prints off stdout so the JSON line is the only stdout.

    The Java runner reads the pipes after the process exits. A long extract log
    on either pipe can fill the buffer and stall the process, so success drops
    the captured text and failure keeps only a tail.
    """
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        try:
            return fn()
        except Exception as exc:
            leaked = buffer.getvalue().strip()
            if leaked:
                raise RuntimeError(leaked[-2000:]) from exc
            raise


if __name__ == "__main__":
    sys.exit(main())
