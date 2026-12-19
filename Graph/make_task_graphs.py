"""Builds Graph/Task graphs/ from Graph/Graph samples/ (graphs with at most MAX_VERTICES vertices).

Some tasks (topological order, Dijkstra, spanning tree, s-t cut) need graphs with special properties
that many samples do not have, so each such sample is turned into a "task graph" by a fixed,
seeded recipe. Nothing in Graph samples/ is changed. Run:  python Graph/make_task_graphs.py

  Task graphs/dag/graph_XX.txt                  from directed/graph_XX
      Directed acyclic graphs, for topological-order tasks. Self-loops are removed, then every edge is
      turned to point forward in a hidden random vertex order (so the answer is not simply A, B, C ...).
      Two opposite edges between the same pair merge into one (the one from the natural-order-first
      vertex keeps its weight). Weights are kept as they are.
  Task graphs/clean/directed/graph_XX.txt       from directed/graph_XX
  Task graphs/clean/undirected/graph_XX.txt     from undirected/graph_XX
      Non-negative weights (absolute values), no self-loops, one connected piece (the largest connected
      piece is kept; directed graphs are connected when edge directions are ignored). For Dijkstra,
      spanning-tree and s-t cut tasks.
  Task graphs/manifest.json
      For every file: its source sample, what was changed, vertices/edges, density and the dense/sparse
      label. Density is the usual one (Graph.is_dense) except for dag/, which uses Graph.is_dense_dag
      (edges / (n(n-1)/2)), because a DAG can never reach half of n(n-1).
"""
import json
import random
import sys
from pathlib import Path

from graph import Graph

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "Graph samples"
OUTPUT_DIR = BASE_DIR / "Task graphs"
MAX_VERTICES = 40        # the whole Graph benchmark stays within this size
MIN_CLEAN_VERTICES = 4   # a clean graph that shrinks below this is dropped
SEED = 42

natural = Graph._natural_sort_key


def sorted_edges(graph):
    """Every edge once as (u, v, weight), in a fixed order (an undirected edge is listed once)."""
    edges, seen = [], set()
    for u in sorted(graph.vertices, key=natural):
        for v in sorted(graph.adjacency[u], key=natural):
            if not graph.directed:
                pair = tuple(sorted((u, v), key=natural))
                if pair in seen:
                    continue
                seen.add(pair)
            edges.append((u, v, graph.adjacency[u][v]))
    return edges


def make_dag(graph, rng):
    """Directed sample -> DAG. Returns (new graph, what was changed)."""
    order = sorted(graph.vertices, key=natural)
    shuffled = order[:]
    rng.shuffle(shuffled)
    rank = {vertex: i for i, vertex in enumerate(shuffled)}
    kept, loops, reversed_edges, merged = {}, 0, 0, 0
    for u, v, weight in sorted_edges(graph):
        if u == v:
            loops += 1
            continue
        a, b = (u, v) if rank[u] < rank[v] else (v, u)
        reversed_edges += (a, b) != (u, v)
        if (a, b) in kept:
            merged += 1
            continue
        kept[(a, b)] = weight
    dag = Graph(vertices=order, edges=[(a, b, w) for (a, b), w in kept.items()], directed=True)
    return dag, {"self_loops_removed": loops, "edges_reversed": reversed_edges, "edges_merged": merged}


def make_clean(graph):
    """Any sample -> non-negative weights, no self-loops, largest connected piece. None if it shrinks too much."""
    components = graph.get_connected_components()
    keep = set(components[0])
    if len(keep) < MIN_CLEAN_VERTICES:
        return None, {}
    edges = [(u, v, abs(w)) for u, v, w in sorted_edges(graph) if u != v and u in keep and v in keep]
    clean = Graph(vertices=sorted(keep, key=natural), edges=edges, directed=graph.directed)
    return clean, {"self_loops_removed": sum(1 for u, v, _ in sorted_edges(graph) if u == v),
                   "negative_weights_made_positive": sum(1 for _, _, w in sorted_edges(graph) if w < 0),
                   "vertices_dropped": graph.get_number_of_vertices() - len(keep)}


def describe(graph, dag=False):
    dense = graph.is_dense_dag() if dag else graph.is_dense()
    return {"vertices": graph.get_number_of_vertices(), "edges": graph.get_number_of_edges(),
            "density": round(graph.get_density(relative_to_dag=dag), 4), "label": "dense" if dense else "sparse"}


def sample_files(kind):
    for path in sorted((SAMPLES_DIR / kind).glob("graph_*.txt")):
        graph = Graph.from_file(str(path))
        if graph.get_number_of_vertices() <= MAX_VERTICES:
            yield path, graph


def verify(path, expected):
    """Reload a written file and check the promise its folder makes."""
    graph = Graph.from_file(str(path))
    assert graph.is_directed() == expected["directed"], path
    if expected["set"] == "dag":
        assert graph.is_acyclic() and not graph.has_self_loops(), path
    else:
        assert not graph.has_negative_weights() and not graph.has_self_loops() and graph.is_connected(), path
    return graph


def main():
    if OUTPUT_DIR.exists():
        for old in OUTPUT_DIR.rglob("graph_*.txt"):
            old.unlink()            # remove stale files only; the folder itself is kept
    manifest = {"seed": SEED, "max_vertices": MAX_VERTICES, "files": {}}

    jobs = [("dag", "directed", "dag"), ("clean", "directed", "clean/directed"), ("clean", "undirected", "clean/undirected")]
    for task_set, kind, folder in jobs:
        (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)
        counts = {"dense": 0, "sparse": 0}
        skipped = []
        for path, graph in sample_files(kind):
            rng = random.Random(f"{SEED}-{kind}-{path.name}")
            new, changes = make_dag(graph, rng) if task_set == "dag" else make_clean(graph)
            if new is None:
                skipped.append(path.name)
                continue
            target = OUTPUT_DIR / folder / path.name
            target.write_text(new.to_file_text(), encoding="utf-8", newline="\n")
            reloaded = verify(target, {"directed": kind == "directed", "set": task_set})
            info = describe(reloaded, dag=task_set == "dag")
            counts[info["label"]] += 1
            manifest["files"][f"{folder}/{path.name}"] = {
                "source": f"{kind}/{path.name}", "source_vertices": graph.get_number_of_vertices(),
                "source_label": "dense" if graph.is_dense() else "sparse", **info, "changes": changes}
        print(f"{folder:<18} {sum(counts.values()):>2} graphs: {counts['dense']} dense, {counts['sparse']} sparse"
              + (f"   (dropped, too small after cleaning: {', '.join(skipped)})" if skipped else ""))

    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest['files'])} graphs and manifest.json to {OUTPUT_DIR}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
