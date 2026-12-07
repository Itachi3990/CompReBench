"""Generate the graph coloring dataset: graph_coloring/graphs.jsonl.

60 undirected, weighted graphs, at most 50 vertices:
    3 size tiers  x  2 density classes  x  10 graphs
    small  : 6-10 vertices
    medium : 11-25 vertices
    large  : 26-50 vertices (the last large graph of each density has exactly 50)
    sparse : edge density < 0.5      (average degree about 2-3.6)
    dense  : edge density 0.5-0.6    (same 50% threshold as Graph.is_dense)

Known chromatic number, by construction
---------------------------------------
Each graph has a hidden partition of its vertices into k groups, and edges are
only drawn between different groups. Coloring every group with its own color is
therefore a proper k-coloring, so chi <= k. One vertex of every group is joined
to one vertex of every other group, which plants a k-clique; a k-clique needs k
colors, so chi >= k. Together, chi = k exactly. The clique is stored as the
witness and both facts are re-checked before writing.

    sparse graphs: k = 3
    dense graphs : k cycles 3, 4, 5 (capped at n // 2 for the smallest graphs)

Color lists: half of the graphs ("tight") get exactly k colors, the other half
("loose") get k + 1. Colors are the first entries of COLOR_PALETTE (Red, Green,
Blue, Yellow, Purple, Orange). The stored reference coloring is a complete,
proper coloring that uses only colors from the list.

Edge weights are random integers 1-20. They do not affect coloring at all; the
task scripts use them to test whether a model ignores irrelevant information.

Vertex names are V1..Vn. The planted groups are scattered over the names with a
seeded shuffle, so the numbering does not reveal the structure.

Deterministic: every graph uses random.Random(f"{SEED}:{graph_id}"). Rerunning
rewrites the same file.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_coloring import COLOR_PALETTE, GraphColoring  # noqa: E402

SEED = 2028
OUT = Path(__file__).resolve().parent.parent / "Datasets" / "graph_coloring" / "graphs.jsonl"
GRAPHS_PER_CELL = 10
TIERS = [("small", 6, 10), ("medium", 11, 25), ("large", 26, 50)]
DENSITIES = ["sparse", "dense"]
SPARSE_AVG_DEGREE = {"small": (2.0, 2.8), "medium": (2.2, 3.6), "large": (2.2, 3.6)}
DENSE_DENSITY = (0.50, 0.60)
DENSE_K_CYCLE = [3, 4, 5]
WEIGHT_RANGE = (1, 20)


def vertex_counts(lo: int, hi: int, count: int) -> list:
    """``count`` sizes spread evenly from lo to hi (both included)."""
    return [lo + round(i * (hi - lo) / (count - 1)) for i in range(count)]


def build_graph(graph_id: str, tier: str, density_label: str, n: int, k: int,
                num_colors: int) -> dict:
    rng = random.Random(f"{SEED}:{graph_id}")
    names = [f"V{i}" for i in range(1, n + 1)]
    order = names[:]
    rng.shuffle(order)
    group = {v: i % k for i, v in enumerate(order)}      # balanced groups
    clique = order[:k]                                   # one vertex from each group

    def pair(a, b):
        return (a, b) if int(a[1:]) < int(b[1:]) else (b, a)

    edges = {pair(a, b) for i, a in enumerate(clique) for b in clique[i + 1:]}
    # Spanning tree (connected graph): each vertex joins an earlier vertex of another group.
    for i in range(1, n):
        v = order[i]
        earlier = [u for u in order[:i] if group[u] != group[v]]
        edges.add(pair(v, rng.choice(earlier)))

    total_pairs = n * (n - 1) // 2
    if density_label == "sparse":
        lo, hi = SPARSE_AVG_DEGREE[tier]
        target = round(rng.uniform(lo, hi) * n / 2)
        target = min(target, (total_pairs - 1) // 2)       # keep density < 0.5
    else:
        target = round(rng.uniform(*DENSE_DENSITY) * total_pairs)
        target = max(target, -(-total_pairs // 2))         # keep density >= 0.5
    cross = [pair(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if group[a] != group[b] and pair(a, b) not in edges]
    rng.shuffle(cross)
    while len(edges) < target and cross:
        edges.add(cross.pop())

    colors = COLOR_PALETTE[:num_colors]
    perm = colors[:k]
    rng.shuffle(perm)                                    # group i -> color perm[i]
    coloring = {v: perm[group[v]] for v in names}
    if num_colors > k:                                   # loose: use the spare color somewhere
        spare = colors[k]
        nbrs = {v: set() for v in names}
        for a, b in edges:
            nbrs[a].add(b)
            nbrs[b].add(a)
        movable = [v for v in order if v not in clique]
        rng.shuffle(movable)
        for v in movable[:max(1, n // 6)]:
            if all(coloring[u] != spare for u in nbrs[v]):
                coloring[v] = spare

    # sorted first: iterating a set of strings is not reproducible between runs
    weighted = [[a, b, rng.randint(*WEIGHT_RANGE)]
                for a, b in sorted(edges, key=lambda e: (int(e[0][1:]), int(e[1][1:])))]
    return {
        "graph_id": graph_id,
        "tier": tier,
        "density_label": density_label,
        "num_vertices": n,
        "num_edges": len(weighted),
        "density": round(len(weighted) / total_pairs, 4),
        "chromatic_number": k,
        "clique": sorted(clique, key=lambda v: int(v[1:])),
        "num_colors": num_colors,
        "color_budget": "tight" if num_colors == k else "loose",
        "vertices": names,
        "edges": weighted,
        "colors": colors,
        "reference_coloring": coloring,
    }


def verify(record: dict) -> GraphColoring:
    """Re-check every claim of the record independently of how it was built."""
    g = GraphColoring.from_record(record)          # also checks the reference coloring
    n, k = record["num_vertices"], record["chromatic_number"]
    assert g.num_vertices == n <= 50 and g.num_edges == record["num_edges"]
    assert set(g.reference_coloring.values()) <= set(g.colors)
    edge_set = {(a, b) for a, b, _ in g.edges}
    clique = record["clique"]
    assert len(clique) == k == len(set(clique))
    for i, a in enumerate(clique):                  # chi >= k: the witness is a clique
        for b in clique[i + 1:]:
            assert (a, b) in edge_set or (b, a) in edge_set, (record["graph_id"], a, b)
    # chi <= k: some proper coloring uses only k colors (the planted groups)
    assert len(set(g.reference_coloring.values())) <= k or record["color_budget"] == "loose"
    assert g.is_k_colorable(k)
    assert record["num_colors"] in (k, k + 1) and record["num_colors"] <= len(COLOR_PALETTE)
    assert g.is_dense == (record["density_label"] == "dense"), record["graph_id"]
    if record["density_label"] == "dense":
        assert 0.5 <= g.density <= 0.62
    # connected
    seen, stack = {g.vertices[0]}, [g.vertices[0]]
    while stack:
        for u in g.neighbors(stack.pop()):
            if u not in seen:
                seen.add(u)
                stack.append(u)
    assert len(seen) == n, f"{record['graph_id']} is not connected"
    assert all(1 <= w <= 20 for *_, w in g.edges)
    return g


def main():
    records = []
    for tier, lo, hi in TIERS:
        for density_label in DENSITIES:
            for i, n in enumerate(vertex_counts(lo, hi, GRAPHS_PER_CELL)):
                if density_label == "sparse":
                    k = 3
                else:
                    k = min(DENSE_K_CYCLE[i % len(DENSE_K_CYCLE)], max(3, n // 2))
                num_colors = k if i % 2 == 0 else k + 1
                gid = f"gc_{tier}_{density_label}_{i + 1:02d}"
                rec = build_graph(gid, tier, density_label, n, k, num_colors)
                verify(rec)
                records.append(rec)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Wrote {len(records)} graphs to {OUT}")
    print(f"{'graph_id':<24} {'n':>3} {'m':>4} {'density':>8} {'chi':>4} {'colors':>7}")
    for r in records:
        print(f"{r['graph_id']:<24} {r['num_vertices']:>3} {r['num_edges']:>4} "
              f"{r['density']:>8.3f} {r['chromatic_number']:>4} {r['num_colors']:>4} ({r['color_budget']})")


if __name__ == "__main__":
    main()
