"""Reference solvers for the Graph tasks (path cost, topological order, one-step execution).

Everything here is plain, deterministic Python on top of graph.Graph. The answers the models are scored
against come from these functions, so they are cross-checked in test_tasks.py.

Tie-break rules (they are also written into every prompt that needs them). "VERTEX ORDER" is the natural
order printed in every prompt (A, B, ... or V1, V2, V10 ...):
    BFS       neighbours are visited in VERTEX ORDER
    Dijkstra  smallest distance first; equal distances -> first in VERTEX ORDER
    Prim      smallest weight first; equal -> outside vertex first in VERTEX ORDER, then tree vertex
    Kahn      of the ready vertices, the one first in VERTEX ORDER
"""
import math
import random

from graph import Graph

natural = Graph._natural_sort_key
EPS = 1e-9


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def vertices_of(graph):
    return sorted(graph.vertices, key=natural)


def out_neighbors(graph, vertex):
    """Vertices reachable over one edge (both directions for an undirected graph), in VERTEX ORDER."""
    return sorted(graph.adjacency[vertex], key=natural)


def predecessors(graph):
    preds = {v: set() for v in graph.vertices}
    for u, neighbors in graph.adjacency.items():
        for v in neighbors:
            preds[v].add(u)
    return preds


def fmt_num(x):
    """Number as written in prompts: 3, -2.5, 0.012 (at most 6 decimals, no trailing zeros), inf."""
    if x == math.inf:
        return "inf"
    x = round(float(x), 6)
    if x == int(x):
        return str(int(x))
    return f"{x:.6f}".rstrip("0").rstrip(".")


def density_label(graph, dag=False):
    return "dense" if (graph.is_dense_dag() if dag else graph.is_dense()) else "sparse"


def reachable_count(graph, start):
    seen, stack = {start}, [start]
    while stack:
        for w in graph.adjacency[stack.pop()]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen)


def pick_start(graph, rng):
    """A start vertex from which a good part of the graph is reachable (random among the best half)."""
    reach = {v: reachable_count(graph, v) for v in vertices_of(graph)}
    best = max(reach.values())
    pool = [v for v in vertices_of(graph) if reach[v] >= max(2, best / 2)]
    return rng.choice(pool)


# ----------------------------------------------------------------------------
# path cost
# ----------------------------------------------------------------------------

def path_check(graph, path):
    """{'valid', 'missing': [(u, v), ...] in path order, 'cost': sum of weights or None if not valid}."""
    missing, cost = [], 0.0
    for u, v in zip(path, path[1:]):
        weight = graph.adjacency[u].get(v)
        if weight is None:
            missing.append((u, v))
        else:
            cost += weight
    return {"valid": not missing, "missing": missing, "cost": None if missing else round(cost, 6)}


def extend_path(graph, rng, path, steps, budget=4000):
    """A valid continuation of `path` by exactly `steps` more edges without repeating a vertex (randomized
    depth-first search with backtracking). Returns the longer path, or None if none was found in `budget` tries."""
    work, used, tries = list(path), set(path), [budget]

    def dfs(remaining):
        if remaining == 0:
            return True
        options = [w for w in out_neighbors(graph, work[-1]) if w not in used]
        rng.shuffle(options)
        for w in options:
            tries[0] -= 1
            if tries[0] < 0:
                return False
            work.append(w)
            used.add(w)
            if dfs(remaining - 1):
                return True
            work.pop()
            used.discard(w)
        return False

    return work if dfs(steps) else None


def weights_kind(graph):
    """'integer' if every edge weight is a whole number, else 'decimal'."""
    return "integer" if all(float(w).is_integer() for _, _, w in graph.get_edge_list()) else "decimal"


def longest_path_edges(graph):
    """Number of edges on the longest path of a DAG."""
    preds = predecessors(graph)
    order = random_topological_order(graph, random.Random(0))
    depth = {v: 0 for v in order}
    for v in order:
        for p in preds[v]:
            depth[v] = max(depth[v], depth[p] + 1)
    return max(depth.values()) if depth else 0


def random_simple_path(graph, rng, length, start=None):
    """A valid simple path with `length` vertices (fewer if it gets stuck; None if shorter than 2)."""
    for _ in range(50):
        current = start or rng.choice(vertices_of(graph))
        path = [current]
        while len(path) < length:
            options = [w for w in out_neighbors(graph, path[-1]) if w not in path]
            if not options:
                break
            path.append(rng.choice(options))
        if len(path) >= min(length, 3) and len(path) >= 2:
            return path
    return None


# ----------------------------------------------------------------------------
# topological order / Kahn
# ----------------------------------------------------------------------------

def order_violations(graph, order):
    position = {v: i for i, v in enumerate(order)}
    return [(u, v) for u, v, _ in graph.get_edge_list() if position[u] > position[v]]


def random_topological_order(graph, rng):
    preds, remaining = predecessors(graph), set(graph.vertices)
    order = []
    while remaining:
        ready = sorted((v for v in remaining if not (preds[v] & remaining)), key=natural)
        v = rng.choice(ready)
        order.append(v)
        remaining.discard(v)
    return order


def kahn_ready(graph, removed):
    """Vertices not removed that have no incoming edge from a vertex that is not removed (VERTEX ORDER)."""
    preds, gone = predecessors(graph), set(removed)
    return sorted((v for v in graph.vertices if v not in gone and not (preds[v] - gone)), key=natural)


def kahn_step(graph, removed):
    """One step from the state `removed` (in order). None when nothing is ready."""
    ready = kahn_ready(graph, removed)
    if not ready:
        return None
    node = ready[0]
    after = kahn_ready(graph, list(removed) + [node])
    return {"ready": ready, "node": node, "newly_ready": [v for v in after if v not in ready],
            "removed": list(removed) + [node]}


def kahn_trace(graph):
    """The states before each step: list of `removed` lists."""
    states, removed = [], []
    while True:
        step = kahn_step(graph, removed)
        if step is None:
            return states
        states.append(list(removed))
        removed = step["removed"]


# ----------------------------------------------------------------------------
# BFS
# ----------------------------------------------------------------------------

def bfs_step(graph, queue, discovered):
    u = queue[0]
    added = [w for w in out_neighbors(graph, u) if w not in discovered]
    return {"dequeued": u, "added": added, "queue": list(queue[1:]) + added, "discovered": list(discovered) + added}


def bfs_trace(graph, start):
    """States before each step: list of (queue, discovered)."""
    states, queue, discovered = [], [start], [start]
    while queue:
        states.append((list(queue), list(discovered)))
        step = bfs_step(graph, queue, discovered)
        queue, discovered = step["queue"], step["discovered"]
    return states


# ----------------------------------------------------------------------------
# Dijkstra
# ----------------------------------------------------------------------------

def dijkstra_initial(graph, source):
    dist = {v: math.inf for v in graph.vertices}
    dist[source] = 0.0
    return dist, []


def dijkstra_step(graph, dist, visited):
    """One step. None when no unvisited vertex has a finite distance."""
    candidates = [v for v in vertices_of(graph) if v not in visited and dist[v] < math.inf]
    if not candidates:
        return None
    smallest = min(dist[v] for v in candidates)
    tied = [v for v in candidates if abs(dist[v] - smallest) <= EPS]
    node = tied[0]
    new_dist, updates, done = dict(dist), {}, set(visited) | {node}
    for w in out_neighbors(graph, node):
        if w in done:
            continue
        candidate = round(dist[node] + graph.adjacency[node][w], 6)
        if candidate < dist[w] - EPS:
            new_dist[w] = candidate
            updates[w] = candidate
    return {"node": node, "updates": updates, "tie": len(tied) > 1, "dist": new_dist, "visited": list(visited) + [node]}


def dijkstra_trace(graph, source):
    """States before each step: list of (dist, visited, step-result)."""
    states, (dist, visited) = [], dijkstra_initial(graph, source)
    while True:
        step = dijkstra_step(graph, dist, visited)
        if step is None:
            return states
        states.append((dist, visited, step))
        dist, visited = step["dist"], step["visited"]


# ----------------------------------------------------------------------------
# Prim
# ----------------------------------------------------------------------------

def prim_step(graph, in_tree):
    """The next edge as {'edge': (tree vertex, outside vertex), 'weight', 'tie'}. None when finished."""
    inside = set(in_tree)
    candidates = [(w, u, v) for u in in_tree for v, w in graph.adjacency[u].items() if v not in inside]
    if not candidates:
        return None
    smallest = min(c[0] for c in candidates)
    tied = [c for c in candidates if abs(c[0] - smallest) <= EPS]
    weight, u, v = min(tied, key=lambda c: (natural(c[2]), natural(c[1])))
    return {"edge": (u, v), "weight": weight, "tie": len(tied) > 1}


def prim_trace(graph, start):
    """States before each step: list of (in_tree in order added, tree_edges, step-result)."""
    states, in_tree, edges = [], [start], []
    while True:
        step = prim_step(graph, in_tree)
        if step is None:
            return states
        states.append((list(in_tree), list(edges), step))
        in_tree.append(step["edge"][1])
        edges.append(step["edge"])
