"""Builds the task instances in Graph/Instances/ (one JSON file per task) with a fixed seed.

    python Graph/make_task_instances.py

An instance is one question about one graph: the graph file, the candidate/state shown to the model, and the
correct answer computed by algorithms.py. Saving them means every model is asked exactly the same questions.
Run make_task_graphs.py first (the topological-order, Dijkstra, Prim and Kahn tasks use Task graphs/).

    Instances/path_cost.json          Graph samples (all graphs with <= 40 vertices): per graph and per length class
                                      (short 3-5 edges, medium 6-9, long 10-20; only as long as the graph allows)
                                      one valid path and one invalid path of the same length. Invalid paths have a
                                      missing edge, an edge used against its direction, or two missing edges, and the
                                      first defect lies in the first, middle or last third of the path (rotated)
    Instances/topological_order.json  Task graphs/dag: per graph ORDERS_VALID valid orders and ORDERS_INVALID
                                      invalid ones (two endpoints swapped, or one vertex moved to the front/back)
    Instances/one_step.json           one step of BFS (Graph samples), Dijkstra (Task graphs/clean), Prim
                                      (Task graphs/clean/undirected) and Kahn (Task graphs/dag): per graph
                                      STATES_PER_GRAPH states taken early / middle / late in the run
"""
import json
import random
import sys
from pathlib import Path

import algorithms as alg
from graph import Graph

BASE_DIR = Path(__file__).resolve().parent
INSTANCES_DIR = BASE_DIR / "Instances"
MAX_VERTICES = 40
SEED = 42
LENGTH_CLASSES = {"short": (3, 5), "medium": (6, 9), "long": (10, 20)}     # edges in a path
POSITIONS = ("early", "middle", "late")        # where in the path the first missing edge lies
ORDERS_VALID = 2
ORDERS_INVALID = 2
STATES_PER_GRAPH = 3

natural = Graph._natural_sort_key


def graphs_in(folder):
    """(file name, Graph) for the graphs of a folder under Graph/ with at most MAX_VERTICES vertices."""
    for path in sorted((BASE_DIR / folder).glob("graph_*.txt")):
        graph = Graph.from_file(str(path))
        if graph.get_number_of_vertices() <= MAX_VERTICES:
            yield path.name, graph


def common(task, folder, name, graph, dag=False):
    return {"graph_set": folder, "graph_file": name, "directed": graph.is_directed(),
            "n": graph.get_number_of_vertices(), "m": graph.get_number_of_edges(),
            "density": alg.density_label(graph, dag=dag)}


def pairs(edges):
    return [list(e) for e in edges]


# ----------------------------------------------------------------------------
# path cost
# ----------------------------------------------------------------------------

def non_edge_targets(graph, last, used, kind):
    """Vertices z (not used yet) such that the step last -> z is missing; for 'wrong_direction' the edge
    z -> last must exist (so the step is only wrong because of its direction)."""
    out = []
    for z in alg.vertices_of(graph):
        if z in used or graph.adjacency[last].get(z) is not None:
            continue
        reverse = graph.adjacency[z].get(last) is not None
        if kind == "wrong_direction" and not reverse:
            continue
        if kind != "wrong_direction" and graph.is_directed() and reverse:
            continue                      # keep 'missing_edge' / 'two_breaks' free of direction effects
        out.append(z)
    return out


def break_steps(edges, position):
    """The steps (0-based edge numbers) of a path with `edges` edges that lie in its first / middle / last third."""
    c1, c2 = -(-edges // 3), -(-2 * edges // 3)
    return list(range(0, c1) if position == "early" else range(c1, c2) if position == "middle" else range(c2, edges))


def make_valid_path(graph, rng, edges):
    for _ in range(40):
        path = alg.extend_path(graph, rng, [rng.choice(alg.vertices_of(graph))], edges)
        if path:
            return path
    return None


def make_invalid_path(graph, rng, kind, edges, position):
    """A path with `edges` edges whose FIRST missing edge lies in the given third of the path."""
    breaks = 2 if kind == "two_breaks" else 1
    for _ in range(80):
        steps = break_steps(edges, position)
        if not steps:
            return None
        p = rng.choice(steps)                                    # the step p -> p+1 is missing
        prefix = alg.extend_path(graph, rng, [rng.choice(alg.vertices_of(graph))], p)
        if prefix is None:
            continue
        targets = non_edge_targets(graph, prefix[-1], set(prefix), kind)
        if not targets:
            continue
        path = prefix + [rng.choice(targets)]
        if breaks == 2:
            if p + 2 > edges - 1:
                continue
            q = rng.randint(p + 2, edges - 1)                    # the second missing step
            path = alg.extend_path(graph, rng, path, q - (p + 1))
            targets = non_edge_targets(graph, path[-1], set(path), kind) if path else []
            if not targets:
                continue
            path.append(rng.choice(targets))
        path = alg.extend_path(graph, rng, path, edges - (len(path) - 1))
        if path is None:
            continue
        missing = alg.path_check(graph, path)["missing"]
        if len(missing) == breaks and path.index(missing[0][0]) == p:
            return path
    return None


def path_instances():
    items, invalid_made = [], 0
    for folder in ("Graph samples/directed", "Graph samples/undirected"):
        for index, (name, graph) in enumerate(graphs_in(folder)):
            rng = random.Random(f"{SEED}-path-{folder}-{name}")
            n = graph.get_number_of_vertices()
            kinds = ["missing_edge", "wrong_direction", "two_breaks"] if graph.is_directed() else ["missing_edge", "two_breaks"]
            made = []
            for length_class, (low, high) in LENGTH_CLASSES.items():
                high = min(high, n - 1)                          # a simple path has at most n-1 edges
                if low > high:
                    continue
                edges = rng.randint(low, high)
                valid = None
                for tries in range(edges - low + 1):             # a shorter path if none this long is found
                    valid = make_valid_path(graph, rng, edges - tries)
                    if valid:
                        break
                if valid:
                    made.append((length_class, "valid", None, valid))
                    edges = len(valid) - 1                       # same length for the invalid twin
                for _ in range(len(kinds)):                      # rotate kind and defect position over all instances
                    kind, position = kinds[invalid_made % len(kinds)], POSITIONS[(invalid_made // len(kinds)) % 3]
                    invalid_made += 1
                    path = make_invalid_path(graph, rng, kind, edges, position)
                    if path:
                        made.append((length_class, kind, position, path))
                        break
            for number, (length_class, kind, position, path) in enumerate(made, 1):
                check = alg.path_check(graph, path)
                items.append({"id": f"path_cost/{folder.split('/')[-1]}/{name}/{number}",
                              **common("path_cost", folder, name, graph),
                              "length_class": length_class, "edges": len(path) - 1, "kind": kind,
                              "defect_position": position, "path": path,
                              "expected": {"valid": check["valid"], "missing": pairs(check["missing"]),
                                           "cost": check["cost"]}})
    return items


# ----------------------------------------------------------------------------
# topological order
# ----------------------------------------------------------------------------

def make_invalid_order(graph, rng, kind):
    order = alg.random_topological_order(graph, rng)
    edges = [(u, v) for u, v, _ in graph.get_edge_list()]
    if not edges:
        return None, None
    for _ in range(40):
        candidate, label = list(order), kind
        if kind == "swap_edge":
            u, v = rng.choice(edges)
            i, j = candidate.index(u), candidate.index(v)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        else:
            if rng.random() < 0.5:
                with_in = [v for _, v in edges]
                v = rng.choice(with_in)
                candidate.remove(v)
                candidate.insert(0, v)
                label = "move_to_front"
            else:
                with_out = [u for u, _ in edges]
                u = rng.choice(with_out)
                candidate.remove(u)
                candidate.append(u)
                label = "move_to_back"
        if alg.order_violations(graph, candidate):
            return candidate, label
    return None, None


def topological_instances():
    items, folder = [], "Task graphs/dag"
    for name, graph in graphs_in(folder):
        rng = random.Random(f"{SEED}-topo-{name}")
        made, seen = [], set()
        for _ in range(ORDERS_VALID * 5):
            if len([m for m in made if m[0] == "valid"]) >= ORDERS_VALID:
                break
            order = alg.random_topological_order(graph, rng)
            if tuple(order) not in seen:
                seen.add(tuple(order))
                made.append(("valid", order))
        for kind in ["swap_edge", "move_vertex"][:ORDERS_INVALID]:
            order, label = make_invalid_order(graph, rng, kind)
            if order:
                made.append((label, order))
        for number, (kind, order) in enumerate(made, 1):
            violated = alg.order_violations(graph, order)
            items.append({"id": f"topological_order/dag/{name}/{number}", **common("topo", folder, name, graph, dag=True),
                          "kind": kind, "order": order,
                          "expected": {"valid": not violated, "violated": pairs(violated)}})
    return items


# ----------------------------------------------------------------------------
# one-step execution
# ----------------------------------------------------------------------------

def choose_states(count_states, ties, rng):
    """Indices of the states to ask about: early / middle / late, never the trivial first state if avoidable.
    If some states have ties (equal smallest values) and none was chosen, the middle pick becomes a tie state."""
    pool = list(range(1, count_states)) or [0]
    chosen = []
    for q in (0.25, 0.5, 0.75)[:STATES_PER_GRAPH]:
        index = pool[min(len(pool) - 1, int(q * len(pool)))]
        if index not in chosen:
            chosen.append(index)
    tie_states = [i for i in pool if ties[i]]
    if tie_states and not any(ties[i] for i in chosen):
        middle = chosen[len(chosen) // 2]
        chosen[len(chosen) // 2] = min(tie_states, key=lambda i: abs(i - middle))
    return sorted(set(chosen))


def dist_json(dist):
    return {v: ("inf" if d == float("inf") else d) for v, d in sorted(dist.items(), key=lambda kv: natural(kv[0]))}


def one_step_instances():
    items = []

    def add(algorithm, folder, name, graph, k, total, tie, state, expected, dag=False):
        items.append({"id": f"one_step/{algorithm}/{folder.replace('Task graphs/', 'tg/').replace('Graph samples/', 'gs/')}/{name}/{k}",
                      "algorithm": algorithm, **common("one_step", folder, name, graph, dag=dag),
                      "step": k, "total_steps": total, "tie": tie, "state": state, "expected": expected})

    for folder in ("Graph samples/directed", "Graph samples/undirected"):          # BFS
        for name, graph in graphs_in(folder):
            rng = random.Random(f"{SEED}-bfs-{folder}-{name}")
            start = alg.pick_start(graph, rng)
            states = alg.bfs_trace(graph, start)
            for k in choose_states(len(states), [False] * len(states), rng):
                queue, discovered = states[k]
                step = alg.bfs_step(graph, queue, discovered)
                add("bfs", folder, name, graph, k, len(states), False,
                    {"start": start, "queue": queue, "discovered": discovered},
                    {"dequeued": step["dequeued"], "added": step["added"], "queue": step["queue"]})

    for folder in ("Task graphs/clean/directed", "Task graphs/clean/undirected"):  # Dijkstra
        for name, graph in graphs_in(folder):
            rng = random.Random(f"{SEED}-dijkstra-{folder}-{name}")
            source = alg.pick_start(graph, rng)
            states = alg.dijkstra_trace(graph, source)
            for k in choose_states(len(states), [s[2]["tie"] for s in states], rng):
                dist, visited, step = states[k]
                add("dijkstra", folder, name, graph, k, len(states), step["tie"],
                    {"source": source, "dist": dist_json(dist), "visited": visited},
                    {"node": step["node"], "updates": step["updates"]})

    folder = "Task graphs/clean/undirected"                                         # Prim
    for name, graph in graphs_in(folder):
        rng = random.Random(f"{SEED}-prim-{name}")
        start = rng.choice(alg.vertices_of(graph))
        states = alg.prim_trace(graph, start)
        for k in choose_states(len(states), [s[2]["tie"] for s in states], rng):
            in_tree, tree_edges, step = states[k]
            add("prim", folder, name, graph, k, len(states), step["tie"],
                {"start": start, "in_tree": in_tree, "tree_edges": pairs(tree_edges)},
                {"edge": list(step["edge"]), "weight": step["weight"]})

    folder = "Task graphs/dag"                                                      # Kahn
    for name, graph in graphs_in(folder):
        rng = random.Random(f"{SEED}-kahn-{name}")
        states = alg.kahn_trace(graph)
        steps = [alg.kahn_step(graph, removed) for removed in states]
        for k in choose_states(len(states), [len(s["ready"]) > 1 for s in steps], rng):
            step = steps[k]
            add("kahn", folder, name, graph, k, len(states), len(step["ready"]) > 1,
                {"removed": states[k], "ready": step["ready"]},
                {"node": step["node"], "newly_ready": step["newly_ready"]}, dag=True)
    return items


# ----------------------------------------------------------------------------

def summary(items, key):
    from collections import Counter
    return dict(Counter(i[key] for i in items))


def main():
    INSTANCES_DIR.mkdir(exist_ok=True)
    for task, builder in (("path_cost", path_instances), ("topological_order", topological_instances),
                          ("one_step", one_step_instances)):
        items = builder()
        document = {"seed": SEED, "max_vertices": MAX_VERTICES, "count": len(items), "instances": items}
        (INSTANCES_DIR / f"{task}.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        kind_key = "algorithm" if task == "one_step" else "kind"
        print(f"{task:<18}{len(items):>5} instances   {summary(items, kind_key)}   {summary(items, 'density')}")
    print(f"Wrote {INSTANCES_DIR}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
