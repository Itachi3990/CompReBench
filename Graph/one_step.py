"""One-step execution: given the state of an algorithm halfway through its run, do exactly ONE step.

Four algorithms (the instance says which; every prompt states the rules and the tie-break rule in full):
    bfs       Breadth-first search.  State: QUEUE and VISITED.
              Answer  DEQUEUED: V3   and   NEXT_QUEUE: [V5, V7]
    dijkstra  Dijkstra's shortest paths.  State: DISTANCES (inf = not reached yet) and VISITED.
              Answer  NEXT_NODE: V4   and   UPDATED_DISTANCES: {"V7": 12.5}   (only the ones that change)
    prim      Prim's minimum spanning tree.  State: IN_TREE and TREE_EDGES.
              Answer  NEXT_EDGE: V3-V8 (tree vertex first)   and   EDGE_WEIGHT: 0.05
    kahn      Kahn's topological sort.  State: REMOVED_SO_FAR and READY.
              Answer  NEXT_VERTEX: V4   and   NEWLY_READY: [V9]   (vertices that become ready after the removal)

Score out of 100 = choice part + detail part:
    bfs 30 + 70 (queue: 50 members, 20 exact order)  dijkstra 40 + 60 (entries: correct / larger of the two sizes)
    prim 70 + 30 (either vertex order)               kahn 40 + 60 (vertices: correct / larger of the two sizes)

Instances (Instances/one_step.json): per graph three states taken early, in the middle and late in a run.
    bfs       Graph samples (directed and undirected, <= 40 vertices)
    dijkstra  Task graphs/clean (non-negative weights, connected)
    prim      Task graphs/clean/undirected
    kahn      Task graphs/dag
States where a tie-break matters are included on purpose ("Has Tie" in the CSV). Every state is also
tagged (Progress, Frontier Size, Result Size, Trap, Weights, ...) so the summary can compare the algorithms
and the difficulty of the states; see traps() for the algorithm-specific traps.

    python Graph/one_step.py [--limit N]     send the prompts to the SLM set in structure.py
(LLMs: python Graph/claude.py --parts one_step    and    python Graph/gpt.py --parts one_step)
"""
import math

import algorithms as alg
import task_runner as tr

NAME = "one_step"
EXTRA_FIELDS = ["Algorithm", "Step", "Total Steps", "Progress", "Has Tie", "Frontier Size", "Result Size", "Trap",
                "Weights", "Expected Choice", "Expected Detail"]
PARSED_FIELDS = ["Predicted Choice", "Predicted Detail"]
STRATA = ("Algorithm", "Density", "Size")      # groups that tr.fair_sample() draws from equally
SCORE_PARTS = [("Choice Score", None), ("Detail Score", None)]      # the split differs per algorithm (see above)
# Comparisons in the summary (always per algorithm, because the algorithms are scored differently):
# early vs middle vs late in the run, size and density, ties, how large the frontier is (queue length /
# candidate vertices / candidate edges / ready vertices), how many things change in the step, and the
# algorithm-specific trap (see traps() below).
SUMMARY_GROUPS = ["Algorithm", ("Algorithm", "Progress"), ("Algorithm", "Size"), ("Algorithm", "Density"),
                  ("Algorithm", "Graph Type"), ("Algorithm", "Has Tie"), ("Algorithm", "Frontier Size"),
                  ("Algorithm", "Result Size"), ("Algorithm", "Trap"), ("Algorithm", "Weights"), ("Size", "Density")]
SPLIT = {"bfs": (30, 70), "dijkstra": (40, 60), "prim": (70, 30), "kahn": (40, 60)}

VERTEX_LIST = lambda vs: "[" + ", ".join(vs) + "]"


def edge_rule(inst):
    if inst["directed"]:
        return "Edges are directed: an edge U -> V can only be used from U to V, never from V to U."
    return "Edges are undirected: an edge between U and V can be used in both directions."


def build_question(inst, graph):
    s, name = inst["state"], inst["algorithm"]
    if name == "bfs":
        return f"""Run breadth-first search (BFS) from the start vertex {s['start']}. {edge_rule(inst)}
One step: take the vertex at the FRONT of the queue, look at its neighbours in VERTEX ORDER, and add every neighbour that is not VISITED yet to the BACK of the queue (in that order), marking it visited. A vertex is marked visited at the moment it is added to the queue. A self-loop changes nothing.
CURRENT STATE:
QUEUE (front first): {VERTEX_LIST(s['queue'])}
VISITED: {VERTEX_LIST(s['discovered'])}
Perform exactly ONE step and answer with exactly these two lines:
DEQUEUED: the vertex taken from the front of the queue
NEXT_QUEUE: the queue after the step, front first, written like [A, B] (or [] if it is empty)
Example for a different graph with edges A -> B, A -> C, B -> D, start A, current state QUEUE [A], VISITED [A]:
DEQUEUED: A
NEXT_QUEUE: [B, C]
This example only demonstrates the format. Do NOT copy its values; answer for the actual graph and state above.
"""
    if name == "dijkstra":
        dist = ", ".join(f'"{v}": {"inf" if d == "inf" else alg.fmt_num(d)}' for v, d in s["dist"].items())
        return f"""Run Dijkstra's shortest-path algorithm from the source vertex {s['source']}. {edge_rule(inst)}
One step:
(1) Among the vertices that are NOT visited and have a finite distance, choose the one with the smallest distance. If several have the same smallest distance, choose the one that comes first in VERTEX ORDER. Mark it visited.
(2) For every edge from that vertex to a vertex that is NOT visited: the new distance is (distance of the chosen vertex + edge weight). If it is STRICTLY smaller than the neighbour's current distance, the neighbour's distance changes to it.
CURRENT STATE:
DISTANCES: {{{dist}}}
VISITED: {VERTEX_LIST(s['visited'])}
Perform exactly ONE step and answer with exactly these two lines:
NEXT_NODE: the vertex chosen in (1)
UPDATED_DISTANCES: a dictionary with ONLY the distances that changed in (2), like {{"B": 3.5}}, or {{}} if none changed
Example for a different graph with edges A -> B (weight 3.5), A -> C (weight 1), source A, current state DISTANCES {{"A": 0, "B": inf, "C": inf}}, VISITED []:
NEXT_NODE: A
UPDATED_DISTANCES: {{"B": 3.5, "C": 1}}
This example only demonstrates the format. Do NOT copy its values; answer for the actual graph and state above.
"""
    if name == "prim":
        edges = ", ".join(f"{u}-{v}" for u, v in s["tree_edges"])
        return f"""Run Prim's minimum-spanning-tree algorithm from the start vertex {s['start']}. The graph is undirected.
One step: among all edges that have exactly ONE endpoint in the tree (IN_TREE) and the other endpoint outside it, choose the one with the smallest weight. If several have the same smallest weight, choose the one whose OUTSIDE vertex comes first in VERTEX ORDER; if still tied, the one whose TREE vertex comes first in VERTEX ORDER. Add that edge (and its outside vertex) to the tree.
CURRENT STATE:
IN_TREE: {VERTEX_LIST(s['in_tree'])}
TREE_EDGES: [{edges}]
Perform exactly ONE step and answer with exactly these two lines:
NEXT_EDGE: the chosen edge written as TREEVERTEX-OUTSIDEVERTEX, like B-D
EDGE_WEIGHT: the weight of that edge
Example for a different graph with edges A-B (weight 2), A-C (weight 5), B-C (weight 1), start A, current state IN_TREE [A, B], TREE_EDGES [A-B]:
NEXT_EDGE: B-C
EDGE_WEIGHT: 1
This example only demonstrates the format. Do NOT copy its values; answer for the actual graph and state above.
"""
    return f"""Run Kahn's topological-sort algorithm. The graph is directed and acyclic.
A vertex is READY if it has not been removed yet and has no incoming edge from a vertex that has not been removed yet.
One step: remove the READY vertex that comes first in VERTEX ORDER and append it to the order. Then some vertices may become ready because their last incoming edge came from the removed vertex.
CURRENT STATE:
REMOVED_SO_FAR (in order): {VERTEX_LIST(s['removed'])}
READY: {VERTEX_LIST(s['ready'])}
Perform exactly ONE step and answer with exactly these two lines:
NEXT_VERTEX: the vertex removed in this step
NEWLY_READY: the vertices that become ready because of this removal, in VERTEX ORDER, written like [C, D] (or [] if none)
Example for a different graph with edges A -> C, B -> C, C -> D, current state REMOVED_SO_FAR [], READY [A, B]:
NEXT_VERTEX: A
NEWLY_READY: []
This example only demonstrates the format. Do NOT copy its values; answer for the actual graph and state above.
"""


def count_bucket(x):
    return "0" if x == 0 else "1" if x == 1 else "2-3" if x <= 3 else "4-9" if x <= 9 else "10+"


def traps(inst, graph):
    """(frontier size, size of the result, trap) of the state. The trap is a feature of the state that makes
    the step easy to get wrong ('none' if there is no such feature):
      bfs       self-loop: the dequeued vertex has a self-loop;  visited-neighbor: it has a neighbour already visited
      dijkstra  visited-neighbor: the chosen vertex has a visited neighbour (must be skipped);
                no-improvement: a not-visited neighbour whose distance does NOT get smaller
      prim      lighter-outside-edge: an edge with both ends OUTSIDE the tree is lighter than the chosen one (Kruskal
                would take it); lighter-inside-edge: an edge with both ends INSIDE the tree is lighter (would form a cycle)
      kahn      label-trap: the first vertex in VERTEX ORDER among those not removed yet is not ready
    """
    s, e, name = inst["state"], inst["expected"], inst["algorithm"]
    found = []
    if name == "bfs":
        u, seen = s["queue"][0], set(s["discovered"])
        if u in graph.adjacency[u]:
            found.append("self-loop")
        if any(w in seen and w != u for w in graph.adjacency[u]):
            found.append("visited-neighbor")
        frontier, result = len(s["queue"]), len(e["added"])
    elif name == "dijkstra":
        dist = {v: (math.inf if d == "inf" else d) for v, d in s["dist"].items()}
        node, visited = e["node"], set(s["visited"])
        if any(w in visited for w in graph.adjacency[node]):
            found.append("visited-neighbor")
        if any(w not in visited and w != node and round(dist[node] + graph.adjacency[node][w], 6) >= dist[w] - alg.EPS
               for w in graph.adjacency[node]):
            found.append("no-improvement")
        frontier = sum(1 for v, d in dist.items() if v not in visited and d < math.inf)
        result = len(e["updates"])
    elif name == "prim":
        inside, weight = set(s["in_tree"]), e["weight"]
        edges = [(u, v, w) for u in graph.adjacency for v, w in graph.adjacency[u].items() if natural_less(u, v)]
        if any(u not in inside and v not in inside and w < weight - alg.EPS for u, v, w in edges):
            found.append("lighter-outside-edge")
        if any(u in inside and v in inside and w < weight - alg.EPS for u, v, w in edges):
            found.append("lighter-inside-edge")
        frontier = sum(1 for u in inside for v in graph.adjacency[u] if v not in inside)
        result = None
    else:
        removed = set(s["removed"])
        remaining = [v for v in alg.vertices_of(graph) if v not in removed]
        if remaining and remaining[0] not in s["ready"]:
            found.append("label-trap")
        frontier, result = len(s["ready"]), len(e["newly_ready"])
    return (count_bucket(frontier), "n/a" if result is None else count_bucket(result),
            "+".join(found) if found else "none")


def natural_less(u, v):
    return alg.natural(u) < alg.natural(v)


def row_extras(inst, graph):
    e, name = inst["expected"], inst["algorithm"]
    frontier, result, trap = traps(inst, graph)
    fraction = inst["step"] / max(1, inst["total_steps"])
    choice, detail = {
        "bfs": (e.get("dequeued"), VERTEX_LIST(e.get("queue", []))),
        "dijkstra": (e.get("node"), "{" + ", ".join(f"{v}: {alg.fmt_num(d)}" for v, d in e.get("updates", {}).items()) + "}"),
        "prim": ("-".join(e["edge"]) if "edge" in e else None, alg.fmt_num(e["weight"]) if "weight" in e else None),
        "kahn": (e.get("node"), VERTEX_LIST(e.get("newly_ready", []))),
    }[name]
    return {"Algorithm": name, "Step": inst["step"], "Total Steps": inst["total_steps"],
            "Progress": "early" if fraction < 1 / 3 else "middle" if fraction < 2 / 3 else "late",
            "Has Tie": inst["tie"], "Frontier Size": frontier, "Result Size": result, "Trap": trap,
            "Weights": alg.weights_kind(graph), "Expected Choice": choice, "Expected Detail": detail}


def score(inst, response):
    e, name = inst["expected"], inst["algorithm"]
    choice_max, detail_max = SPLIT[name]
    names = tr.vertex_names(inst)
    detail_credit, shown_choice, shown_detail = 0.0, tr.UNPARSED, tr.UNPARSED
    if name == "bfs":
        choice = tr.parse_vertex(tr.label_value(response, "DEQUEUED"), names)
        queue = tr.parse_list(tr.label_value(response, "NEXT_QUEUE"), names)
        choice_ok = choice == e["dequeued"]
        if queue != tr.UNPARSED:     # 50 for the right members (false positives and negatives both cost), 20 for the exact order
            detail_credit = (5 * tr.set_credit(e["queue"], queue) + (2 if queue == e["queue"] else 0)) / 7
        shown_choice, shown_detail = choice, queue
    elif name == "dijkstra":
        choice = tr.parse_vertex(tr.label_value(response, "NEXT_NODE"), names)
        updates = tr.parse_dict(tr.label_value(response, "UPDATED_DISTANCES"), names=names)
        choice_ok = choice == e["node"]
        if updates != tr.UNPARSED:
            right = sum(1 for v, d in e["updates"].items() if v in updates and tr.same_number(updates[v], d))
            wrong_or_extra = len(set(updates) | set(e["updates"]))
            detail_credit = 1.0 if wrong_or_extra == 0 else right / wrong_or_extra
        shown_choice, shown_detail = choice, updates
    elif name == "prim":
        edge = tr.parse_edge(tr.label_value(response, "NEXT_EDGE"), names=names)
        weight = tr.parse_number(tr.label_value(response, "EDGE_WEIGHT"))
        choice_ok = edge not in (None, tr.UNPARSED) and set(edge) == set(e["edge"]) and len(set(edge)) == 2
        detail_credit = 1.0 if tr.same_number(weight, e["weight"]) else 0.0
        shown_choice = edge if edge in (None, tr.UNPARSED) else "-".join(edge)
        shown_detail = weight
    else:
        choice = tr.parse_vertex(tr.label_value(response, "NEXT_VERTEX"), names)
        newly = tr.parse_list(tr.label_value(response, "NEWLY_READY"), names)
        choice_ok = choice == e["node"]
        detail_credit = tr.set_credit(e["newly_ready"], newly)
        shown_choice, shown_detail = choice, newly
    choice_score = choice_max if choice_ok else 0
    detail_score = round(detail_max * detail_credit, 1)
    return {"Parsed": "no" if shown_choice == shown_detail == tr.UNPARSED else "yes",
            "Unreadable Lines": [shown_choice, shown_detail].count(tr.UNPARSED),
            "Score": round(choice_score + detail_score, 1), "Choice Score": choice_score, "Detail Score": detail_score,
            "Predicted Choice": shown_choice, "Predicted Detail": shown_detail}


if __name__ == "__main__":
    tr.slm_main(NAME)
