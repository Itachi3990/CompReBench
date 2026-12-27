"""Checks for the task code:  python Graph/test_tasks.py

 1. the saved instances still match what algorithms.py computes (answers are not stale)
 2. algorithms.py against independent methods (adjacency matrix, Bellman-Ford, Kruskal, reachability ...)
 3. the examples written into the prompts are themselves correct
 4. the scoring: perfect answers score 100, wrong ones less, garbage is "unparsed"
 5. every prompt builds, and the SLM/LLM plumbing (task_runner) works end to end on fake replies
"""
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import algorithms as alg
import one_step
from make_task_instances import LENGTH_CLASSES, break_steps
import path_cost
import task_runner as tr
import topological_order
from graph import Graph

checks = 0


def check(condition, message):
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)


def load(inst):
    return tr.load_graph(inst)


# ----------------------------------------------------------------------------
def test_instances_match_solvers():
    for inst in tr.load_instances("path_cost"):
        g = load(inst)
        c = alg.path_check(g, inst["path"])
        check(c["valid"] == inst["expected"]["valid"] and [list(p) for p in c["missing"]] == inst["expected"]["missing"]
              and c["cost"] == inst["expected"]["cost"], inst["id"])
        check(len(inst["path"]) == len(set(inst["path"])) and len(inst["path"]) >= 4, inst["id"] + " path shape")
        low, high = LENGTH_CLASSES[inst["length_class"]]
        edges = len(inst["path"]) - 1
        check(edges == inst["edges"] and low <= edges <= min(high, inst["n"] - 1), inst["id"] + f" length class {edges}")
        if inst["expected"]["valid"]:
            check(inst["defect_position"] is None, inst["id"] + " valid path has a defect position")
        else:
            first = min(inst["path"].index(u) for u, _ in inst["expected"]["missing"])
            check(first in break_steps(edges, inst["defect_position"]), inst["id"] + " defect position")
    for inst in tr.load_instances("topological_order"):
        g = load(inst)
        check(sorted(inst["order"]) == sorted(g.vertices), inst["id"] + " is not a permutation")
        check([list(p) for p in alg.order_violations(g, inst["order"])] == inst["expected"]["violated"], inst["id"])
        check((inst["kind"] == "valid") == inst["expected"]["valid"], inst["id"] + " kind")
    for inst in tr.load_instances("one_step"):
        g, s, e = load(inst), inst["state"], inst["expected"]
        name = inst["algorithm"]
        if name == "bfs":
            r = alg.bfs_step(g, s["queue"], s["discovered"])
            check(r["dequeued"] == e["dequeued"] and r["added"] == e["added"] and r["queue"] == e["queue"], inst["id"])
        elif name == "dijkstra":
            dist = {v: (math.inf if d == "inf" else d) for v, d in s["dist"].items()}
            r = alg.dijkstra_step(g, dist, s["visited"])
            check(r["node"] == e["node"] and r["updates"] == e["updates"] and r["tie"] == inst["tie"], inst["id"])
        elif name == "prim":
            r = alg.prim_step(g, s["in_tree"])
            check(list(r["edge"]) == e["edge"] and r["weight"] == e["weight"] and r["tie"] == inst["tie"], inst["id"])
            check(len(s["tree_edges"]) == len(s["in_tree"]) - 1, inst["id"] + " tree edges")
        else:
            r = alg.kahn_step(g, s["removed"])
            check(r["node"] == e["node"] and r["newly_ready"] == e["newly_ready"] and r["ready"] == s["ready"], inst["id"])
        check(inst["n"] <= 40, inst["id"] + " too big")


# ----------------------------------------------------------------------------
def test_solvers_against_independent_methods():
    sets = {"samples": ["Graph samples/directed", "Graph samples/undirected"],
            "clean": ["Task graphs/clean/directed", "Task graphs/clean/undirected"], "dag": ["Task graphs/dag"]}
    base = Path(tr.BASE_DIR)
    for folder in sets["samples"] + sets["clean"] + sets["dag"]:
        for path in sorted((base / folder).glob("graph_*.txt")):
            g = Graph.from_file(str(path))
            if g.get_number_of_vertices() > 40:
                continue
            rng = random.Random(path.name)
            verts = alg.vertices_of(g)
            index = {v: i for i, v in enumerate(verts)}
            matrix = g.get_adjacency_matrix()
            # path_check against the adjacency matrix (no weight in the samples is 0)
            check(all(w != 0 for _, _, w in g.get_edge_list()), "zero weight present, matrix test invalid")
            for _ in range(20):
                p = rng.sample(verts, min(len(verts), rng.randint(2, 6)))
                cost, ok = 0.0, True
                for a, b in zip(p, p[1:]):
                    w = matrix[index[a]][index[b]]
                    if w == 0:
                        ok = False
                    cost += w
                c = alg.path_check(g, p)
                check(c["valid"] == ok and (not ok or abs(c["cost"] - cost) < 1e-6), f"{path} path_check {p}")
            # BFS: discovered set == reachable set, discovered in non-decreasing hop distance
            start = alg.pick_start(g, rng)
            states = alg.bfs_trace(g, start)
            last_queue, last_disc = states[-1]
            final = alg.bfs_step(g, last_queue, last_disc)
            check(set(final["discovered"]) == reach(g, start), f"{path} bfs reach")
            hops = hop_distance(g, start)
            levels = [hops[v] for v in final["discovered"]]
            check(levels == sorted(levels), f"{path} bfs order")
        if folder in sets["clean"]:
            for path in sorted((base / folder).glob("graph_*.txt")):
                g = Graph.from_file(str(path))
                if g.get_number_of_vertices() > 40:
                    continue
                rng = random.Random("d" + path.name)
                source = alg.pick_start(g, rng)
                trace = alg.dijkstra_trace(g, source)
                last = trace[-1]
                final = last[2]["dist"]
                bf = bellman_ford(g, source)
                for v in g.vertices:
                    check((final[v] == math.inf) == (bf[v] == math.inf) and
                          (final[v] == math.inf or abs(final[v] - bf[v]) < 1e-4), f"{path} dijkstra {v}")
                check(len(trace) == len(reach(g, source)), f"{path} dijkstra steps")
                if not g.is_directed():
                    start = rng.choice(alg.vertices_of(g))
                    pt = alg.prim_trace(g, start)
                    total = sum(s[2]["weight"] for s in pt)
                    check(len(pt) == g.get_number_of_vertices() - 1, f"{path} prim edges")
                    check(abs(total - kruskal(g)) < 1e-6, f"{path} prim weight {total} vs kruskal {kruskal(g)}")
        if folder == "Task graphs/dag":
            for path in sorted((base / folder).glob("graph_*.txt")):
                g = Graph.from_file(str(path))
                if g.get_number_of_vertices() > 40:
                    continue
                check(g.is_acyclic(), f"{path} not acyclic")
                trace = alg.kahn_trace(g)
                last = alg.kahn_step(g, trace[-1])
                order = last["removed"]
                check(len(order) == g.get_number_of_vertices() and not alg.order_violations(g, order), f"{path} kahn")
                rng = random.Random(path.name)
                check(not alg.order_violations(g, alg.random_topological_order(g, rng)), f"{path} random topo")


def reach(g, start):
    seen, stack = {start}, [start]
    while stack:
        for w in g.adjacency[stack.pop()]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return seen


def hop_distance(g, start):
    hops, frontier = {start: 0}, [start]
    while frontier:
        nxt = []
        for u in frontier:
            for w in g.adjacency[u]:
                if w not in hops:
                    hops[w] = hops[u] + 1
                    nxt.append(w)
        frontier = nxt
    return hops


def bellman_ford(g, source):
    dist = {v: math.inf for v in g.vertices}
    dist[source] = 0.0
    edges = [(u, v, w) for u in g.vertices for v, w in g.adjacency[u].items()]
    for _ in range(len(g.vertices)):
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    return dist


def kruskal(g):
    parent = {v: v for v in g.vertices}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0.0
    for u, v, w in sorted(g.get_edge_list(), key=lambda e: e[2]):
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
            total += w
    return total


# ----------------------------------------------------------------------------
def test_prompt_examples_are_correct():
    d = Graph(edges=[("A", "B", 2.5), ("B", "C", 4)], directed=True)
    c = alg.path_check(d, ["A", "B", "C", "D"] if "D" in d.vertices else ["A", "B", "C"])
    check(c["valid"] and c["cost"] == 6.5, "path_cost valid example")
    d.add_vertex("D")
    c = alg.path_check(d, ["A", "B", "C", "D"])
    check(not c["valid"] and c["missing"] == [("C", "D")], "path_cost invalid example")
    t = Graph(edges=[("A", "B", 1), ("A", "C", 1), ("B", "D", 1), ("C", "D", 1), ("D", "E", 1)], directed=True)
    check(alg.order_violations(t, list("ACBED")) == [("D", "E")], "topological invalid example")
    check(alg.order_violations(t, list("ABCDE")) == [], "topological valid example")
    b = Graph(edges=[("A", "B", 1), ("A", "C", 1), ("B", "D", 1)], directed=True)
    r = alg.bfs_step(b, ["A"], ["A"])
    check(r["dequeued"] == "A" and r["queue"] == ["B", "C"], "bfs example")
    dj = Graph(edges=[("A", "B", 3.5), ("A", "C", 1)], directed=True)
    dist = {"A": 0.0, "B": math.inf, "C": math.inf}
    r = alg.dijkstra_step(dj, dist, [])
    check(r["node"] == "A" and r["updates"] == {"B": 3.5, "C": 1.0}, "dijkstra example")
    p = Graph(edges=[("A", "B", 2), ("A", "C", 5), ("B", "C", 1)], directed=False)
    r = alg.prim_step(p, ["A", "B"])
    check(r["edge"] == ("B", "C") and r["weight"] == 1, "prim example")
    k = Graph(edges=[("A", "C", 1), ("B", "C", 1), ("C", "D", 1)], directed=True)
    r = alg.kahn_step(k, [])
    check(r["ready"] == ["A", "B"] and r["node"] == "A" and r["newly_ready"] == [], "kahn example")


# ----------------------------------------------------------------------------
def test_analysis_tags():
    inst = lambda name, state, expected: {"algorithm": name, "state": state, "expected": expected}
    # Prim: an edge with both ends outside the tree is lighter than the chosen one
    g = Graph(edges=[("A", "B", 5), ("A", "C", 6), ("B", "C", 1)], directed=False)
    f, r, trap = one_step.traps(inst("prim", {"in_tree": ["A"]}, {"weight": 5}), g)
    check(trap == "lighter-outside-edge" and f == "2-3", f"prim tag {trap}")
    # Prim: an edge inside the tree is lighter (would close a cycle)
    g = Graph(edges=[("A", "B", 1), ("B", "C", 2), ("A", "C", 3), ("C", "D", 4)], directed=False)
    f, r, trap = one_step.traps(inst("prim", {"in_tree": ["A", "B", "C"]}, {"weight": 4}), g)
    check("lighter-inside-edge" in trap, f"prim inside tag {trap}")
    # Kahn: the first label not removed (A) is not ready
    g = Graph(edges=[("Z", "A", 1)], directed=True)
    f, r, trap = one_step.traps(inst("kahn", {"removed": [], "ready": ["Z"]}, {"newly_ready": ["A"]}), g)
    check(trap == "label-trap" and r == "1", f"kahn tag {trap}")
    f, r, trap = one_step.traps(inst("kahn", {"removed": ["Z"], "ready": ["A"]}, {"newly_ready": []}), g)
    check(trap == "none" and r == "0", f"kahn none tag {trap}")
    # Dijkstra: visited neighbour, and a neighbour that does not improve
    g = Graph(edges=[("A", "B", 1), ("A", "C", 1), ("B", "C", 5)], directed=False)
    state = {"source": "A", "dist": {"A": 0, "B": 1, "C": 1}, "visited": ["A"]}
    f, r, trap = one_step.traps(inst("dijkstra", state, {"node": "B", "updates": {}}), g)
    check(trap == "visited-neighbor+no-improvement" and f == "2-3" and r == "0", f"dijkstra tag {trap} {f} {r}")
    # BFS: self-loop and visited neighbour
    g = Graph(edges=[("A", "A", 1), ("A", "B", 1)], directed=True)
    f, r, trap = one_step.traps(inst("bfs", {"queue": ["A"], "discovered": ["A"]}, {"added": ["B"]}), g)
    check(trap == "self-loop", f"bfs tag {trap}")
    f, r, trap = one_step.traps(inst("bfs", {"queue": ["A"], "discovered": ["A", "B"]}, {"added": []}), g)
    check(trap == "self-loop+visited-neighbor", f"bfs tag2 {trap}")
    # topological order tags
    dag = Graph(edges=[("A", "B", 1), ("B", "C", 1), ("C", "D", 1), ("D", "E", 1)], directed=True)
    check(alg.longest_path_edges(dag) == 4, "longest path")
    # extend_path finds exact lengths, never repeats a vertex
    rng = random.Random(1)
    path = alg.extend_path(dag, rng, ["A"], 4)
    check(path == list("ABCDE"), "extend_path exact")
    check(alg.extend_path(dag, rng, ["A"], 5) is None, "extend_path impossible length")
    check(alg.weights_kind(dag) == "integer" and alg.weights_kind(Graph(edges=[("A", "B", 0.5)])) == "decimal", "weights kind")
    # the size rule is the one of structure.py's reports
    check([tr.size_bucket(n) for n in (5, 19, 20, 40, 51)] == ["small", "small", "medium", "medium", "large"], "size rule")
    # analysis columns exist in the rows and the summary shows the comparisons and biggest gaps
    with tempfile.TemporaryDirectory() as tmp:
        for name in tr.TASK_NAMES:
            items = tr.task_items(name)
            results = {i["id"]: {"status": "ok", "response": perfect_response(i["item"], name), "duration_s": 1} for i in items}
            for i in items[::3]:                                    # make a third of the answers wrong
                results[i["id"]]["response"] = "no idea"
            text = tr.write_outputs(name, items, results, tmp)
            task = tr.task_module(name)
            for group in task.SUMMARY_GROUPS:
                fields = (group,) if isinstance(group, str) else group
                check(all(f in items[0]["row"] for f in fields), f"{name} summary field {fields}")
            check("BIGGEST GAPS" in text and "\nBy " in text, name + " summary")


# ----------------------------------------------------------------------------
def test_compare_runs():
    import compare_runs
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for folder, wrong_every in (("Runs/model-a-medium", 0), ("Runs/model-b-medium", 2), ("qwen/qwen3-4b", 3)):
            for name in tr.TASK_NAMES:
                items = tr.task_items(name)
                results = {i["id"]: {"status": "ok", "response": perfect_response(i["item"], name), "duration_s": 1} for i in items}
                if wrong_every:
                    for i in items[::wrong_every]:
                        results[i["id"]]["response"] = "no idea"
                results[items[1]["id"]] = {"status": "error", "error": "boom"}
                tr.write_outputs(name, items, results, tmp / folder)
        compare_runs.BASE_DIR, compare_runs.OUTPUT = tmp, tmp / "comparison.md"
        compare_runs.main()
        text = compare_runs.OUTPUT.read_text(encoding="utf-8")
        check("model-a-medium" in text and "model-b-medium" in text and "qwen/qwen3-4b" in text, "model columns")
        check("### By Length Class" in text and "### By Algorithm x Progress" in text and "### By DAG Depth" in text, "tables")
        check(text.index("| short ") < text.index("| medium ") < text.index("| long "), "order short < medium < long")
        check("| 100.0 (" in text, "perfect model column")


# ----------------------------------------------------------------------------
def perfect_response(inst, task):
    e = inst["expected"]
    if task == "path_cost":
        m = "None" if not e["missing"] else "between {} and {}".format(*e["missing"][0])
        return f"IS_VALID_PATH: {e['valid']}\nMISSING_EDGE: {m}\nPATH_COST: {'None' if e['cost'] is None else alg.fmt_num(e['cost'])}"
    if task == "topological_order":
        v = "None" if not e["violated"] else "{}->{}".format(*e["violated"][-1])
        return f"IS_VALID_ORDER: {e['valid']}\nVIOLATED_EDGE: {v}"
    a = inst["algorithm"]
    lst = lambda xs: "[" + ", ".join(xs) + "]"
    if a == "bfs":
        return f"DEQUEUED: {e['dequeued']}\nNEXT_QUEUE: {lst(e['queue'])}"
    if a == "dijkstra":
        d = "{" + ", ".join(f'"{v}": {alg.fmt_num(x)}' for v, x in e["updates"].items()) + "}"
        return f"NEXT_NODE: {e['node']}\nUPDATED_DISTANCES: {d}"
    if a == "prim":
        return f"NEXT_EDGE: {e['edge'][0]}-{e['edge'][1]}\nEDGE_WEIGHT: {alg.fmt_num(e['weight'])}"
    return f"NEXT_VERTEX: {e['node']}\nNEWLY_READY: {lst(e['newly_ready'])}"


def test_scoring():
    for name, module in (("path_cost", path_cost), ("topological_order", topological_order), ("one_step", one_step)):
        scores = []
        for inst in tr.load_instances(name):
            perfect = module.score(inst, perfect_response(inst, name))
            check(perfect["Score"] == 100, f"{inst['id']} perfect answer scored {perfect['Score']}: {perfect_response(inst, name)}")
            decorated = module.score(inst, "**" + perfect_response(inst, name).replace("\n", "**\n**") + "**\nSome text")
            check(decorated["Score"] == 100, f"{inst['id']} markdown answer scored {decorated['Score']}")
            garbage = module.score(inst, "I think the answer is probably yes.")
            check(garbage["Parsed"] == "no" and garbage["Score"] <= 80, f"{inst['id']} garbage: {garbage}")
            scores.append(perfect)
    # path_cost partial credits
    inst = next(i for i in tr.load_instances("path_cost") if i["kind"] == "missing_edge")
    e = inst["expected"]
    wrong_edge = "between {} and {}".format(inst["path"][0], inst["path"][0])
    r = path_cost.score(inst, f"IS_VALID_PATH: False\nMISSING_EDGE: {wrong_edge}\nPATH_COST: None")
    check(r["Score"] == 70, f"wrong missing edge should give 70, got {r}")
    r = path_cost.score(inst, "IS_VALID_PATH: True\nMISSING_EDGE: None\nPATH_COST: 12.5")
    check(r["Score"] == 0, f"all wrong should give 0, got {r}")
    inst = next(i for i in tr.load_instances("path_cost") if i["kind"] == "valid")
    r = path_cost.score(inst, f"IS_VALID_PATH: True\nMISSING_EDGE: None\nPATH_COST: {inst['expected']['cost'] + 1}")
    check(r["Score"] == 50, f"valid path with wrong cost should give 50, got {r}")
    r = path_cost.score(inst, "IS_VALID_PATH = True\nMISSING_EDGE = None\nPATH_COST = " + alg.fmt_num(inst["expected"]["cost"]))
    check(r["Score"] == 100, "'=' separator")
    # undirected: either order of the missing edge counts
    inst = next(i for i in tr.load_instances("path_cost") if i["kind"] == "missing_edge" and not i["directed"])
    u, v = inst["expected"]["missing"][0]
    r = path_cost.score(inst, f"IS_VALID_PATH: False\nMISSING_EDGE: between {v} and {u}\nPATH_COST: None")
    check(r["Score"] == 100, "undirected reversed missing edge")
    # any one of two missing edges is enough
    inst = next(i for i in tr.load_instances("path_cost") if i["kind"] == "two_breaks")
    for u, v in inst["expected"]["missing"]:
        r = path_cost.score(inst, f"IS_VALID_PATH: False\nMISSING_EDGE: between {u} and {v}\nPATH_COST: None")
        check(r["Score"] == 100, "any one of two missing edges")
    # one_step partial credit
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "dijkstra" and len(i["expected"]["updates"]) >= 2)
    e = inst["expected"]
    first = next(iter(e["updates"].items()))
    r = one_step.score(inst, f"NEXT_NODE: {e['node']}\nUPDATED_DISTANCES: " + "{" + f'"{first[0]}": {first[1]}' + "}")
    check(r["Choice Score"] == 40 and 0 < r["Detail Score"] < 60, f"dijkstra partial credit {r}")
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "bfs" and len(i["expected"]["queue"]) >= 2)
    q = list(reversed(inst["expected"]["queue"]))
    if q != inst["expected"]["queue"]:
        r = one_step.score(inst, f"DEQUEUED: {inst['expected']['dequeued']}\nNEXT_QUEUE: [{', '.join(q)}]")
        check(r["Score"] == 80, f"bfs wrong order keeps the member credit {r}")
    exp = inst["expected"]["queue"]
    r = one_step.score(inst, f"DEQUEUED: {inst['expected']['dequeued']}\nNEXT_QUEUE: [{', '.join(exp[:-1])}]")
    want = round(70 * (5 * (len(exp) - 1) / len(exp)) / 7, 1)       # one vertex missing: members lose 1/len, no exact-order credit
    check(abs(r["Detail Score"] - want) < 0.11, f"bfs one missing vertex {r} want {want}")
    extra = next(v for v in tr.load_graph(inst).vertices if v not in exp)
    r = one_step.score(inst, f"DEQUEUED: {inst['expected']['dequeued']}\nNEXT_QUEUE: [{', '.join(exp)}, {extra}]")
    check(r["Detail Score"] <= 70 * 5 / 7 + 0.01, "extra (false positive) vertex loses the exact-order credit")


# ----------------------------------------------------------------------------
def reformat(text, kind):
    """The same answer written in another (still unambiguous) format."""
    lines = text.split("\n")
    def label_of(line):
        return line.split(":", 1)[0], line.split(":", 1)[1].strip()
    out = {
        "lowercase labels": lambda: [f"{k.lower()}: {v}" for k, v in map(label_of, lines)],
        "equals sign": lambda: [f"{k} = {v}" for k, v in map(label_of, lines)],
        "bold labels": lambda: [f"**{k}:** {v}" for k, v in map(label_of, lines)],
        "bullets": lambda: [f"- {k}: {v}" for k, v in map(label_of, lines)],
        "star bullets": lambda: [f"* {k}: {v}" for k, v in map(label_of, lines)],
        "numbered": lambda: [f"{i + 1}. {k}: {v}" for i, (k, v) in enumerate(map(label_of, lines))],
        "code fence": lambda: ["```", *lines, "```"],
        "json labels": lambda: [f'"{k}": {v}' for k, v in map(label_of, lines)],
        "labels with spaces": lambda: [f"{k.replace('_', ' ').title()}: {v}" for k, v in map(label_of, lines)],
        "prose around": lambda: ["Here is my answer:", "", *lines, "", "Hope this helps."],
        "value on next line": lambda: [x for k, v in map(label_of, lines) for x in (f"{k}:", f"  {v}")],
        "blank lines between": lambda: [x for line in lines for x in (line, "")],
        "crlf": lambda: [line + "\r" for line in lines],
        "extra spaces": lambda: [f"  {k} :   {v}  " for k, v in map(label_of, lines)],
        "trailing period": lambda: [f"{k}: {v}." if not v.endswith(("]", "}")) and v[-1:].isalpha() else f"{k}: {v}"
                                    for k, v in map(label_of, lines)],
        "quoted values": lambda: [f"{k}: '{v}'" if v.isalnum() else f"{k}: {v}" for k, v in map(label_of, lines)],
        "echoed format line first": lambda: [f"{lines[0].split(':')[0]}: the answer", *lines],
        "backticked": lambda: [f"`{k}`: `{v}`" for k, v in map(label_of, lines)],
        "markdown heading": lambda: ["### Answer", *lines],
    }[kind]()
    return "\n".join(out)


FORMATS = ["lowercase labels", "equals sign", "bold labels", "bullets", "star bullets", "numbered", "code fence",
           "json labels", "labels with spaces", "prose around", "value on next line", "blank lines between", "crlf",
           "extra spaces", "trailing period", "quoted values", "echoed format line first", "backticked",
           "markdown heading"]


def test_syntax_leniency():
    """Perfect content in many formats must always score 100: only graph reasoning is graded, not formatting."""
    import random
    rng = random.Random(7)
    for name, module in (("path_cost", path_cost), ("topological_order", topological_order), ("one_step", one_step)):
        insts = tr.load_instances(name)
        if name == "one_step":                       # every algorithm, several states each
            sample = [i for a in ("bfs", "dijkstra", "prim", "kahn") for i in rng.sample([x for x in insts if x["algorithm"] == a], 25)]
        else:
            sample = rng.sample(insts, 60)
        for inst in sample:
            base = perfect_response(inst, name)
            for kind in FORMATS:
                r = module.score(inst, reformat(base, kind))
                check(r["Score"] == 100 and r["Unreadable Lines"] == 0, f"{inst['id']} format '{kind}' scored {r['Score']}\n{reformat(base, kind)}")
    # answer-content variants
    inst = next(i for i in tr.load_instances("path_cost") if i["kind"] == "missing_edge")
    u, v = inst["expected"]["missing"][0]
    for text in (f"{u}->{v}", f"{u}-{v}", f"{u} -> {v}", f"({u}, {v})", f"{u} to {v}", f"{u}\u2192{v}", f"between {u} and {v}",
                 f"Between {u} And {v}", f"the edge from {u} to {v}", f"[{u}, {v}]", f"{u}\u2013{v}", f'"{u}" -> "{v}"'):
        r = path_cost.score(inst, f"IS_VALID_PATH: no\nMISSING_EDGE: {text}\nPATH_COST: None")
        check(r["Missing Edge Score"] == 30 and r["Valid Score"] == 20, f"edge format {text!r}: {r}")
    for text in ("false", "False.", "No", "invalid", "Invalid"):
        check(path_cost.score(inst, f"IS_VALID_PATH: {text}\nMISSING_EDGE: {u}->{v}\nPATH_COST: None")["Valid Score"] == 20, f"bool {text}")
    check(path_cost.score(inst, f"IS_VALID_PATH: yes\nMISSING_EDGE: {u}->{v}\nPATH_COST: None")["Valid Score"] == 0, "yes != invalid")
    inst = next(i for i in tr.load_instances("path_cost") if i["kind"] == "valid")
    cost = inst["expected"]["cost"]
    shown = [alg.fmt_num(cost), f"{cost:.2f}", f"{cost:.6f}", f"approximately {alg.fmt_num(cost)}", f"= {alg.fmt_num(cost)}.", f"${alg.fmt_num(cost)}"]
    if abs(cost) >= 1000:
        shown.append(f"{cost:,.2f}")
    if cost < 0:
        shown.append(alg.fmt_num(cost).replace("-", "\u2212"))
    for text in shown:
        for none_text in ("none", "N/A", "null"):
            r = path_cost.score(inst, f"IS_VALID_PATH: true\nMISSING_EDGE: {none_text}\nPATH_COST: {text}")
            check(r["Score"] == 100, f"cost/none variant {text!r}/{none_text!r}: {r}")
    # one_step content variants
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "dijkstra" and len(i["expected"]["updates"]) >= 2)
    e = inst["expected"]
    items = list(e["updates"].items())
    for text in ("{" + ", ".join(f'"{k}": {alg.fmt_num(x)}' for k, x in items) + "}",
                 ", ".join(f"{k}: {alg.fmt_num(x)}" for k, x in items),
                 "{" + ", ".join(f"{k} = {alg.fmt_num(x)}" for k, x in items) + "}",
                 "{" + ", ".join(f"'{k}': {x:.3f}" for k, x in items) + "}",
                 "{\n" + ",\n".join(f'  "{k}": {alg.fmt_num(x)}' for k, x in items) + "\n}",
                 ", ".join(f"{k} -> {alg.fmt_num(x)}" for k, x in items)):
        r = one_step.score(inst, f"NEXT_NODE: {e['node']}\nUPDATED_DISTANCES: {text}")
        check(r["Score"] == 100, f"dict variant {text!r}: {r}")
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "dijkstra" and not i["expected"]["updates"])
    for text in ("{}", "none", "None", "{ }", "nothing changes", "empty"):
        r = one_step.score(inst, f"NEXT_NODE: {inst['expected']['node']}\nUPDATED_DISTANCES: {text}")
        check(r["Score"] == 100, f"empty dict variant {text!r}: {r}")
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "kahn" and len(i["expected"]["newly_ready"]) >= 2)
    e = inst["expected"]
    for text in ("[" + ", ".join(e["newly_ready"]) + "]", ", ".join(e["newly_ready"]), " and ".join(e["newly_ready"]),
                 "(" + ", ".join(e["newly_ready"]) + ")", "[" + ", ".join(f'"{x}"' for x in e["newly_ready"]) + "]",
                 "\n" + "\n".join(f"- {x}" for x in e["newly_ready"]), "\n" + "\n".join(f"* {x}" for x in e["newly_ready"])):
        r = one_step.score(inst, f"NEXT_VERTEX: {e['node']}\nNEWLY_READY: {text}")
        check(r["Score"] == 100, f"list variant {text!r}: {r}")
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "kahn" and not i["expected"]["newly_ready"])
    for text in ("[]", "none", "None", "nothing", "[ ]", "empty", "no new vertices"):
        r = one_step.score(inst, f"NEXT_VERTEX: {inst['expected']['node']}\nNEWLY_READY: {text}")
        check(r["Score"] == 100, f"empty list variant {text!r}: {r}")
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "prim")
    e = inst["expected"]
    a1, b1 = e["edge"]
    for text in (f"{a1}-{b1}", f"{b1}-{a1}", f"{a1} -> {b1}", f"({a1}, {b1})", f"{a1}, {b1}", f"edge {a1}\u2013{b1}", f"between {a1} and {b1}"):
        r = one_step.score(inst, f"NEXT_EDGE: {text}\nEDGE_WEIGHT: {alg.fmt_num(e['weight'])}")
        check(r["Score"] == 100, f"prim edge variant {text!r}: {r}")
    # JSON object on one line
    inst = next(i for i in tr.load_instances("one_step") if i["algorithm"] == "bfs")
    e = inst["expected"]
    r = one_step.score(inst, json.dumps({"DEQUEUED": e["dequeued"], "NEXT_QUEUE": e["queue"]}))
    check(r["Score"] == 100, f"single-line json {r}")
    # garbage still unparsed
    r = one_step.score(inst, "I think the answer is probably yes.")
    check(r["Parsed"] == "no" and r["Unreadable Lines"] == 2, f"garbage {r}")


# ----------------------------------------------------------------------------
def test_structure_leniency():
    """structure.py (adjacency matrix, degrees, cycles): a correct answer scores 100 whatever its formatting."""
    import structure as st
    rng = random.Random(3)
    files = [(k, f.name) for k in ("directed", "undirected") for f in sorted((tr.BASE_DIR / "Graph samples" / k).glob("*.txt"))]
    for kind, name in rng.sample(files, 25):
        g = Graph.from_file(str(tr.BASE_DIR / "Graph samples" / kind / name))
        if len(g.vertices) > 40:
            continue
        matrix = g.get_adjacency_matrix()
        truth = {v: {k: d[k] for k in ("in_degree", "out_degree")} for v, d in g.get_indegree_and_outdegree_of_every_vertex().items()}
        pretty = json.dumps(matrix, indent=2)
        variants = {
            "adjacency_matrix": [f"ADJACENCY MATRIX: {matrix}", f"{matrix}", f"```python\n{matrix}\n```",
                                 f"```python\n{pretty}\n```", f"**ADJACENCY MATRIX:** {matrix}", f"adjacency matrix = {matrix}",
                                 f"ADJACENCY_MATRIX:\n{pretty}", f"Here you go:\n{matrix}\nHope it helps.",
                                 f"ADJACENCY MATRIX: a list of lists\nADJACENCY MATRIX: {matrix}"],
            "vertex_degrees": [f"VERTEX_DEGREES: {truth}", f"{json.dumps(truth)}", f"```python\n{truth}\n```",
                               f"```python\nVERTEX_DEGREES = {truth}\n```", f"```json\n{json.dumps(truth, indent=2)}\n```",
                               f"**VERTEX_DEGREES:** {json.dumps(truth)}", f"vertex_degrees: {truth}\n\nDone."],
        }
        for question, texts in variants.items():
            for text in texts:
                r = st.score_response(text, g, question)
                check(r["score"] == 100 and r["exact"], f"{kind}/{name} {question} format {text[:60]!r} scored {r['score']}")
        check(st.score_response("I do not know.", g, "adjacency_matrix")["score"] == 0, "no matrix -> 0")
        check(st.score_response("[[1, 2], [3]]", g, "adjacency_matrix")["score"] == 0, "malformed matrix -> 0")
        # cycles
        witness = st.find_cycle(g)
        loops = [v for v, ns in g.adjacency.items() if v in ns]
        cyc = "None" if witness is None else "-".join(witness)
        loop = "None" if not loops else f"{loops[0]}-{loops[0]}"
        base = {"HAS_SELF_LOOPS": str(bool(loops)), "EXAMPLE_SELF_LOOP": loop, "HAS_CYCLE": str(witness is not None), "EXAMPLE_CYCLE": cyc}
        formats = [lambda k, v: f"{k}: {v}", lambda k, v: f"{k.lower()} = {v}", lambda k, v: f"**{k}:** {v}",
                   lambda k, v: f"- {k}: {v}.", lambda k, v: f'"{k}": "{v}"']
        for fmt in formats:
            text = "\n".join(fmt(k, v) for k, v in base.items())
            for wrapped in (text, f"```\n{text}\n```", f"Answer:\n{text}\nThanks"):
                r = st.score_response(wrapped, g, "cycles")
                check(r["score"] == 100, f"{kind}/{name} cycles {wrapped[:80]!r} scored {r['score']}")
        if witness:
            arrows = "\n".join(f"{k}: {'->'.join(witness) if k == 'EXAMPLE_CYCLE' else v}" for k, v in base.items())
            check(st.score_response(arrows, g, "cycles")["score"] == 100, "cycle written with arrows")


# ----------------------------------------------------------------------------
def test_scenario_leniency():
    """problem_scenario.py: right algorithms are accepted in any wording; wrong ones never are."""
    import problem_scenario as ps
    def ok(category, choice, extra=""):
        return ps.score_response(f"ALGORITHM NAME: {choice}\nEXPLANATION OF ALGORITHM CHOICE: because.{extra}", category, "problem1.txt")
    right = [("Cycle_Check", "Tarjan's strongly connected components algorithm"), ("Cycle_Check", "Depth-first search"),
             ("Cycle_Check", "Topological sort"), ("Topological_Sort", "Topological sort"), ("Topological_Sort", "Topological Sorting"),
             ("Topological_Sort", "Kahn's algorithm"), ("Topological_Sort", "Topological sort (implied by Kahn's algorithm)"),
             ("Max_Flow", "Ford-Fulkerson algorithm"), ("Max_Flow", "Ford\u2013Fulkerson method"), ("Minimum_Cut", "Ford-Fulkerson algorithm"),
             ("Minimum_Cut", "Minimum cut algorithm"), ("Minimum_Cut", "Max-flow min-cut"), ("Max_Flow", "Max flow algorithm (not listed; closest is Dinic's algorithm)"),
             ("Bipartite_Matching", "Max Flow"), ("Bipartite_Matching", "Ford-Fulkerson algorithm"), ("SCC", "Strongly Connected Components algorithm"),
             ("SCC", "Kosaraju's algorithm"), ("MST", "Prim's algorithm"), ("All_Pairs_Shortest_Path", "Johnson's algorithm"),
             ("Max_Flow", "**Dinic\u2019s algorithm**"), ("Shortest_Path", "dijkstra"), ("BFS_DFS", "BFS")]
    for category, choice in right:
        check(ok(category, choice)["correct"], f"{category}: {choice!r} should be accepted")
    wrong = [("TSP", "Dijkstra's algorithm"), ("TSP", "Floyd-Warshall algorithm"), ("Bipartite_Matching", "Kruskal's algorithm"),
             ("Bipartite_Matching", "Held-Karp algorithm"), ("Shortest_Path_Negative_Weights", "Dijkstra's algorithm"),
             ("Max_Flow", "Dijkstra's algorithm"), ("Minimum_Cut", "Kruskal's algorithm"), ("Topological_Sort", "Dijkstra's algorithm"),
             ("MST", "Floyd-Warshall algorithm"), ("SCC", "Depth-first search"), ("Cycle_Check", "Bellman-Ford algorithm"),
             ("Minimum_Cut", "Karnaugh map optimization (implied by minimum-cut problem)"), ("Max_Flow", ""), ("TSP", "Topological sort")]
    for category, choice in wrong:
        check(not ok(category, choice)["correct"], f"{category}: {choice!r} should be rejected")
    check(not ok("Max_Flow", "Ford-Fulkerson algorithm")["listed"] and ok("Max_Flow", "Dinic's algorithm")["listed"],
          "'Choice Listed' is only true for names in the list")
    # the model corrects itself: the LAST ALGORITHM NAME line is the final answer
    two = "ALGORITHM NAME: Dijkstra's algorithm\n\nactually no\nALGORITHM NAME: Held-Karp algorithm\nEXPLANATION OF ALGORITHM CHOICE: x"
    check(ps.score_response(two, "TSP", "problem1.txt")["correct"], "last ALGORITHM NAME line wins")
    two = "ALGORITHM NAME: Held-Karp algorithm\nALGORITHM NAME: Dijkstra's algorithm"
    check(not ps.score_response(two, "TSP", "problem1.txt")["correct"], "last line wins (wrong at the end)")
    check(ps.score_response("**ALGORITHM NAME:** *Held-Karp algorithm*", "TSP", "problem1.txt")["correct"], "bold label and italic value")


# ----------------------------------------------------------------------------
def test_prompts_and_runner():
    totals = {}
    for name in tr.TASK_NAMES:
        items = tr.task_items(name)
        totals[name] = len(items)
        ids = [i["id"] for i in items]
        check(len(ids) == len(set(ids)), name + " duplicate ids")
        for item in items:
            p = item["prompt"]
            check("VERTEX ORDER:" in p and "QUESTION:" in p and "EDGE TICKETS" in p and p.rstrip().endswith("any other text."), item["id"])
            inst = item["item"]
            exp = inst["expected"]
            # the prompt must not contain the label lines of the answer with the true values filled in
            check("GRAPH TYPE: " + ("DIRECTED" if inst["directed"] else "UNDIRECTED") in p, item["id"] + " graph type")
    with tempfile.TemporaryDirectory() as tmp:
        for name, module in (("path_cost", path_cost), ("topological_order", topological_order), ("one_step", one_step)):
            items = tr.task_items(name)[:12]
            results = {i["id"]: {"status": "ok", "response": perfect_response(i["item"], name), "duration_s": 0.1} for i in items[:10]}
            results[items[10]["id"]] = {"status": "error", "error": "boom"}
            results[items[11]["id"]] = {"status": "context_limit", "error": "too long"}
            text = tr.write_outputs(name, items, results, tmp)
            check("10 ok" in text and "1 context-limit" in text and "100.0" in text, f"{name} summary: {text}")
            import csv as _csv
            rows = list(_csv.DictReader(open(Path(tmp) / f"llm_log_{name}.csv", encoding="utf-8")))
            check(len(rows) == 12 and [r["Status"] for r in rows][10:] == ["error", "context_limit"], name + " csv statuses")
    return totals


def main():
    tests = [test_instances_match_solvers, test_solvers_against_independent_methods, test_prompt_examples_are_correct,
             test_analysis_tags, test_scoring, test_syntax_leniency, test_structure_leniency, test_scenario_leniency, test_prompts_and_runner, test_compare_runs]
    totals = None
    for test in tests:
        result = test()
        totals = result or totals
        print(f"ok   {test.__name__}")
    print(f"\n{checks} checks passed. Prompts per task and encoding set: {totals}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
