"""Path validity and path cost: is the given path valid, which edge is missing, and what does it cost?

The model gets a graph (twinport encoding) and a path, a list of vertices. It must answer three lines:
    IS_VALID_PATH: True or False
    MISSING_EDGE:  between A and B   (any ONE missing edge, in path order)   or None
    PATH_COST:     the sum of the edge weights, e.g. 65.21                   or None (invalid path)

Score out of 100:  20 IS_VALID_PATH correct  +  30 MISSING_EDGE correct  +  50 PATH_COST correct.
    MISSING_EDGE   valid path: None is correct.  Invalid path: naming any one pair of consecutive path
                   vertices that really has no edge (for a directed graph: no edge from the first to the
                   second) is correct, whichever missing edge the model picks.
    PATH_COST      valid path: the exact sum (to 1e-6). Invalid path: None is correct.

Instances (Instances/path_cost.json, made by make_task_instances.py) use every graph of Graph samples/ with
at most 40 vertices (directed and undirected, dense and sparse, with self-loops and negative or decimal
weights). Per graph and per length class (short 3-5 edges, medium 6-9, long 10-20; as far as the graph has
such paths) there is one valid path and one invalid path of the same length (a missing edge, an edge used
against its direction, or two missing edges). The first defect lies in the first, middle or last third of the
path, so the summary can compare short with long paths, valid with invalid ones, early with late defects.

    python Graph/path_cost.py [--limit N]     send the prompts to the SLM set in structure.py
(LLMs: python Graph/claude.py --parts path_cost    and    python Graph/gpt.py --parts path_cost)
"""
import algorithms as alg
import task_runner as tr

NAME = "path_cost"
EXTRA_FIELDS = ["Kind", "Length Class", "Path Edges", "Defect Position", "Weights", "Negative Edge on Path",
                "Expected Valid", "Expected Missing", "Expected Cost"]
PARSED_FIELDS = ["Predicted Valid", "Predicted Missing Edge", "Predicted Cost"]
STRATA = ("Length Class", "Expected Valid", "Size")      # groups that tr.fair_sample() draws from equally
SCORE_PARTS = [("Valid Score", 20), ("Missing Edge Score", 30), ("Cost Score", 50)]
# Comparisons in the summary: short vs medium vs long paths (3-5 / 6-9 / 10-20 edges), valid vs invalid,
# where in the path the first missing edge is, graph size x density, kind of defect, weight type.
SUMMARY_GROUPS = ["Length Class", "Expected Valid", ("Length Class", "Expected Valid"), ("Size", "Density"),
                  ("Length Class", "Size"), ("Length Class", "Density"), "Graph Type", ("Graph Type", "Length Class"),
                  "Kind", "Defect Position", ("Length Class", "Defect Position"), "Weights", "Negative Edge on Path"]


def build_question(inst, graph):
    if inst["directed"]:
        rule = ("a directed graph: the step X -> Y needs an edge FROM X TO Y; an edge from Y to X does not count")
        edge_example = "A -> B (weight 2.5), B -> C (weight 4) and a path A, B, C, D"
        unit = "edge from X to Y"
    else:
        rule = "an undirected graph: the step X -> Y needs an edge between X and Y"
        edge_example = "A - B (weight 2.5), B - C (weight 4) and a path A, B, C, D"
        unit = "edge between X and Y"
    return f"""Below is a path, given as a list of vertices. Follow it from the first vertex to the last.
The path is valid only if EVERY step from a vertex X to the next vertex Y uses an existing {unit} (this is {rule}).
The cost of a valid path is the sum of the weights of the edges it uses (weights can be negative or decimal).
PATH: {', '.join(inst['path'])}
Answer with exactly these three lines:
IS_VALID_PATH: True or False
MISSING_EDGE: between A and B (any ONE missing edge, with A and B in the order they appear in the path), or None if no edge is missing
PATH_COST: the total weight as a plain number such as 65.21 or -3, or None if the path is not valid
Example for a different graph with edges {edge_example}:
IS_VALID_PATH: False
MISSING_EDGE: between C and D
PATH_COST: None
Example for the valid path A, B, C of that graph:
IS_VALID_PATH: True
MISSING_EDGE: None
PATH_COST: 6.5
These examples only demonstrate the format. Do NOT copy their values; answer for the actual graph and path above.
"""


def row_extras(inst, graph):
    e, path = inst["expected"], inst["path"]
    negative = any((graph.adjacency[u].get(v) or 0) < 0 for u, v in zip(path, path[1:]))
    return {"Kind": inst["kind"], "Length Class": inst["length_class"], "Path Edges": len(path) - 1,
            "Defect Position": inst["defect_position"] or "n/a (valid)", "Weights": alg.weights_kind(graph),
            "Negative Edge on Path": "yes" if negative else "no", "Expected Valid": e["valid"],
            "Expected Missing": "; ".join(f"{u}->{v}" for u, v in e["missing"]) or "None",
            "Expected Cost": "None" if e["cost"] is None else alg.fmt_num(e["cost"])}


def score(inst, response):
    e = inst["expected"]
    names = tr.vertex_names(inst)
    valid = tr.parse_bool(tr.label_value(response, "IS_VALID_PATH"))
    missing = tr.parse_edge(tr.label_value(response, "MISSING_EDGE"), names=names)
    cost = tr.parse_number(tr.label_value(response, "PATH_COST"))

    valid_score = 20 if valid == e["valid"] else 0
    if e["valid"]:
        missing_score = 30 if missing is None else 0
    else:
        allowed = {tuple(p) for p in e["missing"]}
        if not inst["directed"]:
            allowed |= {(v, u) for u, v in allowed}
        missing_score = 30 if missing not in (None, tr.UNPARSED) and tuple(missing) in allowed else 0
    if e["valid"]:
        cost_score = 50 if tr.same_number(cost, e["cost"]) else 0
    else:
        cost_score = 50 if cost is None else 0
    shown = lambda x: "None" if x is None else x
    return {"Parsed": "no" if tr.UNPARSED == valid == cost == missing else "yes",
            "Unreadable Lines": [valid, missing, cost].count(tr.UNPARSED),
            "Score": valid_score + missing_score + cost_score, "Valid Score": valid_score,
            "Missing Edge Score": missing_score, "Cost Score": cost_score,
            "Predicted Valid": valid, "Predicted Missing Edge": shown(missing if missing in (None, tr.UNPARSED) else "->".join(missing)),
            "Predicted Cost": shown(cost)}


if __name__ == "__main__":
    tr.slm_main(NAME)
