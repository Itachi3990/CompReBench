"""Topological order check: is the proposed order valid, and if not, which edge breaks it?

The model gets a directed acyclic graph (twinport encoding) and a proposed order of ALL its vertices.
It must answer two lines:
    IS_VALID_ORDER: True or False
    VIOLATED_EDGE:  U->V   (any ONE edge whose tail U is listed after its head V)   or None

Score out of 100:  40 IS_VALID_ORDER correct  +  60 VIOLATED_EDGE correct.
    VIOLATED_EDGE  valid order: None is correct.  Invalid order: any edge that really exists in the graph and
                   really goes backwards in the proposed order is correct.

Instances (Instances/topological_order.json) use the DAGs of Task graphs/dag (<= 40 vertices, dense and
sparse): per graph 2 valid orders (random topological orders) and 2 invalid ones (the two endpoints of an
edge swapped, or one vertex moved to the front or the back).

    python Graph/topological_order.py [--limit N]     send the prompts to the SLM set in structure.py
(LLMs: python Graph/claude.py --parts topological_order    and    python Graph/gpt.py --parts topological_order)
"""
import algorithms as alg
import task_runner as tr

NAME = "topological_order"
EXTRA_FIELDS = ["Kind", "Violations", "Violation Span", "DAG Depth", "Expected Valid", "Expected Violated"]
PARSED_FIELDS = ["Predicted Valid", "Predicted Violated Edge"]
STRATA = ("Expected Valid", "Density", "Size")      # groups that tr.fair_sample() draws from equally
SCORE_PARTS = [("Valid Score", 40), ("Violated Edge Score", 60)]
# Comparisons in the summary: valid vs invalid orders, how many edges are violated, how far apart the two
# ends of a violated edge are in the list, shallow vs deep DAGs (longest chain), size x density, kind of defect.
SUMMARY_GROUPS = ["Expected Valid", ("Size", "Density"), "Kind", "Violations", "Violation Span", "DAG Depth",
                  ("DAG Depth", "Size"), ("Expected Valid", "Size"), ("Expected Valid", "Density"), "Density", "Size"]


def build_question(inst, graph):
    return f"""Below is a proposed topological order of the graph: a list of ALL its vertices.
The order is valid only if, for EVERY edge U -> V of the graph, vertex U appears BEFORE vertex V in the list.
PROPOSED ORDER: {', '.join(inst['order'])}
Answer with exactly these two lines:
IS_VALID_ORDER: True or False
VIOLATED_EDGE: U->V (any ONE edge whose tail U appears after its head V in the proposed order), or None if the order is valid
Example for a different graph with edges A -> B, A -> C, B -> D, C -> D, D -> E and the proposed order A, C, B, E, D:
IS_VALID_ORDER: False
VIOLATED_EDGE: D->E
Example for the proposed order A, B, C, D, E of that graph:
IS_VALID_ORDER: True
VIOLATED_EDGE: None
These examples only demonstrate the format. Do NOT copy their values; answer for the actual graph and order above.
"""


def row_extras(inst, graph):
    e, bad = inst["expected"], inst["expected"]["violated"]
    position = {v: i for i, v in enumerate(inst["order"])}
    span = min((abs(position[u] - position[v]) for u, v in bad), default=None)     # the easiest violation to see
    depth = alg.longest_path_edges(graph)
    return {"Kind": inst["kind"],
            "Violations": "0 (valid)" if not bad else "1" if len(bad) == 1 else "2-3" if len(bad) <= 3 else "4+",
            "Violation Span": "n/a (valid)" if span is None else "adjacent" if span == 1 else "near (2-5)" if span <= 5 else "far (6+)",
            "DAG Depth": "shallow (<=3)" if depth <= 3 else "medium (4-8)" if depth <= 8 else "deep (9+)",
            "Expected Valid": e["valid"],
            "Expected Violated": "; ".join(f"{u}->{v}" for u, v in e["violated"]) or "None"}


def score(inst, response):
    e = inst["expected"]
    valid = tr.parse_bool(tr.label_value(response, "IS_VALID_ORDER"))
    edge = tr.parse_edge(tr.label_value(response, "VIOLATED_EDGE"), names=tr.vertex_names(inst))
    valid_score = 40 if valid == e["valid"] else 0
    if e["valid"]:
        edge_score = 60 if edge is None else 0
    else:
        edge_score = 60 if edge not in (None, tr.UNPARSED) and list(edge) in e["violated"] else 0
    shown = edge if edge in (None, tr.UNPARSED) else "->".join(edge)
    return {"Parsed": "no" if valid == edge == tr.UNPARSED else "yes",
            "Unreadable Lines": [valid, edge].count(tr.UNPARSED),
            "Score": valid_score + edge_score, "Valid Score": valid_score, "Violated Edge Score": edge_score,
            "Predicted Valid": valid, "Predicted Violated Edge": "None" if shown is None else shown}


if __name__ == "__main__":
    tr.slm_main(NAME)
