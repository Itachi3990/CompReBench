"""CSP Task Type 4 (Variable / Value Ordering Heuristics) on graph coloring.

For every graph, STATES_PER_GRAPH items are built. An item is a partial
coloring (a random part of the graph's reference coloring). The SLM must:

  PART 1 (MRV) name the uncolored vertex that the Minimum Remaining Values
         heuristic colors next;
  PART 2 (LCV) order the remaining colors of a GIVEN uncolored vertex by the
         Least Constraining Value heuristic.

Why each part has exactly one correct answer: both heuristics are only
ambiguous when there are ties, and the prompt fixes every tie-break.
  MRV: fewest remaining colors -> then most uncolored neighbors -> then the
       smallest vertex number. The last rule never ties, so one vertex wins.
  LCV: colors sorted by how many uncolored neighbors would lose them, smallest
       first; equal counts keep the color-list order. That is one ordering.
Both are computed by graph_coloring.py, so the judge is deterministic.

The LCV vertex is never the MRV answer, so part 2 does not reveal part 1, and a
wrong part 1 does not spoil part 2. Items are built so the three MRV tie
situations (no tie / decided by uncolored neighbors / decided by vertex number)
appear about equally often, and so the LCV counts are not all equal whenever
possible (otherwise the answer is just the color-list order).

BIAS CONTROLS
    LCV vertex   cycles over remaining-color counts (2 / 3 / 4+, as far as the
                 graph's color list allows) and over the first / middle / last
                 third of the vertex list, so difficulty and place are balanced.
    Part order   half the items ask LCV first, half MRV first (PART_ORDERS).
    Example      the format example's values are drawn per item and never
                 equal the true answers, so copying it can never score.
    The judge adds "LCV Vertex Colors" and "LCV Vertex Position" columns and
    breakdowns by them and by Part Order.

Each item is asked twice: with edge weights in the graph description and
without them (see ENCODINGS). Weights never matter for coloring, so the paired
scores show whether irrelevant numbers distract the model.
"""
import json
import sys
import os
import math
import random
import re

import graph_coloring_common as common
from graph_coloring import GraphColoring, colors_in_text
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import answer_format as af  # noqa: E402

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration (LM Studio)
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_STUDIO_MODEL = "qwen3-4b-instruct-2507"
SLM_TEMPERATURE = 0.3

# Graph selection (deterministic: graphs are taken in file order)
TIERS = ["small", "medium", "large"]        # small 6-10, medium 11-25, large 26-50 vertices
DENSITIES = ["sparse", "dense"]
NUMBER_OF_GRAPHS_PER_CELL = None            # None = all 10 graphs of each (tier, density); else the first N
ENCODINGS = ["weighted", "unweighted"]      # each item is asked once per encoding
NUMBER_OF_PROMPTS_PER_ITEM = 1              # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                    # None = all prompts; else this many, stratified (pairs kept together)
MENTION_WEIGHTS_IRRELEVANT = False          # True adds "edge weights do not matter" to the rules

# Item generation
STATES_PER_GRAPH = 2                        # items per graph
STATE_SEED = 42                             # item j of a graph uses random.Random(f"{STATE_SEED}:{graph_id}:{j}")
COLORED_SHARE = (0.20, 0.60)                # share of vertices already colored
MRV_TIE_CYCLE = ["none", "degree", "name"]  # target MRV tie situation, cycled over items
LCV_SIZE_CYCLE = ["2", "3", "4+"]           # wanted number of remaining colors of the LCV vertex
POSITIONS = ["early", "middle", "late"]     # wanted place of the LCV vertex in the vertex list (thirds)
PART_ORDERS = ["mrv_first", "lcv_first"]    # the two items of a graph get different part orders

files = common.TaskFiles(LM_STUDIO_MODEL, "gc_heuristics")

# ============================================================================
# PROMPT
# ============================================================================

HEURISTICS_PROMPT = """DO NOT USE THE INTERNET.
You are given an undirected graph and a coloring of some of its vertices.

GRAPH COLORING RULES:
- Every vertex must get exactly one color from this list, in this order: {colors}.
- The order of this color list matters. The first color in the list is the earliest, the last color is the latest. The LCV part below uses this order to break ties.
- Two vertices joined by an edge must NOT have the same color.{weights_note}

GRAPH:
{graph}

CURRENT COLORING:
Each line gives one vertex and its color. "uncolored" means the vertex has no color yet.
{coloring}

DEFINITIONS:
- The neighbors of a vertex are the vertices joined to it by an edge.
- The remaining colors of an uncolored vertex are the colors from the list that none of its colored neighbors has.

YOUR TASK has two parts. The two parts are independent: answer each one on its own. Do not color any vertex and do not try to finish the coloring.

{parts}

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
{format_lines}
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values:
{example_lines}
Do not write anything after the answer.
{closing}"""

MRV_PART = """PART {k} (MRV, minimum remaining values): find the uncolored vertex that should be colored next.
1. Choose the uncolored vertex with the fewest remaining colors.
2. If several uncolored vertices are tied, choose among them the one with the most uncolored neighbors.
3. If they are still tied, choose the one with the smallest number (for example, V2 comes before V10)."""

LCV_PART = """PART {k} (LCV, least constraining value): order the remaining colors of vertex {lcv_vertex}.
1. For each remaining color of {lcv_vertex}, count the uncolored neighbors of {lcv_vertex} that still have that color among their own remaining colors. (These neighbors would lose that color if {lcv_vertex} took it.)
2. List the remaining colors of {lcv_vertex} from the smallest count to the largest count.
3. If two or more colors have the same count (a tie), put the color that comes EARLIER in the color list (see the GRAPH COLORING RULES above) first. Do not sort tied colors alphabetically. Example, for a hypothetical list "Red, Green, Blue": if Blue and Red both have count 1, write Red before Blue, because Red is earlier in the list."""

WEIGHTS_NOTE = "\n- Edge weights have nothing to do with coloring. Ignore them."


def build_prompt(graph: GraphColoring, coloring: dict, lcv_vertex: str, encoding: str,
                 part_order: str = "mrv_first", example: dict = None) -> str:
    """Prompt describing the graph, the coloring and the LCV vertex.
    ``part_order`` is "mrv_first" or "lcv_first"; ``example`` holds the values
    of the format example ({"mrv": vertex, "lcv": [colors]})."""
    weighted = encoding == "weighted"
    ex = example or {"mrv": "V3", "lcv": [graph.colors[1], graph.colors[0]]}
    mrv_k, lcv_k = (1, 2) if part_order == "mrv_first" else (2, 1)
    mrv = (MRV_PART.format(k=mrv_k),
           f"MRV_VERTEX: the vertex you chose in part {mrv_k}", f"MRV_VERTEX: {ex['mrv']}")
    lcv = (LCV_PART.format(k=lcv_k, lcv_vertex=lcv_vertex),
           f"LCV_ORDER: a JSON list of the remaining colors of {lcv_vertex}, in the order of part {lcv_k}",
           f"LCV_ORDER: {json.dumps(ex['lcv'])}")
    first, second = (mrv, lcv) if part_order == "mrv_first" else (lcv, mrv)
    return HEURISTICS_PROMPT.format(explain=af.explain(af.graph_sentences(graph.num_vertices)), closing=af.closing(af.graph_sentences(graph.num_vertices)),
        colors=", ".join(graph.colors),
        weights_note=WEIGHTS_NOTE if weighted and MENTION_WEIGHTS_IRRELEVANT else "",
        graph=graph.graph_description(weighted=weighted),
        coloring=graph.coloring_description(coloring),
        parts=first[0] + "\n\n" + second[0], format_lines=first[1] + "\n" + second[1],
        example_lines=first[2] + "\n" + second[2])


# ============================================================================
# ITEM GENERATION
# ============================================================================

def make_items(graph: GraphColoring, graph_index: int) -> list:
    """STATES_PER_GRAPH items for the graph, deterministically.

    Each item is a random part of the reference coloring (COLORED_SHARE of the
    vertices); every uncolored vertex then still has its reference color left,
    so no domain is empty. The item's target MRV tie situation cycles through
    MRV_TIE_CYCLE; up to 400 random states are tried and the first one that
    matches the target and has an informative LCV vertex is used (fallbacks:
    matching target only, then informative only, then any state).

    The LCV vertex is an uncolored vertex other than the MRV answer, with at
    least 2 remaining colors and at least one uncolored neighbor, preferring
    one whose counts are not all equal.

    Returns a list of dicts: item_number, coloring, colored, lcv_vertex,
    target_tie, plus the true answers (mrv, lcv) for logging.
    """
    ref = graph.reference_coloring
    n = graph.num_vertices
    items = []
    sizes = [b for b in LCV_SIZE_CYCLE if b == "2" or len(graph.colors) >= int(b[0])]   # possible buckets
    for j in range(1, STATES_PER_GRAPH + 1):
        slot = graph_index * STATES_PER_GRAPH + j - 1
        target = MRV_TIE_CYCLE[slot % len(MRV_TIE_CYCLE)]
        gslot = list(common.all_graphs()).index(graph.graph_id) * STATES_PER_GRAPH + j - 1   # over all graphs
        want_pos = POSITIONS[gslot % len(POSITIONS)]
        want_size = sizes[(gslot // len(POSITIONS)) % len(sizes)]
        rng = random.Random(f"{STATE_SEED}:{graph.graph_id}:{j}")
        best, best_rank = None, None
        for _ in range(400):
            lo, hi = math.ceil(COLORED_SHARE[0] * n), math.floor(COLORED_SHARE[1] * n)
            k = min(max(1, rng.randint(min(lo, hi), max(lo, hi))), n - 2)
            chosen = set(rng.sample(graph.vertices, k))
            coloring = graph.check_coloring({v: ref[v] for v in graph.vertices if v in chosen})
            mrv = graph.mrv_choice(coloring)
            options = [v for v in graph.vertices
                       if v not in coloring and v != mrv["vertex"]
                       and len(graph.domain(v, coloring)) >= 2
                       and graph.uncolored_neighbor_count(v, coloring) >= 1]
            if not options:
                continue
            lcv_vertex, key = _pick_lcv_vertex(graph, coloring, options, want_size, want_pos, rng)
            rank = (mrv["tie_break"] == target,) + key
            if best_rank is None or rank > best_rank:
                best, best_rank = (coloring, lcv_vertex, mrv), rank
            if all(rank):
                break
        if best is None:
            raise RuntimeError(f"could not build heuristics item {j} for {graph.graph_id}")
        coloring, lcv_vertex, mrv = best
        truth = expected_answers(graph, coloring, lcv_vertex)
        ex_rng = random.Random(f"{STATE_SEED}:{graph.graph_id}:{j}:example")
        items.append({"item_number": j, "coloring": coloring, "colored": len(coloring),
                      "lcv_vertex": lcv_vertex, "target_tie": target,
                      "target_size": want_size, "target_position": want_pos,
                      "part_order": PART_ORDERS[(graph_index + j) % 2],
                      "example": _example(graph, {mrv["vertex"], lcv_vertex}, truth["lcv"]["order"], ex_rng)})
    return items


def size_bucket(k: int) -> str:
    """Number of remaining colors of the LCV vertex as a difficulty bucket."""
    return "2" if k <= 2 else "3" if k == 3 else "4+"


def position_of(graph: GraphColoring, vertex: str) -> str:
    """Which third of the vertex list (and so of the prompt) the vertex is in."""
    return POSITIONS[min(2, 3 * graph.vertices.index(vertex) // graph.num_vertices)]


def _pick_lcv_vertex(graph, coloring, options, want_size, want_pos, rng):
    """The LCV vertex among ``options``, preferring (in this order) an
    informative vertex, the wanted number of remaining colors, the wanted
    position. Returns (vertex, key)."""
    groups = {}
    for v in options:
        key = (size_bucket(len(graph.domain(v, coloring))) == want_size, position_of(graph, v) == want_pos)
        groups.setdefault(key, []).append(v)
    for key in sorted(groups, reverse=True):
        informative = [v for v in groups[key] if graph.lcv_order(coloring, v)["informative"]]
        if informative:
            return rng.choice(informative), (True,) + key
    key = max(groups)
    return rng.choice(groups[key]), (False,) + key


def _example(graph: GraphColoring, exclude: set, true_order: list, rng: random.Random) -> dict:
    """Values for the format example that are NOT the true answers."""
    vertices = [v for v in graph.vertices if v not in exclude]
    while True:
        order = rng.sample(graph.colors, 2)
        if order != true_order:
            return {"mrv": rng.choice(vertices), "lcv": order}


def expected_answers(graph: GraphColoring, coloring: dict, lcv_vertex: str) -> dict:
    mrv = graph.mrv_choice(coloring)
    lcv = graph.lcv_order(coloring, lcv_vertex)
    return {"mrv": mrv, "lcv": lcv}


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    items = []
    for graph in common.select_graphs(TIERS, DENSITIES, NUMBER_OF_GRAPHS_PER_CELL):
        for it in make_items(graph, common.graph_index(graph)):
            items.append({"graph_id": graph.graph_id, "tier": graph.meta["tier"],
                          "density_label": graph.meta["density_label"], **it})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, graph: GraphColoring) -> dict:
    exp = expected_answers(graph, combo["coloring"], combo["lcv_vertex"])
    return {
        "Colored Vertices": combo["colored"],
        "Coloring": json.dumps(combo["coloring"]),
        "LCV Vertex": combo["lcv_vertex"],
        "Expected MRV Vertex": exp["mrv"]["vertex"],
        "MRV Remaining Colors": exp["mrv"]["remaining"],
        "MRV Tie Break": exp["mrv"]["tie_break"],
        "Expected LCV Order": json.dumps(exp["lcv"]["order"]),
        "LCV Counts": json.dumps(exp["lcv"]["counts"]),
        "LCV Informative": exp["lcv"]["informative"],
        "Part Order": combo.get("part_order", "mrv_first"),
        "Example Values": json.dumps(combo.get("example")) if combo.get("example") else "",
    }


def run_slm_inference():
    common.run_inference(
        "GRAPH COLORING HEURISTICS (MRV / LCV) TESTER", files, make_combinations,
        lambda c, g: build_prompt(g, c["coloring"], c["lcv_vertex"], c["encoding"],
                                  c.get("part_order", "mrv_first"), c.get("example")),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['colored']} colored, LCV vertex {c['lcv_vertex']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=STATE_SEED)


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

# "MRV_VERTEX: V3", "MRV vertex = v3", "**MRV_VERTEX:** \"V3\"", "MRV: V3"
MRV_RE = re.compile(r"\bMRV(?:[_ ]?VERTEX)?\b\W{0,6}?[:=][^\n\w]{0,8}V\s*(\d+)\b", re.IGNORECASE)
LCV_LABEL_RE = re.compile(r"\bLCV(?:[_ ]?ORDER)?\b\W{0,6}?[:=]", re.IGNORECASE)


def parse_response(response: str) -> dict:
    """Extract the MRV vertex and the LCV color order.

    MRV: the last "MRV_VERTEX: Vx" (any case, quotes, markdown, "MRV: Vx").
    LCV: the color names written after the last "LCV_ORDER:" label, up to the
    end of that line, or of the list if it is spread over several lines. JSON
    syntax does not matter: ["Green", "Red"], [green, red], Green, Red and
    "Green (0), Red (2)" all give [Green, Red]. A color written twice counts once
    (at its first position) and makes the list unclean.

    Returns a dict with mrv (vertex or None), lcv (list of colors or None),
    mrv_label, lcv_label, lcv_clean.
    """
    text = common.strip_reasoning(str(response))
    out = {"mrv": None, "lcv": None, "mrv_label": False, "lcv_label": False, "lcv_clean": False}
    mrv = list(MRV_RE.finditer(text))
    if mrv:
        out["mrv_label"] = True
        out["mrv"] = f"V{int(mrv[-1].group(1))}"
    labels = list(LCV_LABEL_RE.finditer(text))
    if labels:
        out["lcv_label"] = True
        region = text[labels[-1].end():]
        nxt = MRV_RE.search(region)
        if nxt:
            region = region[:nxt.start()]
        stripped = region.lstrip()
        if stripped.startswith("[") and "]" in stripped:
            region = stripped[:stripped.index("]") + 1]       # a list, possibly over several lines
        else:
            region = stripped.split("\n", 1)[0]
        found = colors_in_text(region)
        order = list(dict.fromkeys(found))
        out["lcv"] = order
        out["lcv_clean"] = len(order) == len(found)
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → MRV vertex      : exactly the vertex chosen by the three MRV rules
#  50 pts → LCV order       : 20 x Jaccard similarity between the listed colors and the true
#                             remaining colors of the LCV vertex, plus 30 x the share of color
#                             pairs (from the true order) that appear in the same relative order
#                             in the answer (a pair with a missing color counts as wrong).
#                             An exactly right order gets all 50.
#  not scored → format check          : 5 for an MRV_VERTEX line, 5 for an LCV_ORDER line without repeats.

def score_response(response: str, graph: GraphColoring, coloring: dict, lcv_vertex: str) -> dict:
    """Score one response against the answers recomputed from graph_coloring.py."""
    exp = expected_answers(graph, coloring, lcv_vertex)
    true_mrv, true_order = exp["mrv"]["vertex"], exp["lcv"]["order"]
    parsed = parse_response(response)

    mrv_ok = parsed["mrv"] == true_mrv
    pred = parsed["lcv"] or []
    pset, tset = set(pred), set(true_order)
    jaccard = len(pset & tset) / len(pset | tset) if pset | tset else 0.0
    pairs = [(a, b) for i, a in enumerate(true_order) for b in true_order[i + 1:]]
    pos = {c: i for i, c in enumerate(pred)}
    in_order = sum(a in pos and b in pos and pos[a] < pos[b] for a, b in pairs)
    pair_share = in_order / len(pairs) if pairs else float(pred == true_order)
    lcv_exact = pred == true_order

    result = {
        "parsed": parsed["mrv"] is not None or parsed["lcv"] is not None,
        "mrv": parsed["mrv"], "expected_mrv": true_mrv, "mrv_correct": mrv_ok,
        "mrv_tie_break": exp["mrv"]["tie_break"], "mrv_remaining": exp["mrv"]["remaining"],
        "lcv": parsed["lcv"], "expected_lcv": true_order, "lcv_exact": lcv_exact,
        "lcv_counts": exp["lcv"]["counts"], "lcv_informative": exp["lcv"]["informative"],
        "lcv_set_correct": pset == tset, "pairs_in_order": f"{in_order}/{len(pairs)}",
        "mrv_score": 50.0 if mrv_ok else 0.0,
        "lcv_score": 50.0 if lcv_exact else round(20 * jaccard + 30 * pair_share, 2),
        "format_score": 5.0 * parsed["mrv_label"] + 5.0 * (parsed["lcv_label"] and parsed["lcv_clean"]),
    }
    result["total_score"] = round(result["mrv_score"] + result["lcv_score"], 2)
    return result


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "MRV Score (50)", "LCV Score (50)", "Format Check (0-10, not scored)",
    "LLM MRV Vertex", "MRV Correct", "LLM LCV Order", "LCV Exact", "LCV Set Correct",
    "LCV Pairs In Order", "LCV Vertex Colors", "LCV Vertex Position", "Parsed", "Judge Note",
]
METRICS = [("MRV Acc", "MRV Correct", "bool"), ("LCV Exact", "LCV Exact", "bool"),
           ("Avg LCV", "LCV Score (50)", "mean")]


def score_row(row: dict, graph: GraphColoring):
    coloring = common.coloring_from_json(row["Coloring"])
    sc = score_response(row["Raw Response"], graph, coloring, row["LCV Vertex"])
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected MRV Vertex") and (row["Expected MRV Vertex"] != sc["expected_mrv"]
                                           or json.loads(row["Expected LCV Order"]) != sc["expected_lcv"]):
        note += " | WARNING: logged expected answers differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"],
        "MRV Score (50)": sc["mrv_score"],
        "LCV Score (50)": sc["lcv_score"],
        "Format Check (0-10, not scored)": sc["format_score"],
        "LLM MRV Vertex": sc["mrv"] or "",
        "MRV Correct": sc["mrv_correct"],
        "LLM LCV Order": json.dumps(sc["lcv"]) if sc["lcv"] is not None else "",
        "LCV Exact": sc["lcv_exact"],
        "LCV Set Correct": sc["lcv_set_correct"],
        "LCV Pairs In Order": sc["pairs_in_order"],
        "LCV Vertex Colors": size_bucket(len(graph.domain(row["LCV Vertex"], coloring))),
        "LCV Vertex Position": position_of(graph, row["LCV Vertex"]),
        "Parsed": sc["parsed"],
        "Judge Note": note,
    }
    rem = graph.domains(coloring)
    detail = "\n".join([
        graph.coloring_description(coloring),
        f"  MRV (50): {sc['mrv_score']:.2f}  [LLM={sc['mrv']}  expected={sc['expected_mrv']}  "
        f"({sc['mrv_remaining']} remaining colors, tie decided by: {sc['mrv_tie_break']})]",
        f"  LCV (50): {sc['lcv_score']:.2f}  [vertex {row['LCV Vertex']}, remaining {rem[row['LCV Vertex']]}, "
        f"counts {sc['lcv_counts']}]",
        f"      expected : {sc['expected_lcv']}",
        f"      LLM      : {sc['lcv']}   (pairs in order {sc['pairs_in_order']})",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}",
    ])
    return updates, detail


def run_heuristics_judge():
    common.run_judge(
        "GRAPH COLORING HEURISTICS (MRV / LCV)", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[("MRV Tie Break", "BREAKDOWN BY MRV TIE SITUATION "
                           "(none = unique fewest; degree = decided by uncolored neighbors; "
                           "name = decided by vertex number)", MRV_TIE_CYCLE),
                          ("LCV Informative", "BREAKDOWN BY LCV INFORMATIVENESS "
                           "(False = all counts equal, answer is the color-list order)", ["True", "False"]),
                          ("LCV Vertex Colors", "BREAKDOWN BY TARGET DIFFICULTY "
                           "(number of remaining colors of the LCV vertex)", LCV_SIZE_CYCLE),
                          ("LCV Vertex Position", "BREAKDOWN BY TARGET POSITION "
                           "(third of the vertex list the LCV vertex is in)", POSITIONS),
                          ("Part Order", "BREAKDOWN BY PART ORDER (which question came first in the prompt)",
                           PART_ORDERS)])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_heuristics_judge()
