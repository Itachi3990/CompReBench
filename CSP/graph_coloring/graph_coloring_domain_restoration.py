"""Graph coloring DOMAIN RESTORATION: the reverse of domain reduction (backtracking).

When a backtracking search undoes an assignment, the vertex loses its color and
the colors that assignment had removed from its neighbors may come back. The
SLM sees a graph with a partial coloring and is told that one colored vertex X
is UNCOLORED. It must write:
    OLD_DOMAINS     the domain of every UNCOLORED neighbor of X before the removal
    NEW_DOMAINS     the domain of the same vertices after the removal
    CLEARED_DOMAIN  the domain of X itself after the removal
Only the uncolored neighbors of X can change, so only they are asked (not every
vertex). The color c of X comes back to a neighbor Y only if no OTHER colored
neighbor of Y also has c. Neighbors where c stays blocked are the real test: a
model that simply "adds c back to every neighbor" gets them wrong.

ITEMS: ITEMS_PER_GRAPH per graph. The coloring is a random part of the graph's
reference coloring (COLORED_SHARE of the vertices); X is a colored vertex with
at least one uncolored neighbor. Balanced by cycling over the items:
    variant   some_blocked (c stays blocked for at least one uncolored neighbor) /
              none_blocked (c comes back to every uncolored neighbor)
    position  where X sits in the vertex list: early / middle / late third
Every item restores at least one color. Each item is asked with and without
edge weights (see ENCODINGS); weights never matter for coloring. Items are built
deterministically from ITEM_SEED. The format example gets random values per item.

SCORING (100, deterministic, see domain_restoration_core.py): scope 15, old
domains 25, new domains 25, cleared vertex 15, restored (vertex, color) pairs F1 20.
Output format is reported ("Format Check") but not scored.
"""
import json
import math
import os
import random
import re
import sys

import graph_coloring_common as common
from graph_coloring import GraphColoring, colors_in_text, vertex_key

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import domain_restoration_core as core  # noqa: E402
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
ITEMS_PER_GRAPH = 2
ITEM_SEED = 42                              # item j uses random.Random(f"{ITEM_SEED}:{graph_id}:{j}")
COLORED_SHARE = (0.4, 0.8)                  # share of vertices colored before the removal
POSITIONS = ["early", "middle", "late"]
GENERATION_TRIES = 200

files = common.TaskFiles(LM_STUDIO_MODEL, "gc_domain_restoration")

# ============================================================================
# PROMPT
# ============================================================================

RESTORATION_PROMPT = """DO NOT USE THE INTERNET.
You are given an undirected graph and a coloring of some of its vertices. A search that colors the graph step by step now takes back one of its steps: one vertex loses its color.

GRAPH COLORING RULES:
- Every vertex must get exactly one color from this list: {colors}.
- Two vertices joined by an edge must NOT have the same color.{weights_note}

GRAPH:
{graph}

CURRENT COLORING (before the removal):
Each line gives one vertex and its color. "uncolored" means the vertex has no color yet.
{coloring}

REMOVAL:
Vertex {vertex} loses its color {color}. After the removal, {vertex} is uncolored and every other vertex keeps its color.

DEFINITIONS:
- The neighbors of a vertex are the vertices joined to it by an edge.
- The domain of an uncolored vertex is the list of colors from the color list that no colored neighbor has.

YOUR TASK:
1. Find the UNCOLORED neighbors of {vertex}: the vertices joined to {vertex} by an edge that are uncolored in the coloring above. Only their domains can change.
2. For each of them, write its domain BEFORE the removal and its domain AFTER the removal.
3. Write the domain of {vertex} itself AFTER the removal.
Do not make any other deductions and do not try to color the graph.

OUTPUT FORMAT:
{explain}The answer is exactly three lines:
OLD_DOMAINS: a JSON object with one key per uncolored neighbor of {vertex}, in vertex order (V1, V2, ...); each value is the JSON list of its colors BEFORE the removal, in the order of the color list
NEW_DOMAINS: a JSON object with the same keys; each value is the JSON list of its colors AFTER the removal, in the order of the color list
CLEARED_DOMAIN: the JSON list of the colors {vertex} can take after the removal, in the order of the color list
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values:
{example}
Do not write anything after the answer.
{closing}"""

WEIGHTS_NOTE = "\n- Edge weights have nothing to do with coloring. Ignore them."


def build_prompt(graph: GraphColoring, coloring: dict, vertex: str, encoding: str,
                 example: str = None) -> str:
    """Prompt describing the graph, the coloring and the removal (never the reference coloring)."""
    weighted = encoding == "weighted"
    c = graph.colors
    return RESTORATION_PROMPT.format(explain=af.explain(af.graph_sentences(graph.num_vertices)), closing=af.closing(af.graph_sentences(graph.num_vertices)),
        colors=", ".join(c),
        weights_note=WEIGHTS_NOTE if weighted and MENTION_WEIGHTS_IRRELEVANT else "",
        graph=graph.graph_description(weighted=weighted),
        coloring=graph.coloring_description(coloring),
        vertex=vertex, color=coloring[vertex],
        example=example or (f'OLD_DOMAINS: {{"V2": ["{c[1]}"], "V5": ["{c[0]}", "{c[2]}"]}}\n'
                            f'NEW_DOMAINS: {{"V2": ["{c[0]}", "{c[1]}"], "V5": ["{c[0]}", "{c[2]}"]}}\n'
                            f'CLEARED_DOMAIN: ["{c[0]}", "{c[2]}"]'))


# ============================================================================
# GROUND TRUTH
# ============================================================================

def expected(graph: GraphColoring, coloring: dict, vertex: str) -> dict:
    """Truth for uncoloring ``vertex`` (see core.make_truth); colors in list order."""
    coloring = graph.check_coloring(coloring)          # validated once; _domain skips the check
    after = {v: c for v, c in coloring.items() if v != vertex}
    scope = sorted((u for u in graph.neighbors(vertex) if u not in coloring), key=vertex_key)
    return core.make_truth(vertex, scope, {u: graph._domain(u, coloring) for u in scope},
                           {u: graph._domain(u, after) for u in scope}, graph._domain(vertex, after))


def position_of(graph: GraphColoring, vertex: str) -> str:
    return POSITIONS[min(2, 3 * graph.vertices.index(vertex) // graph.num_vertices)]


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _example(graph: GraphColoring, truth: dict, rng: random.Random) -> str:
    """Format-example lines whose values are not the true answer."""
    colors = graph.colors

    def pick(k):
        chosen = set(rng.sample(colors, k))
        return [c for c in colors if c in chosen]

    for _ in range(100):
        a, b = sorted(rng.sample(graph.vertices, 2), key=vertex_key)
        old_a = pick(rng.randint(1, 2))
        back = rng.choice([c for c in colors if c not in old_a])
        old_b = pick(rng.randint(1, 2))
        cleared = pick(rng.randint(1, min(3, len(colors))))
        if cleared != truth["cleared"]:
            new_a = [c for c in colors if c in old_a or c == back]
            return (f"OLD_DOMAINS: {json.dumps({a: old_a, b: old_b})}\n"
                    f"NEW_DOMAINS: {json.dumps({a: new_a, b: old_b})}\n"
                    f"CLEARED_DOMAIN: {json.dumps(cleared)}")
    return None


def make_items(graph: GraphColoring, index: int) -> list:
    """ITEMS_PER_GRAPH items: (coloring, uncolored vertex) pairs, balanced over
    the variant and the position of the vertex (``index`` = graph position in
    its (tier, density) cell)."""
    ref, n = graph.reference_coloring, graph.num_vertices
    lo, hi = math.ceil(COLORED_SHARE[0] * n), math.floor(COLORED_SHARE[1] * n)
    items = []
    for j in range(ITEMS_PER_GRAPH):
        slot = index * ITEMS_PER_GRAPH + j
        want = (core.VARIANTS[slot % 2], POSITIONS[(slot // 2) % 3])
        rng = random.Random(f"{ITEM_SEED}:{graph.graph_id}:{j}")
        best = None
        for _ in range(GENERATION_TRIES):
            k = min(max(2, rng.randint(min(lo, hi), max(lo, hi))), n - 1)
            chosen = set(rng.sample(graph.vertices, k))
            coloring = {v: ref[v] for v in graph.vertices if v in chosen}
            for v in rng.sample(sorted(chosen, key=vertex_key), len(chosen)):
                t = expected(graph, coloring, v)
                if not t["scope"] or not any(t["restored"].values()):
                    continue
                variant = "some_blocked" if t["blocked"] else "none_blocked"
                key = (variant == want[0], position_of(graph, v) == want[1])
                if best is None or key > best[0]:
                    best = (key, coloring, v, t)
                if all(key):
                    break
            if best and all(best[0]):
                break
        if best is None:
            raise RuntimeError(f"no restoration item found for {graph.graph_id} item {j + 1}")
        _, coloring, vertex, t = best
        items.append({"item_number": j + 1, "coloring": graph.check_coloring(coloring),
                      "vertex": vertex, "color": coloring[vertex], "want": f"{want[0]}/{want[1]}",
                      "example": _example(graph, t, random.Random(f"{ITEM_SEED}:{graph.graph_id}:{j}:example"))})
    return items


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
    coloring, vertex = combo["coloring"], combo["vertex"]
    t = expected(graph, coloring, vertex)
    return {
        "Colored Vertices": len(coloring),
        "Coloring": json.dumps(coloring),
        "Removed Vertex": vertex,
        "Removed Color": coloring[vertex],
        "Removed Position": position_of(graph, vertex),
        "Scope Size": len(t["scope"]),
        "Blocked Vertices": json.dumps(t["blocked"]),
        "Variant": "some_blocked" if t["blocked"] else "none_blocked",
        "Wanted": combo["want"],
        "Example Values": combo.get("example") or "",
        "Expected": json.dumps({k: t[k] for k in ("old", "new", "cleared")}),
    }


def run_slm_inference():
    common.run_inference(
        "GRAPH COLORING DOMAIN RESTORATION TESTER", files, make_combinations,
        lambda c, g: build_prompt(g, c["coloring"], c["vertex"], c["encoding"], c.get("example")),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['tier']}/{c['density_label']}, uncolor {c['vertex']} = {c['color']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED)


# ============================================================================
# RESPONSE PARSING + SCORING  (see domain_restoration_core.py)
# ============================================================================

KEY_RE = re.compile(r"[\"'`*]*\bV\s*(\d+)\b[\"'`*]*\s*[:=]", re.IGNORECASE)


def _key(k):
    m = re.search(r"\bV\s*(\d+)", str(k), re.IGNORECASE)
    return f"V{int(m.group(1))}" if m else None


def _colors(text: str) -> set:
    return set(colors_in_text(text))


def parse_response(response: str) -> dict:
    return core.parse_response(response, KEY_RE, _key, _colors)


def score_response(response: str, graph: GraphColoring, coloring: dict, vertex: str) -> dict:
    t = expected(graph, coloring, vertex)
    p = parse_response(response)
    return {**core.score(t, p), "truth": t, "response": p}


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = core.SCORE_COLUMNS


def score_row(row: dict, graph: GraphColoring):
    coloring = common.coloring_from_json(row["Coloring"])
    vertex = row["Removed Vertex"]
    sc = score_response(row["Raw Response"], graph, coloring, vertex)
    t, p = sc["truth"], sc["response"]

    def ordered(s):
        return sorted(s, key=lambda c: graph.colors.index(c) if c in graph.colors else 99)

    updates = core.score_updates(sc, p, ordered)
    if row.get("Expected") and json.loads(row["Expected"]) != {k: t[k] for k in ("old", "new", "cleared")}:
        updates["Judge Note"] += " | WARNING: logged Expected differs from recomputed ground truth"
    detail = "\n".join([
        graph.coloring_description(coloring),
        f"REMOVAL: {vertex} loses {coloring[vertex]}   scope (uncolored neighbors): {t['scope']}",
        f"  color stays blocked for: {t['blocked'] or 'none'}",
        f"  expected OLD: {t['old']}", f"  expected NEW: {t['new']}", f"  expected CLEARED: {t['cleared']}",
        f"  LLM      OLD: {updates['LLM Old Domains'] or None}",
        f"  LLM      NEW: {updates['LLM New Domains'] or None}",
        f"  LLM  CLEARED: {updates['LLM Cleared Domain'] or None}",
        *core.score_lines(sc, t)])
    updates["Scope Bucket"] = core.scope_bucket(len(t["scope"]))
    return updates, detail


def run_restoration_judge():
    common.run_judge(
        "GRAPH COLORING DOMAIN RESTORATION", files, SCORE_COLUMNS + ["Scope Bucket"], score_row, core.METRICS,
        extra_breakdowns=[
            ("Variant", "BREAKDOWN BY VARIANT (does the color stay blocked for some uncolored neighbor?)",
             core.VARIANTS),
            ("Removed Position", "BREAKDOWN BY POSITION OF THE UNCOLORED VERTEX IN THE VERTEX LIST", POSITIONS),
            ("Scope Bucket", "BREAKDOWN BY NUMBER OF UNCOLORED NEIGHBORS ASKED", core.SCOPE_BUCKETS),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_restoration_judge()
