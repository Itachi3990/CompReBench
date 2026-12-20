"""CSP Task Type 3 (Domain Reduction / Forward Checking) on graph coloring.

For every graph, MOVES_PER_GRAPH items are built. An item is a partial coloring
(a random part of the graph's reference coloring) plus one legal move: an
uncolored vertex gets a color. The SLM must write the domain of every vertex
after the move: a colored vertex keeps only its own color, an uncolored vertex
keeps every color that no colored neighbor has.

Each item is asked twice: with edge weights in the graph description and
without them (see ENCODINGS). Weights never matter for coloring, so the paired
scores show whether irrelevant numbers distract the model.

Items are built deterministically from MOVE_SEED. The judge
(run_domain_reduction_judge) is fully deterministic: it recomputes the domains
with graph_coloring.py and compares exactly, with no LLM involved.
"""
import ast
import sys
import os
import json
import math
import random
import re

import graph_coloring_common as common
from graph_coloring import COLOR_RE, GraphColoring, normalize_color, normalize_vertex, vertex_key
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
MOVES_PER_GRAPH = 2                         # items per graph, each with its own coloring and move vertex
MOVE_SEED = 42                              # item j of a graph uses random.Random(f"{MOVE_SEED}:{graph_id}:{j}")
COLORED_SHARE = (0.25, 0.60)                # share of vertices already colored before the move
MOVE_FROM_REFERENCE = True                  # True: the move color is the reference color; False: random legal color

files = common.TaskFiles(LM_STUDIO_MODEL, "gc_domain_reduction")

# ============================================================================
# PROMPT
# ============================================================================

DOMAIN_REDUCTION_PROMPT = """DO NOT USE THE INTERNET.
You are given an undirected graph and a coloring of some of its vertices.

GRAPH COLORING RULES:
- Every vertex must get exactly one color from this list: {colors}.
- Two vertices joined by an edge must NOT have the same color.{weights_note}

GRAPH:
{graph}

CURRENT COLORING:
Each line gives one vertex and its color. "uncolored" means the vertex has no color yet.
{coloring}

MOVE:
The uncolored vertex {move_vertex} is now colored {move_color}.

YOUR TASK:
After this move, write down the domain of every vertex. The domain of a vertex is the list of colors it can still take:
- For a colored vertex (the vertices colored above, plus {move_vertex} after the move), the domain is only its own color.
- For an uncolored vertex, the domain is every color from the list that is NOT the color of any colored vertex joined to it by an edge.
Do not make any other deductions and do not try to color the graph. Only remove colors that a colored neighbor already has.

OUTPUT FORMAT:
{explain}The answer is exactly one line that starts with "UPDATED_DOMAINS: " followed by a JSON object:
- It has exactly {n} keys, one per vertex, in this order: {key_order}.
- Each value is a JSON list of color names, in the same order as the color list above ({colors}).
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values. The "..." stands for the remaining vertices, which you must write out in full:
UPDATED_DOMAINS: {{"V1": ["{c1}"], "V2": ["{c0}", "{c2}"], "V3": ["{c0}", "{c1}", "{c2}"], ...}}
Do not write anything after the answer.
{closing}"""

WEIGHTS_NOTE = "\n- Edge weights have nothing to do with coloring. Ignore them."


def build_prompt(graph: GraphColoring, coloring: dict, move_vertex: str, move_color: str,
                 encoding: str) -> str:
    """Prompt describing the graph, the coloring and the move (never the reference coloring)."""
    weighted = encoding == "weighted"
    v = graph.vertices
    key_order = ", ".join(v) if len(v) <= 4 else f"{v[0]}, {v[1]}, {v[2]}, ..., {v[-1]}"
    return DOMAIN_REDUCTION_PROMPT.format(explain=af.explain(af.graph_sentences(graph.num_vertices)), closing=af.closing(af.graph_sentences(graph.num_vertices)),
        colors=", ".join(graph.colors),
        weights_note=WEIGHTS_NOTE if weighted and MENTION_WEIGHTS_IRRELEVANT else "",
        graph=graph.graph_description(weighted=weighted),
        coloring=graph.coloring_description(coloring),
        move_vertex=move_vertex,
        move_color=move_color,
        n=graph.num_vertices,
        key_order=key_order,
        c0=graph.colors[0], c1=graph.colors[1], c2=graph.colors[2],
    )


# ============================================================================
# ITEM GENERATION
# ============================================================================

def expected_domains_after_move(graph: GraphColoring, coloring: dict, move_vertex: str,
                                move_color: str) -> dict:
    """Ground-truth domains {vertex: [colors]} after the move (colors in list order)."""
    domains, _ = graph.forward_check(coloring, move_vertex, move_color)
    return domains


def vertices_changed_by_move(graph: GraphColoring, coloring: dict, move_vertex: str,
                             move_color: str) -> list:
    """The move vertex plus every uncolored neighbor that loses the color."""
    return graph.changed_by_move(coloring, move_vertex, move_color)


def make_items(graph: GraphColoring) -> list:
    """MOVES_PER_GRAPH items for the graph, deterministically.

    Each item: a random part of the reference coloring (COLORED_SHARE of the
    vertices), then a move on an uncolored vertex that still has at least 2
    colors and whose move color removes a color from at least one uncolored
    neighbor (so the move actually changes some domain). The move vertices of
    a graph's items are all different. The move is always legal: the color is
    in the vertex's current domain.

    Returns a list of dicts: item_number, coloring, move_vertex, move_color, colored.
    """
    ref = graph.reference_coloring
    n = graph.num_vertices
    items, used_vertices = [], set()
    for j in range(1, MOVES_PER_GRAPH + 1):
        rng = random.Random(f"{MOVE_SEED}:{graph.graph_id}:{j}")
        fallback = None
        for attempt in range(300):
            lo, hi = math.ceil(COLORED_SHARE[0] * n), math.floor(COLORED_SHARE[1] * n)
            k = min(max(1, rng.randint(min(lo, hi), max(lo, hi))), n - 2)
            chosen = set(rng.sample(graph.vertices, k))
            coloring = {v: ref[v] for v in graph.vertices if v in chosen}
            candidates = []
            for v in graph.vertices:
                if v in coloring or v in used_vertices:
                    continue
                domain = graph.domain(v, coloring)
                if len(domain) < 2:
                    continue
                color = ref[v] if MOVE_FROM_REFERENCE else rng.choice(domain)
                assert color in domain, "move is not legal"
                _, pruned = graph.forward_check(coloring, v, color)
                candidates.append((v, color, bool(pruned)))
            informative = [c for c in candidates if c[2]]
            if informative:
                v, color, _ = rng.choice(informative)
                break
            if candidates and fallback is None:
                fallback = (coloring, rng.choice(candidates))
        else:
            if fallback is None:
                raise RuntimeError(f"no legal move found for {graph.graph_id} item {j}")
            coloring, (v, color, _) = fallback
        used_vertices.add(v)
        items.append({"item_number": j, "coloring": graph.check_coloring(coloring),
                      "move_vertex": v, "move_color": color, "colored": len(coloring)})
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
        for it in make_items(graph):
            items.append({"graph_id": graph.graph_id, "tier": graph.meta["tier"],
                          "density_label": graph.meta["density_label"], **it})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, graph: GraphColoring) -> dict:
    args = (graph, combo["coloring"], combo["move_vertex"], combo["move_color"])
    return {
        "Colored Vertices": combo["colored"],
        "Coloring": json.dumps(combo["coloring"]),
        "Move Vertex": combo["move_vertex"],
        "Move Color": combo["move_color"],
        "Move Impact Vertices": json.dumps(vertices_changed_by_move(*args)),
        "Expected Domains": json.dumps(expected_domains_after_move(*args)),
    }


def run_slm_inference():
    common.run_inference(
        "GRAPH COLORING DOMAIN REDUCTION TESTER", files, make_combinations,
        lambda c, g: build_prompt(g, c["coloring"], c["move_vertex"], c["move_color"], c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['colored']} colored, move {c['move_vertex']} = {c['move_color']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=MOVE_SEED)


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

LABEL_RE = re.compile(r"UPDATED[_ ]DOMAINS?\W{0,4}?[:=]", re.IGNORECASE)
# A vertex key: V7, "V7", 'v7', **V7** followed by ":" or "=".
KEY_RE = re.compile(r"[\"'`*]*\bV\s*(\d+)\b[\"'`*]*\s*[:=]", re.IGNORECASE)
# A bracketed value: [..], (..) or {..}; group 2 is empty if the closing bracket is missing.
GROUP_RE = re.compile(r"[\[({]([^\[\](){}]*)([\])}])?")


def _balanced_object(text: str, start: int):
    """The first {...} object at or after ``start``, matching braces outside strings."""
    i = text.find("{", start)
    if i < 0:
        return None
    depth, in_str, esc = 0, None, False
    for j in range(i, len(text)):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
        elif ch in "\"'":
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return None


def _clean(colors: list, color_order: list) -> bool:
    """In color-list order, no duplicates, no unknown colors."""
    if any(c not in color_order for c in colors):
        return False
    idx = [color_order.index(c) for c in colors]
    return idx == sorted(set(idx))


def _parse_strict(text: str, label_pos: int, label_found: bool, color_order: list):
    """Strict pass: a well-formed JSON object or Python dict literal after the
    label, else the last object starting with a V1 key. None if it fails."""
    obj_text = _balanced_object(text, label_pos) if label_found else None
    if obj_text is None:
        starts = [m.start() for m in re.finditer(r"\{\s*[\"']?V1\b", text, re.IGNORECASE)]
        if starts:
            obj_text = _balanced_object(text, starts[-1])
    if obj_text is None:
        return None
    raw, method = None, "none"
    for method, loader in (("json", json.loads), ("python", ast.literal_eval)):
        try:
            raw = loader(obj_text)
            break
        except Exception:
            continue
    if not isinstance(raw, dict):
        return None

    domains, keys, clean = {}, [], True
    for k, v in raw.items():
        key = normalize_vertex(k) or str(k).strip()
        keys.append(key)
        values = v if isinstance(v, (list, tuple, set)) else [v]
        colors = []
        for x in values:
            c = normalize_color(x)
            if c is None:
                clean = False              # not a color name: ignored
            else:
                colors.append(c)
        if isinstance(v, set):
            colors.sort(key=lambda c: color_order.index(c) if c in color_order else 99)
        if not _clean(colors, color_order):
            clean = False
        if key in domains:
            clean = False
            continue
        domains[key] = set(colors)
    return {"domains": domains, "keys": keys, "label_found": label_found,
            "clean_values": clean, "method": method}


def _parse_lenient(text: str, label_pos: int, label_found: bool, num_vertices, color_order: list):
    """Lenient pass for answers that are not valid JSON: scans for ``vertex key
    -> colors`` pairs, so trailing commas, single or missing quotes, missing
    braces, code fences, (..) instead of [..], colors without brackets and a
    response cut off mid-way (vertices written in full before the cut are kept)
    all work. Without a label, scanning starts at the last V1 key and the result
    is accepted only if at least half of the vertices were found. If a vertex is
    written twice, the first one counts."""
    if label_found:
        start = label_pos
    else:
        v1 = [m.start() for m in KEY_RE.finditer(text) if int(m.group(1)) == 1]
        if not v1:
            return None
        start = v1[-1]
    region = text[start:]
    matches = list(KEY_RE.finditer(region))
    if not matches:
        return None

    domains, keys, clean = {}, [], True
    for i, m in enumerate(matches):
        key = f"V{int(m.group(1))}"
        last = i == len(matches) - 1
        end = matches[i + 1].start() if not last else len(region)
        value_text = region[m.end():end]
        group = GROUP_RE.search(value_text)
        if group:
            if last and not group.group(2):
                continue                   # last vertex cut off before its closing bracket
            color_text = group.group(1)
        else:
            color_text = re.split(r"[}\n]", value_text, 1)[0] if last else value_text
        colors = [normalize_color(c.group(1)) for c in COLOR_RE.finditer(color_text)]
        keys.append(key)
        if key in domains:
            clean = False
            continue
        if not _clean(colors, color_order):
            clean = False
        domains[key] = set(colors)
    if not domains:
        return None
    if not label_found and num_vertices and len(domains) < num_vertices / 2:
        return None
    return {"domains": domains, "keys": keys, "label_found": label_found,
            "clean_values": clean, "method": "lenient"}


def parse_response(response: str, color_order: list, num_vertices=None) -> dict:
    """Extract the domains from a response, tolerating JSON formatting slips.

    First a strict JSON / Python-dict load of the object after the last
    UPDATED_DOMAINS label (or the last object that starts with V1); if that
    fails, a lenient scan (see :func:`_parse_lenient`). Thinking-model
    reasoning before ``</think>`` is ignored. Color names are matched without
    regard to case.

    Returns a dict with:
        domains      {vertex: set of colors} or None if nothing could be parsed
        keys         vertex keys in the order the model wrote them
        label_found  whether the UPDATED_DOMAINS label was present
        clean_values every list is in color-list order, without duplicates or
                     unknown colors, and no vertex is written twice
        method       "json", "python", "lenient" (formatting repaired) or "none"
    """
    text = common.strip_reasoning(str(response))
    labels = list(LABEL_RE.finditer(text))
    label_found = bool(labels)
    label_pos = labels[-1].start() if labels else -1
    result = _parse_strict(text, label_pos, label_found, color_order)
    if result is None:
        result = _parse_lenient(text, label_pos, label_found, num_vertices, color_order)
    if result is None:
        return {"domains": None, "keys": [], "label_found": label_found,
                "clean_values": False, "method": "none"}
    return result


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  40 pts → vertex accuracy     : fraction of all vertices whose domain is exactly right
#  30 pts → move-impact accuracy: fraction of the vertices the move changes (the move vertex
#                                 plus every uncolored neighbor that loses the color) that are exactly right
#  30 pts → color F1            : F1 over (vertex, color) pairs. A color wrongly removed is a
#                                 false negative; a color wrongly kept (or one for an unknown
#                                 vertex) is a false positive. Gives partial credit for near misses.
#  not scored → format check              : 2.5 each for the UPDATED_DOMAINS label, the exact set of vertex
#                                 keys, the required key order (V1, V2, ...), and clean color lists
#                                 (color-list order, no duplicates). JSON syntax is never penalised.
# An unparseable response scores 0.

def score_response(response: str, graph: GraphColoring, coloring: dict, move_vertex: str,
                   move_color: str) -> dict:
    """Score one response against the ground truth recomputed from graph_coloring.py."""
    expected = {v: set(d) for v, d in
                expected_domains_after_move(graph, coloring, move_vertex, move_color).items()}
    impact = vertices_changed_by_move(graph, coloring, move_vertex, move_color)
    variables = graph.vertices
    parsed = parse_response(response, graph.colors, num_vertices=len(variables))
    pred = parsed["domains"]

    result = {
        "parsed": pred is not None, "parse_method": parsed["method"],
        "vertex_score": 0.0, "impact_score": 0.0, "f1_score": 0.0, "format_score": 0.0,
        "total_score": 0.0,
        "vertices_correct": 0, "vertices_total": len(variables),
        "impact_correct": 0, "impact_total": len(impact),
        "move_vertex_correct": False,
        "missing_vertices": list(variables), "extra_vertices": [],
        "wrongly_removed": 0, "wrongly_kept": 0,
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "wrong_vertices": [], "impact_vertices": impact,
    }
    if pred is None:
        return result

    correct = [v for v in variables if pred.get(v) == expected[v]]
    impact_correct = [v for v in impact if pred.get(v) == expected[v]]
    tp = sum(len(pred.get(v, set()) & expected[v]) for v in variables)
    fn = sum(len(expected[v] - pred.get(v, set())) for v in variables)
    extra = sorted((k for k in pred if k not in expected), key=vertex_key)
    fp = sum(len(pred.get(v, set()) - expected[v]) for v in variables) + sum(len(pred[k]) for k in extra)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    missing = [v for v in variables if v not in pred]
    exact_keys = not missing and not extra
    in_order = exact_keys and parsed["keys"] == variables
    format_checks = [parsed["label_found"], exact_keys, in_order, parsed["clean_values"]]

    def ordered(s):
        return sorted(s, key=lambda c: graph.colors.index(c) if c in graph.colors else 99)

    result.update(
        vertices_correct=len(correct), impact_correct=len(impact_correct),
        move_vertex_correct=pred.get(move_vertex) == expected[move_vertex],
        missing_vertices=missing, extra_vertices=extra,
        wrongly_removed=fn, wrongly_kept=fp,
        precision=precision, recall=recall, f1=f1,
        wrong_vertices=[{"vertex": v, "llm": ordered(pred[v]) if v in pred else None,
                         "expected": ordered(expected[v])}
                        for v in variables if pred.get(v) != expected[v]],
        vertex_score=40 * len(correct) / len(variables),
        impact_score=30 * len(impact_correct) / len(impact),
        f1_score=30 * f1,
        format_score=2.5 * sum(format_checks),
    )
    result["total_score"] = (result["vertex_score"] + result["impact_score"]
                             + result["f1_score"])
    for key in ("vertex_score", "impact_score", "f1_score", "format_score", "total_score",
                "precision", "recall", "f1"):
        result[key] = round(result[key], 2 if key.endswith("score") else 4)
    return result


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Vertex Score (40)", "Move Impact Score (30)", "Color F1 Score (30)",
    "Format Check (0-10, not scored)", "Parsed", "Parse Method", "Vertices Correct", "Move Impact Correct",
    "Move Impact Perfect", "Move Vertex Correct", "Colors Wrongly Removed", "Colors Wrongly Kept",
    "Missing Vertices", "Extra Vertices", "Judge Note",
]
METRICS = [("Move Impact OK", "Move Impact Perfect", "bool"),
           ("Avg Vertex", "Vertex Score (40)", "mean"),
           ("Avg Impact", "Move Impact Score (30)", "mean")]


def score_row(row: dict, graph: GraphColoring):
    coloring = common.coloring_from_json(row["Coloring"])
    mv, mc = row["Move Vertex"], row["Move Color"]
    sc = score_response(row["Raw Response"], graph, coloring, mv, mc)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Domains"):
        logged = {v: set(d) for v, d in json.loads(row["Expected Domains"]).items()}
        if logged != {v: set(d) for v, d in expected_domains_after_move(graph, coloring, mv, mc).items()}:
            note += " | WARNING: logged Expected Domains differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"],
        "Vertex Score (40)": sc["vertex_score"],
        "Move Impact Score (30)": sc["impact_score"],
        "Color F1 Score (30)": sc["f1_score"],
        "Format Check (0-10, not scored)": sc["format_score"],
        "Parsed": sc["parsed"],
        "Parse Method": sc["parse_method"],
        "Vertices Correct": f"{sc['vertices_correct']}/{sc['vertices_total']}",
        "Move Impact Correct": f"{sc['impact_correct']}/{sc['impact_total']}",
        "Move Impact Perfect": sc["impact_correct"] == sc["impact_total"],
        "Move Vertex Correct": sc["move_vertex_correct"],
        "Colors Wrongly Removed": sc["wrongly_removed"],
        "Colors Wrongly Kept": sc["wrongly_kept"],
        "Missing Vertices": json.dumps(sc["missing_vertices"]),
        "Extra Vertices": json.dumps(sc["extra_vertices"]),
        "Judge Note": note,
    }
    detail = "\n".join([
        graph.coloring_description(coloring),
        f"MOVE: {mv} = {mc}   (vertices the move changes: {sc['impact_vertices']})",
        f"  Vertex accuracy (40): {sc['vertex_score']:.2f}  [{sc['vertices_correct']}/{sc['vertices_total']}]",
        f"  Move impact     (30): {sc['impact_score']:.2f}  [{sc['impact_correct']}/{sc['impact_total']}]",
        f"  Color F1        (30): {sc['f1_score']:.2f}  [P={sc['precision']:.3f} R={sc['recall']:.3f}  "
        f"wrongly removed={sc['wrongly_removed']} wrongly kept={sc['wrongly_kept']}]",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}  [parse method: {sc['parse_method']}]",
        "  Wrong vertices: " + ("none" if not sc["wrong_vertices"] else ""),
        *[f"      {w['vertex']}: LLM={w['llm']}  expected={w['expected']}" for w in sc["wrong_vertices"][:25]],
        *(["      ..."] if len(sc["wrong_vertices"]) > 25 else []),
    ])
    return updates, detail


def _parse_stats(judged: list) -> str:
    methods = {}
    for r in judged:
        methods[r["Parse Method"]] = methods.get(r["Parse Method"], 0) + 1
    return (f"Parse methods     : " + ", ".join(f"{k}={v}" for k, v in sorted(methods.items()))
            + f"\nRepaired (lenient): {methods.get('lenient', 0)}")


def run_domain_reduction_judge():
    common.run_judge("GRAPH COLORING DOMAIN REDUCTION", files, SCORE_COLUMNS, score_row, METRICS,
                     extra_report=_parse_stats)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_domain_reduction_judge()
