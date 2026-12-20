"""Graph coloring structure questions (reading the graph and the coloring).

These questions do not ask the model to color anything. They test whether it
can read the facts that every coloring step relies on. Each question has one
exact answer, which the judge recomputes with graph_coloring.py.

QUESTION TYPES (see QUESTIONS)
    color_class : which vertices currently have color C?
                  (all vertices of one color must form an independent set)
    set_type    : is the vertex set S a clique, an independent set, or
                  neither? Which pairs inside S are joined by an edge?
                  (a clique of size m needs m different colors; an
                  independent set may share one color)
    colors_seen : which colors do the colored neighbors of the uncolored
                  vertex V use? (the colors removed from V's domain)

VARIATIONS (balanced over the graphs, see the *_CYCLE lists)
    color_class : class_empty (C is in the color list but used nowhere: the
                  answer is []), class_single, class_several
    set_type    : clique, independent, near_clique (one edge missing),
                  near_independent (exactly one edge); set size 3-5
    colors_seen : seen_none (no colored neighbor, but colored vertices
                  elsewhere), seen_some, seen_all (every color is seen: the
                  vertex has an empty domain)
    graphs      : 60 graphs, small / medium / large x sparse / dense
    encoding    : with and without edge weights (paired, see ENCODINGS)

When the wanted variant is impossible in a graph (no triangle in a sparse
graph, a vertex with fewer neighbors than colors, ...), the item falls back
to another variant; the logged Variant is always the true one.

TARGET BALANCE (so no answer is favored by where it sits in the prompt)
    color_class : the asked color C cycles over the positions of the color list
    set_type    : the set size cycles over 3, 4, 5 (smaller if impossible)
    colors_seen : the target vertex cycles over the first / middle / last
                  third of the vertex list (early / middle / late)
    The judge logs these as "Target Position" and the size of the true answer
    as "Answer Size", with a breakdown for each.

EXAMPLE VALUES: the format example in each prompt is drawn at random per item
and never equals the true answer, so copying it can never score full marks.

Every coloring shown is proper. Items are built deterministically from ITEM_SEED.
"""
import json
import sys
import os
import math
import random
import re

import graph_coloring_common as common
from graph_coloring import GraphColoring, VERTEX_RE, colors_in_text, vertex_key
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
QUESTIONS = ["color_class", "set_type", "colors_seen"]
ITEMS_PER_QUESTION = 2                      # items of each question type per graph
ENCODINGS = ["weighted", "unweighted"]      # each item is asked once per encoding
NUMBER_OF_PROMPTS_PER_ITEM = 1              # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                    # None = all prompts; else this many, stratified (pairs kept together)
MENTION_WEIGHTS_IRRELEVANT = False          # True adds "edge weights do not matter" to the rules

# Item generation
ITEM_SEED = 42                              # item = random.Random(f"{ITEM_SEED}:{graph_id}:{question}:{j}")
COLORED_SHARE = (0.3, 0.8)                  # share of vertices colored (color_class, colors_seen)
SET_SIZE = (3, 5)                           # size of the vertex set in set_type
COLOR_CLASS_CYCLE = ["class_empty", "class_single", "class_several"]
SET_CYCLE = ["clique", "independent", "near_clique", "near_independent"]
SEEN_CYCLE = ["seen_none", "seen_some", "seen_all"]
SET_SIZE_CYCLE = [3, 4, 5]                  # set_type: wanted set size
POSITIONS = ["early", "middle", "late"]     # colors_seen: wanted third of the vertex list
GENERATION_TRIES = 300

VARIANT_ORDER = COLOR_CLASS_CYCLE + SET_CYCLE + ["neither"] + SEEN_CYCLE
SET_TYPES = ["clique", "independent set", "neither"]
TARGET_POSITION_ORDER = ([f"color {i}" for i in range(1, 7)] + [f"set size {s}" for s in SET_SIZE_CYCLE]
                         + POSITIONS)
ANSWER_SIZE_ORDER = ["0", "1-2", "3-5", "6+"]

files = common.TaskFiles(LM_STUDIO_MODEL, "gc_structure")

# ============================================================================
# PROMPT
# ============================================================================

STRUCTURE_PROMPT = """DO NOT USE THE INTERNET.
You are given an undirected graph{intro}.

GRAPH COLORING RULES:
- Every vertex must get exactly one color from this list: {colors}.
- Two vertices joined by an edge must NOT have the same color.{weights_note}

GRAPH:
{graph}
{coloring_block}{definitions}
QUESTION:
{question}

OUTPUT FORMAT:
{explain}{output_format}
Do not write anything after the answer.
{closing}"""

COLORING_BLOCK = """
CURRENT COLORING:
No edge of this coloring joins two vertices of the same color.
Each line gives one vertex and its color. "uncolored" means the vertex has no color yet.
{coloring}
"""

WEIGHTS_NOTE = "\n- Edge weights have nothing to do with coloring. Ignore them."

SET_DEFINITIONS = """
DEFINITIONS:
- A set of vertices is a CLIQUE if every two vertices of the set are joined by an edge. All vertices of a clique need different colors.
- A set of vertices is an INDEPENDENT SET if no two vertices of the set are joined by an edge. All vertices of an independent set could get the same color.
- A set that is neither a clique nor an independent set is NEITHER.
"""

SEEN_DEFINITIONS = """
DEFINITIONS:
- A neighbor of a vertex is a vertex joined to it by an edge.
"""

FORMATS = {
    "color_class": """The answer is exactly one line:
VERTICES: a JSON list of the vertices colored {target}, for example ["V3", "V8"]. Write [] if no vertex has this color.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values:
{example}""",
    "set_type": """The answer is exactly two lines:
SET_TYPE: clique, independent set, or neither
EDGES_INSIDE: a JSON list of the pairs of vertices of the set that are joined by an edge, for example [["V1", "V4"], ["V4", "V9"]]. Write [] if there are none.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values:
{example}""",
    "colors_seen": """The answer is exactly one line:
COLORS: a JSON list of the colors used by the colored neighbors of {target}, each color once, for example ["Red", "Blue"]. Write [] if no neighbor of {target} is colored.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values:
{example}""",
}

# Used only when an item carries no example of its own (items always do).
DEFAULT_EXAMPLES = {
    "color_class": 'VERTICES: ["V4"]',
    "set_type": 'SET_TYPE: neither\nEDGES_INSIDE: [["V1", "V4"]]',
    "colors_seen": 'COLORS: ["Green"]',
}


def question_text(item: dict) -> str:
    q, t = item["question"], item["target"]
    if q == "color_class":
        return f"Which vertices currently have the color {t}?"
    if q == "set_type":
        return (f"Look at the set of vertices {{{', '.join(t)}}}. Is it a clique, an independent set, "
                f"or neither? Which pairs of vertices of the set are joined by an edge?")
    return f"The vertex {t} is uncolored. Which colors are used by its colored neighbors?"


def build_prompt(graph: GraphColoring, item: dict, encoding: str) -> str:
    weighted = encoding == "weighted"
    q = item["question"]
    has_coloring = q != "set_type"
    return STRUCTURE_PROMPT.format(explain=af.explain(af.graph_sentences(graph.num_vertices)), closing=af.closing(af.graph_sentences(graph.num_vertices)),
        intro=" and a coloring of some of its vertices" if has_coloring else "",
        colors=", ".join(graph.colors),
        weights_note=WEIGHTS_NOTE if weighted and MENTION_WEIGHTS_IRRELEVANT else "",
        graph=graph.graph_description(weighted=weighted),
        coloring_block=COLORING_BLOCK.format(coloring=graph.coloring_description(item["coloring"]))
        if has_coloring else "",
        definitions={"set_type": SET_DEFINITIONS, "colors_seen": SEEN_DEFINITIONS}.get(q, ""),
        question=question_text(item),
        output_format=FORMATS[q].format(target=item["target"],
                                        example=item.get("example") or DEFAULT_EXAMPLES[q]))


# ============================================================================
# GROUND TRUTH
# ============================================================================

def edges_inside(graph: GraphColoring, vertices) -> list:
    vs = sorted(vertices, key=vertex_key)
    return [[a, b] for i, a in enumerate(vs) for b in vs[i + 1:] if b in graph._nbrs[a]]


def set_type_of(size: int, n_edges: int) -> str:
    if n_edges == size * (size - 1) // 2:
        return "clique"
    return "independent set" if n_edges == 0 else "neither"


def expected_answer(graph: GraphColoring, item: dict) -> dict:
    q, t, col = item["question"], item["target"], graph.check_coloring(item.get("coloring") or {})
    if q == "color_class":
        return {"vertices": [v for v in graph.vertices if col.get(v) == t]}
    if q == "set_type":
        e = edges_inside(graph, t)
        return {"type": set_type_of(len(t), len(e)), "edges": e}
    return {"colors": [c for c in graph.colors if any(col.get(u) == c for u in graph.neighbors(t))]}


def variant_of(graph: GraphColoring, item: dict) -> str:
    """The true variant, read off the answer."""
    ans = expected_answer(graph, item)
    if item["question"] == "color_class":
        return COLOR_CLASS_CYCLE[min(len(ans["vertices"]), 2)]
    if item["question"] == "set_type":
        s, e = len(item["target"]), len(ans["edges"])
        full = s * (s - 1) // 2
        return {full: "clique", 0: "independent", full - 1: "near_clique", 1: "near_independent"}.get(e, "neither")
    k = len(ans["colors"])
    return "seen_none" if k == 0 else "seen_all" if k == len(graph.colors) else "seen_some"


def position_of(graph: GraphColoring, vertex: str) -> str:
    """Which third of the vertex list (and so of the prompt) the vertex is in."""
    return POSITIONS[min(2, 3 * graph.vertices.index(vertex) // graph.num_vertices)]


def target_position(graph: GraphColoring, item: dict) -> str:
    """color_class: place of C in the color list; set_type: set size;
    colors_seen: third of the vertex list the target is in."""
    q, t = item["question"], item["target"]
    if q == "color_class":
        return f"color {graph.colors.index(t) + 1}" if t in graph.colors else "-"
    if q == "set_type":
        return f"set size {len(t)}"
    return position_of(graph, t) if t in graph.vertices else "-"


def answer_size(graph: GraphColoring, item: dict) -> str:
    """Number of vertices / edges / colors in the true answer, as a bucket."""
    ans = expected_answer(graph, item)
    k = len(ans.get("vertices", ans.get("edges", ans.get("colors", []))))
    return "0" if k == 0 else "1-2" if k <= 2 else "3-5" if k <= 5 else "6+"


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _colored_count(graph: GraphColoring, rng: random.Random) -> int:
    n = graph.num_vertices
    lo = max(1, math.ceil(COLORED_SHARE[0] * n))
    return rng.randint(lo, max(lo, math.floor(COLORED_SHARE[1] * n)))


def _reference_part(graph: GraphColoring, rng: random.Random, pool, k: int) -> dict:
    chosen = set(rng.sample(list(pool), min(k, len(pool))))
    return {v: graph.reference_coloring[v] for v in graph.vertices if v in chosen}


def _prefer(rng, vertices, graph, pos):
    """A random vertex, from the wanted third of the vertex list if possible."""
    near = [v for v in vertices if position_of(graph, v) == pos]
    return rng.choice(near or list(vertices))


def _color_class_item(graph, rng, want, aim):
    for t in range(GENERATION_TRIES):
        col = _reference_part(graph, rng, graph.vertices, _colored_count(graph, rng))
        # the wanted color for the first two thirds of the tries, then any color
        c = aim["color"] if t < 2 * GENERATION_TRIES // 3 else rng.choice(graph.colors)
        cls = [v for v in col if col[v] == c]
        if want == "class_empty":
            for v in cls:
                del col[v]
        elif want == "class_single":
            if not cls:
                continue
            keep = rng.choice(cls)
            for v in cls:
                if v != keep:
                    del col[v]
        elif len(cls) < 2:
            continue
        if col:
            return {"target": c, "coloring": col}
    return None


def _grow(graph, rng, size, adjacent, tries=GENERATION_TRIES):
    """A set of ``size`` vertices that are pairwise adjacent (adjacent=True) or
    pairwise non-adjacent, by greedy growth over random vertex orders."""
    for _ in range(tries):
        order = list(graph.vertices)
        rng.shuffle(order)
        chosen = []
        for v in order:
            if all((u in graph._nbrs[v]) == adjacent for u in chosen):
                chosen.append(v)
                if len(chosen) == size:
                    return chosen
    return None


def _set_item(graph, rng, want, size):
    if want in ("clique", "independent"):
        s = _grow(graph, rng, size, want == "clique")
        return s
    adjacent = want == "near_clique"
    for _ in range(GENERATION_TRIES // 10):
        base = _grow(graph, rng, size - 1, adjacent, tries=10)
        if base is None:
            continue
        need = size - 2 if adjacent else 1               # links of the new vertex into the base
        extra = [v for v in graph.vertices if v not in base
                 and sum(u in graph._nbrs[v] for u in base) == need]
        if extra:
            return base + [rng.choice(extra)]
    return None


def _set_type_item(graph, rng, want, aim):
    size = max(SET_SIZE[0], min(aim["size"], SET_SIZE[1], graph.num_vertices))
    for w in [want] + [x for x in SET_CYCLE if x != want]:      # fall back to another variant
        for s in range(size, SET_SIZE[0] - 1, -1):              # or a smaller set
            found = _set_item(graph, rng, w, s)
            if found:
                return {"target": sorted(found, key=vertex_key), "coloring": {}}
    return None


def _seen_count(graph, col, v) -> int:
    return len({col[u] for u in graph._nbrs[v] if u in col})


def _colors_seen_item(graph, rng, want, aim):
    k, pos = len(graph.colors), aim["position"]
    if want == "seen_none":
        cands = [v for v in graph.vertices if graph.degree(v) < graph.num_vertices - 1]
        if not cands:
            return None
        v = _prefer(rng, cands, graph, pos)
        pool = [u for u in graph.vertices if u != v and u not in graph._nbrs[v]]
        col = _reference_part(graph, rng, pool, max(1, min(len(pool), _colored_count(graph, rng))))
        return {"target": v, "coloring": col}
    if want == "seen_some":
        for _ in range(GENERATION_TRIES):
            col = _reference_part(graph, rng, graph.vertices, _colored_count(graph, rng))
            free = [v for v in graph.vertices if v not in col and 0 < _seen_count(graph, col, v) < k]
            if free:
                return {"target": _prefer(rng, free, graph, pos), "coloring": col}
        return None
    cands = [v for v in graph.vertices if graph.degree(v) >= k]
    if not cands:
        return None
    for t in range(GENERATION_TRIES):
        # the wanted third for the first two thirds of the tries, then any vertex
        v = _prefer(rng, cands, graph, pos) if t < 2 * GENERATION_TRIES // 3 else rng.choice(cands)
        nb = list(graph._nbrs[v])
        rng.shuffle(nb)
        col, seen = {}, set()
        for u in nb:                                     # first make every color appear around v
            if len(seen) == k:
                break
            dom = graph._domain(u, col)
            fresh = [c for c in dom if c not in seen]
            if fresh:
                col[u] = rng.choice(fresh)
                seen.add(col[u])
        if len(seen) < k:
            continue
        others = [u for u in graph.vertices if u != v and u not in col]
        rng.shuffle(others)
        for u in others[:max(0, _colored_count(graph, rng) - len(col))]:   # then color a few more
            dom = graph._domain(u, col)
            if dom:
                col[u] = rng.choice(dom)
        return {"target": v, "coloring": graph.check_coloring(col)}
    return None


BUILDERS = {"color_class": (_color_class_item, COLOR_CLASS_CYCLE),
            "set_type": (_set_type_item, SET_CYCLE),
            "colors_seen": (_colors_seen_item, SEEN_CYCLE)}


def _pairs_text(pairs) -> str:
    return json.dumps([list(p) for p in pairs])


def _example(graph: GraphColoring, item: dict, rng: random.Random) -> str:
    """Format-example lines for this item whose values are NOT the true answer."""
    q, truth = item["question"], expected_answer(graph, item)
    vs = graph.vertices
    for _ in range(100):
        if q == "color_class":
            pick = sorted(rng.sample(vs, rng.randint(1, min(2, len(vs)))), key=vertex_key)
            if pick != truth["vertices"]:
                return f"VERTICES: {json.dumps(pick)}"
        elif q == "set_type":
            kind = rng.choice([t for t in SET_TYPES if t != truth["type"]])
            a, b, c = sorted(rng.sample(vs, 3), key=vertex_key)
            edges = {"independent set": [], "neither": [[a, b]], "clique": [[a, b], [a, c], [b, c]]}[kind]
            return f"SET_TYPE: {kind}\nEDGES_INSIDE: {_pairs_text(edges)}"
        else:
            pick = rng.sample(graph.colors, rng.randint(1, 2))
            if set(pick) != set(truth["colors"]):
                return f"COLORS: {json.dumps(pick)}"
    return DEFAULT_EXAMPLES[q]


def make_items(graph: GraphColoring, global_index: int) -> list:
    """ITEMS_PER_QUESTION items per question type; the wanted variant cycles
    over the graphs, with a fallback to the other variants. A second, slower
    cycle sets the target (color, set size or vertex position, see aim)."""
    items = []
    for question in QUESTIONS:
        build, cycle = BUILDERS[question]
        for j in range(ITEMS_PER_QUESTION):
            rng = random.Random(f"{ITEM_SEED}:{graph.graph_id}:{question}:{j}")
            slot = global_index * ITEMS_PER_QUESTION + j
            want = cycle[slot % len(cycle)]
            turn = slot // len(cycle)                    # changes once per full variant cycle
            aim = {"color": graph.colors[turn % len(graph.colors)],
                   "size": SET_SIZE_CYCLE[turn % len(SET_SIZE_CYCLE)],
                   "position": POSITIONS[turn % len(POSITIONS)]}
            for w in [want] + [x for x in cycle if x != want]:
                found = build(graph, rng, w, aim)
                if found:
                    item = {"question": question, **found, "want": want}
                    item["variant"] = variant_of(graph, item)
                    ex_rng = random.Random(f"{ITEM_SEED}:{graph.graph_id}:{question}:{j}:example")
                    item["example"] = _example(graph, item, ex_rng)
                    items.append(item)
                    break
    for i, it in enumerate(items, 1):
        it["item_number"] = i
    return items


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    order = list(common.all_graphs())
    items = []
    for g in common.select_graphs(TIERS, DENSITIES, NUMBER_OF_GRAPHS_PER_CELL):
        for it in make_items(g, order.index(g.graph_id)):
            items.append({"graph_id": g.graph_id, "tier": g.meta["tier"],
                          "density_label": g.meta["density_label"], **it})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, graph: GraphColoring) -> dict:
    return {
        "Question": combo["question"],
        "Target": json.dumps(combo["target"]),
        "Coloring": json.dumps(combo["coloring"]),
        "Colored Vertices": len(combo["coloring"]),
        "Variant": combo["variant"],
        "Wanted Variant": combo["want"],
        "Example Values": combo.get("example", ""),
        "Expected Answer": json.dumps(expected_answer(graph, combo)),
    }


def run_slm_inference():
    common.run_inference(
        "GRAPH COLORING STRUCTURE QUESTIONS TESTER", files, make_combinations,
        lambda c, g: build_prompt(g, c, c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['question']}, {c['variant']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED, substratum_of=lambda c: c["question"])


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

LABELS = ["VERTICES", "SET[_ ]TYPE", "EDGES[_ ]INSIDE", "COLORS"]
LABEL_RE = {lab: re.compile(rf"\b{lab}\b\W{{0,6}}?[:=]", re.IGNORECASE) for lab in LABELS}
ANY_LABEL_RE = re.compile(r"\b(?:" + "|".join(LABELS) + r")\b\W{0,6}?[:=]", re.IGNORECASE)
TYPE_RE = re.compile(r"\b(clique|independent|neither)\b", re.IGNORECASE)


def _region(text: str, label: str):
    """Text after the last occurrence of the label, up to the next label."""
    found = list(LABEL_RE[label].finditer(text))
    if not found:
        return None
    region = text[found[-1].end():]
    nxt = ANY_LABEL_RE.search(region)
    return region[:nxt.start()] if nxt else region


def _vertices(region: str) -> list:
    return [f"V{int(m.group(1))}" for m in VERTEX_RE.finditer(region)]


def parse_response(response: str, question: str) -> dict:
    """Reads the labels the question asks for. Lists are read token by token
    after their label, so JSON syntax, quotes or prose do not matter; edge
    pairs are consecutive vertex names ("V2-V5, V5-V8" works too)."""
    text = common.strip_reasoning(str(response))
    out = {"labels_found": 0, "labels_needed": 0}

    def need(label):
        out["labels_needed"] += 1
        region = _region(text, label)
        if region is not None:
            out["labels_found"] += 1
        return region

    def single(label):
        """For a question with ONE labelled line: if the label is missing but the model wrote its
        answer after FINAL ANSWER, read that bare answer (nothing else it could mean). set_type has
        two labelled lines and keeps the strict rule, since a bare value would be ambiguous."""
        region = need(label)
        if region is None:
            bare = af.bare_answer(str(response))
            if bare is not None:
                out["labels_found"] += 1
                out["bare"] = True
                return bare
        return region

    if question == "color_class":
        r = single("VERTICES")
        out["vertices"] = set(_vertices(r)) if r is not None else None
    elif question == "set_type":
        r = need("SET[_ ]TYPE")
        m = TYPE_RE.search(r) if r is not None else None
        out["type"] = {"clique": "clique", "independent": "independent set",
                       "neither": "neither"}[m.group(1).lower()] if m else None
        r = need("EDGES[_ ]INSIDE")
        if r is not None:
            vs = _vertices(r)
            out["edges"] = {tuple(sorted(vs[i:i + 2], key=vertex_key))
                            for i in range(0, len(vs) - 1, 2) if vs[i] != vs[i + 1]}
        else:
            out["edges"] = set() if out["type"] == "independent set" else None
    else:
        r = single("COLORS")
        out["colors"] = set(colors_in_text(r)) if r is not None else None
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  color_class : 100 x F1 between the listed and the true vertices of the color
#  set_type    : 40 for the set type + 60 x F1 between the listed and the true
#                edges inside the set
#  colors_seen : 100 x F1 between the listed and the true colors
#  (F1 with both lists empty = full credit)
#  not scored: format check, split evenly over the labels the question asks for

def score_response(response: str, graph: GraphColoring, item: dict) -> dict:
    q = item["question"]
    truth = expected_answer(graph, item)
    p = parse_response(response, q)

    def f1(pred, true):
        if pred is None:
            return 0.0
        return common.f1_counts(len(pred & true), len(pred), len(true))[2]

    if q == "set_type":
        true_edges = {tuple(e) for e in truth["edges"]}
        type_ok = p["type"] == truth["type"]
        answer = 40.0 * type_ok + 60.0 * f1(p["edges"], true_edges)
        exact = type_ok and p["edges"] == true_edges
        predicted = {"type": p["type"],
                     "edges": sorted(map(list, p["edges"]), key=lambda e: tuple(map(vertex_key, e)))
                     if p["edges"] is not None else None}
        parsed = p["type"] is not None or p["edges"] is not None
    else:
        key = "vertices" if q == "color_class" else "colors"
        true_set = set(truth[key])
        answer = 100.0 * f1(p[key], true_set)
        exact = p[key] == true_set
        if key == "vertices":
            order = vertex_key
        else:                                            # colors in list order, off-list colors last
            order = lambda c: (graph.colors.index(c), "") if c in graph.colors else (99, c)
        predicted = {key: sorted(p[key], key=order) if p[key] is not None else None}
        parsed = p[key] is not None
    fmt = 10.0 * p["labels_found"] / p["labels_needed"]
    return {"parsed": parsed, "bare": bool(p.get("bare")), "expected": truth, "predicted": predicted, "exact": exact,
            "type_correct": (p["type"] == truth["type"]) if q == "set_type" else None,
            "answer_score": round(answer, 2), "format_score": round(fmt, 2),
            "total_score": round(answer , 2)}


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = ["Total Score (100)", "Answer Score (100)", "Format Check (0-10, not scored)", "LLM Answer",
                 "Exact", "Set Type Correct", "Target Position", "Answer Size", "Parsed", "Judge Note"]
METRICS = [("Exact", "Exact", "bool"), ("Avg Answer", "Answer Score (100)", "mean")]


def score_row(row: dict, graph: GraphColoring):
    item = {"question": row["Question"], "target": json.loads(row["Target"]),
            "coloring": common.coloring_from_json(row["Coloring"])}
    sc = score_response(row["Raw Response"], graph, item)
    note = "ok" if sc["parsed"] else "could not parse response"
    if sc["bare"]:
        note = "ok (label missing: read the bare answer after FINAL ANSWER)"
    if row.get("Expected Answer") and json.loads(row["Expected Answer"]) != sc["expected"]:
        note += " | WARNING: logged Expected Answer differs from recomputed ground truth"
    updates = {"Total Score (100)": sc["total_score"], "Answer Score (100)": sc["answer_score"],
               "Format Check (0-10, not scored)": sc["format_score"], "LLM Answer": json.dumps(sc["predicted"]),
               "Exact": sc["exact"], "Set Type Correct": "" if sc["type_correct"] is None else sc["type_correct"],
               "Target Position": target_position(graph, item), "Answer Size": answer_size(graph, item),
               "Parsed": sc["parsed"], "Judge Note": note}
    lines = [f"{row['Question']} | {row['Variant']} (wanted {row['Wanted Variant']})"]
    if item["question"] == "colors_seen":
        t = item["target"]
        lines.append(f"  neighbors of {t}: " + ", ".join(
            f"{u}={item['coloring'].get(u, 'uncolored')}" for u in graph.neighbors(t)))
    elif item["question"] == "color_class":
        lines.append(graph.coloring_description(item["coloring"]))
    lines += [f"QUESTION: {question_text(item)}",
              f"  expected : {sc['expected']}", f"  LLM      : {sc['predicted']}",
              f"  Answer (100): {sc['answer_score']:.2f}   Format check (0-10, not scored): {sc['format_score']:.2f}   exact={sc['exact']}"]
    return updates, "\n".join(lines)


def _set_type_confusion(judged: list) -> str:
    rows = [r for r in judged if r["Question"] == "set_type"]
    if not rows:
        return ""
    labels = SET_TYPES + ["(none)"]
    width = 18 + 17 * len(labels)
    out = ["", "=" * width, "SET TYPE CONFUSION (rows = true type, columns = LLM answer)", "=" * width,
           "true / LLM".ljust(18) + "".join(f"{lab:<17}" for lab in labels), "-" * width]
    for true in SET_TYPES:
        sub = [r for r in rows if json.loads(r["Expected Answer"])["type"] == true]
        cells = []
        for lab in labels:
            want = None if lab == "(none)" else lab
            cells.append(sum((json.loads(r["LLM Answer"])["type"] if r["LLM Answer"] else None) == want
                             for r in sub))
        out.append(f"{true:<18}" + "".join(f"{c:<17}" for c in cells))
    out.append("=" * width)
    return "\n".join(out)


def run_structure_judge():
    common.run_judge(
        "GRAPH COLORING STRUCTURE QUESTIONS", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE", QUESTIONS),
            ("Variant", "BREAKDOWN BY VARIANT (the true one)", VARIANT_ORDER),
            ("Target Position", "BREAKDOWN BY TARGET (color_class: place of C in the color list; "
             "set_type: set size; colors_seen: third of the vertex list)", TARGET_POSITION_ORDER),
            ("Answer Size", "BREAKDOWN BY ANSWER SIZE (vertices / edges / colors in the true answer)",
             ANSWER_SIZE_ORDER),
        ],
        extra_report=_set_type_confusion)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_structure_judge()
