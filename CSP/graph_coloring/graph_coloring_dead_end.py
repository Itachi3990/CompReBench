"""Graph coloring dead-end detection (forward-checking failure).

The domain of an uncolored vertex is the set of colors from the list that no
colored neighbor has. A coloring is a DEAD END if some uncolored vertex has an
empty domain (all colors are used by its neighbors): forward checking has
already proved that the coloring cannot be finished. The SLM answers
True/False plus the list of such vertices, so the judge recomputes the answer
with graph_coloring.py and compares exactly.

QUESTION TYPES (see QUESTIONS)
    board : is the coloring shown a dead end?
    move  : an uncolored vertex now gets a legal color; after this move, is
            the coloring a dead end?

VARIATIONS
    graphs          60 graphs: small / medium / large x sparse / dense, with
                    tight (k) or loose (k + 1) color lists
    true answer     per graph one dead-end and one open item per question type
    category        wipeout           : some uncolored vertex has no color left
                    open_completable  : no wipe-out, and the coloring can still
                                        be finished with the given colors
                    open_unsolvable   : no wipe-out, but it can NOT be finished
                                        (a trap: the correct answer is still
                                        False, because the task asks about
                                        domains, not about solvability)
    encoding        with and without edge weights (paired, see ENCODINGS)

A dead end needs a vertex with at least as many neighbors as there are colors;
in sparse graphs with a loose color list this can be impossible. Such graphs
simply get no dead-end item of that question type (and the open item is kept),
so the counts per category are reported by the judge.

Every coloring shown is proper: no edge joins two vertices of the same color.
Items are built deterministically from ITEM_SEED.
"""
import json
import sys
import os
import math
import random
import re

import graph_coloring_common as common
from graph_coloring import GraphColoring, VERTEX_RE, vertex_key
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
QUESTIONS = ["board", "move"]
ENCODINGS = ["weighted", "unweighted"]      # each item is asked once per encoding
NUMBER_OF_PROMPTS_PER_ITEM = 1              # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                    # None = all prompts; else this many, stratified (pairs kept together)
MENTION_WEIGHTS_IRRELEVANT = False          # True adds "edge weights do not matter" to the rules

# Item generation
ITEM_SEED = 42                              # item = random.Random(f"{ITEM_SEED}:{graph_id}:{question}:{dead}")
COLORED_SHARE = (0.2, 0.7)                  # share of vertices colored on the board
MIN_UNCOLORED = 2                           # uncolored vertices left on the coloring the question is about
GENERATION_TRIES = 1500

files = common.TaskFiles(LM_STUDIO_MODEL, "gc_dead_end")

# ============================================================================
# PROMPT
# ============================================================================

DEAD_END_PROMPT = """DO NOT USE THE INTERNET.
You are given an undirected graph and a coloring of some of its vertices.

GRAPH COLORING RULES:
- Every vertex must get exactly one color from this list: {colors}.
- Two vertices joined by an edge must NOT have the same color.{weights_note}
No edge of the coloring below joins two vertices of the same color.

GRAPH:
{graph}

CURRENT COLORING:
Each line gives one vertex and its color. "uncolored" means the vertex has no color yet.
{coloring}

DEFINITIONS:
- The domain of an uncolored vertex is the list of colors from the color list that none of its colored neighbors has (a neighbor is a vertex joined to it by an edge).
- The coloring is a DEAD END if at least one uncolored vertex has an empty domain, that is, its colored neighbors already use every color of the list.

QUESTION:
{question}
Only look at the domains of the uncolored vertices. Do not try to color the graph: a coloring that is not a dead end might still be impossible to finish, and that does NOT make it a dead end here.

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
DEAD_END: True or False
EMPTY_DOMAIN_VERTICES: a JSON list of the uncolored vertices whose domain is empty, for example ["V3", "V8"]. Write [] if there are none.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values:
DEAD_END: True
EMPTY_DOMAIN_VERTICES: ["V2", "V3"]
Do not write anything after the answer.
{closing}"""

QUESTION_TEXT = {
    "board": "Is this coloring a dead end? Which uncolored vertices have an empty domain?",
    "move": "The uncolored vertex {v} is now colored {c}. The move is legal: no neighbor of {v} is {c}. "
            "After this move, is the coloring a dead end? Which uncolored vertices have an empty domain?",
}
WEIGHTS_NOTE = "\n- Edge weights have nothing to do with coloring. Ignore them."


def build_prompt(graph: GraphColoring, coloring: dict, question: str, move, encoding: str) -> str:
    weighted = encoding == "weighted"
    text = QUESTION_TEXT[question].format(v=move[0], c=move[1]) if move else QUESTION_TEXT[question]
    return DEAD_END_PROMPT.format(explain=af.explain(af.graph_sentences(graph.num_vertices)), closing=af.closing(af.graph_sentences(graph.num_vertices)),
        colors=", ".join(graph.colors),
        weights_note=WEIGHTS_NOTE if weighted and MENTION_WEIGHTS_IRRELEVANT else "",
        graph=graph.graph_description(weighted=weighted),
        coloring=graph.coloring_description(coloring), question=text)


# ============================================================================
# GROUND TRUTH
# ============================================================================

def final_coloring(coloring: dict, move=None) -> dict:
    out = dict(coloring)
    if move:
        out[move[0]] = move[1]
    return out


def wiped_vertices(graph: GraphColoring, coloring: dict, move=None) -> list:
    col = graph.check_coloring(final_coloring(coloring, move))
    return [v for v in graph.vertices if v not in col and not graph._domain(v, col)]


def category_of(graph: GraphColoring, coloring: dict, move=None) -> str:
    if wiped_vertices(graph, coloring, move):
        return "wipeout"
    done = graph.find_coloring(partial=final_coloring(coloring, move))
    return "open_completable" if done else "open_unsolvable"


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _random_proper(graph: GraphColoring, k: int, rng: random.Random, from_reference: bool) -> dict:
    """k colored vertices: a random part of the reference coloring, or legal
    random colors assigned one vertex at a time (which can create dead ends)."""
    if from_reference:
        chosen = set(rng.sample(graph.vertices, k))
        return {v: graph.reference_coloring[v] for v in graph.vertices if v in chosen}
    col = {}                       # always valid here, so the unchecked _domain is safe (and fast)
    for _ in range(k):
        options = [v for v in graph.vertices if v not in col and graph._domain(v, col)]
        if not options:
            break
        v = rng.choice(options)
        col[v] = rng.choice(graph._domain(v, col))
    return graph.check_coloring(col)


def make_item(graph: GraphColoring, question: str, dead: bool, want: str):
    """One item, or None if no coloring with the wanted answer was found
    (a dead end can be impossible in sparse graphs with a loose color list)."""
    if dead and max(graph.degree(v) for v in graph.vertices) < len(graph.colors):
        return None                                # no vertex can see every color: no dead end exists
    rng = random.Random(f"{ITEM_SEED}:{graph.graph_id}:{question}:{dead}")
    n = graph.num_vertices
    extra = 1 if question == "move" else 0
    lo = max(1, math.ceil(COLORED_SHARE[0] * n))
    hi = max(lo, min(math.floor(COLORED_SHARE[1] * n), n - MIN_UNCOLORED - extra))
    fallback = None
    for _ in range(GENERATION_TRIES):
        col = _random_proper(graph, rng.randint(lo, hi), rng, from_reference=(want == "open_completable"))
        move = None
        if question == "move":
            if wiped_vertices(graph, col):
                continue                           # the coloring before the move must be open
            options = [v for v in graph.vertices if v not in col and graph.domain(v, col)]
            if not options:
                continue
            v = rng.choice(options)
            if want == "open_completable":
                done = graph.find_coloring(partial=col)
                if done is None:
                    continue
                c = done[v]
            else:
                c = rng.choice(graph.domain(v, col))
            move = (v, c)
        if n - len(final_coloring(col, move)) < MIN_UNCOLORED:
            continue
        wiped = wiped_vertices(graph, col, move)
        if bool(wiped) != dead:
            continue
        cat = category_of(graph, col, move)
        item = {"question": question, "coloring": col, "move": list(move) if move else None,
                "category": cat, "want": want}
        if cat == want:
            return item
        fallback = fallback or item
    if fallback is None and dead and question == "move":
        found = _grown_dead_move(graph, rng)
        if found:
            col, move = found
            fallback = {"question": question, "coloring": col, "move": list(move),
                        "category": "wipeout", "want": want}
    return fallback


def _grown_dead_move(graph: GraphColoring, rng: random.Random, tries: int = 200):
    """Fallback for dense graphs with few colors, where random partial colorings
    are nearly always dead already: grow an open coloring one legal color at a
    time and stop as soon as some legal move would wipe out a domain."""
    for _ in range(tries):
        col = {}
        while True:
            moves = [(v, c) for v in graph.vertices if v not in col for c in graph._domain(v, col)]
            if col:
                killers = [m for m in moves if graph.num_vertices - len(col) - 1 >= MIN_UNCOLORED
                           and wiped_vertices(graph, col, m)]
                if killers:
                    return dict(col), rng.choice(killers)
            safe = [m for m in moves if not wiped_vertices(graph, final_coloring(col, m))]
            if not safe:
                break
            v, c = rng.choice(safe)
            col[v] = c
    return None


def make_items(graph: GraphColoring, global_index: int) -> list:
    """Up to four items: (board, dead), (board, open), (move, dead), (move, open)."""
    items = []
    for qi, question in enumerate(QUESTIONS):
        for dead in (True, False):
            want = "wipeout" if dead else ["open_completable", "open_unsolvable"][(global_index + qi) % 2]
            it = make_item(graph, question, dead, want)
            if it is not None:
                items.append(it)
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
    wiped = wiped_vertices(graph, combo["coloring"], combo["move"])
    return {
        "Question": combo["question"],
        "Coloring": json.dumps(combo["coloring"]),
        "Move": json.dumps(combo["move"]),
        "Colored Vertices": len(final_coloring(combo["coloring"], combo["move"])),
        "Color Budget": graph.meta.get("color_budget", ""),
        "Category": combo["category"],
        "Expected Dead End": bool(wiped),
        "Expected Empty Vertices": json.dumps(wiped),
    }


def run_slm_inference():
    common.run_inference(
        "GRAPH COLORING DEAD-END DETECTION TESTER", files, make_combinations,
        lambda c, g: build_prompt(g, c["coloring"], c["question"], c["move"], c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['question']}, {c['category']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED)


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

VERDICT_RE = re.compile(r"DEAD[_ -]?END\b\W{0,6}?[:=]\W{0,6}?(true|false|yes|no)\b", re.IGNORECASE)
LIST_LABEL_RE = re.compile(r"EMPTY[_ ]DOMAIN[_ ]VERTICES?\b\W{0,6}?[:=]", re.IGNORECASE)


def parse_response(response: str) -> dict:
    """Verdict = the last "DEAD_END: True/False"; vertices = every vertex name
    after the last EMPTY_DOMAIN_VERTICES label (up to a later verdict). A
    missing list with verdict False means []."""
    text = common.strip_reasoning(str(response))
    out = {"verdict": None, "vertices": None, "verdict_label": False, "list_label": False}
    v = list(VERDICT_RE.finditer(text))
    if v:
        out["verdict_label"] = True
        out["verdict"] = v[-1].group(1).lower() in ("true", "yes")
    labels = list(LIST_LABEL_RE.finditer(text))
    if labels:
        out["list_label"] = True
        region = text[labels[-1].end():]
        later = VERDICT_RE.search(region)
        if later:
            region = region[:later.start()]
        out["vertices"] = {f"V{int(m.group(1))}" for m in VERTEX_RE.finditer(region)}
    elif out["verdict"] is False:
        out["vertices"] = set()
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → verdict        : DEAD_END matches the truth
#  50 pts → identification : F1 between the listed and the true empty-domain vertices
#                            (both empty = full credit)
#  not scored → format check         : 5 for the DEAD_END line, 5 for the EMPTY_DOMAIN_VERTICES line

def score_response(response: str, graph: GraphColoring, coloring: dict, move=None) -> dict:
    truth = set(wiped_vertices(graph, coloring, move))
    p = parse_response(response)
    pred = p["vertices"]
    verdict_ok = p["verdict"] is not None and p["verdict"] == bool(truth)
    prec, rec, f1 = common.f1_counts(len(truth & pred) if pred is not None else 0,
                                     len(pred) if pred is not None else 0, len(truth))
    if pred is None:
        f1 = 0.0
    res = {
        "parsed": p["verdict"] is not None or pred is not None,
        "verdict": p["verdict"], "expected_verdict": bool(truth), "verdict_correct": verdict_ok,
        "predicted": sorted(pred, key=vertex_key) if pred is not None else None,
        "expected": sorted(truth, key=vertex_key),
        "missed": sorted(truth - (pred or set()), key=vertex_key),
        "hallucinated": sorted((pred or set()) - truth, key=vertex_key),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "verdict_score": 50.0 if verdict_ok else 0.0,
        "identification_score": round(50 * f1, 2),
        "format_score": 5.0 * p["verdict_label"] + 5.0 * p["list_label"],
    }
    res["total_score"] = round(res["verdict_score"] + res["identification_score"], 2)
    return res


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Verdict Score (50)", "Identification Score (50)", "Format Check (0-10, not scored)",
    "LLM Dead End", "Verdict Correct", "LLM Empty Vertices", "Missed Vertices", "Hallucinated Vertices",
    "Parsed", "Judge Note",
]
METRICS = [("Verdict Acc", "Verdict Correct", "bool"), ("Avg Ident", "Identification Score (50)", "mean")]


def score_row(row: dict, graph: GraphColoring):
    col = common.coloring_from_json(row["Coloring"])
    move = json.loads(row["Move"]) if row.get("Move") else None
    sc = score_response(row["Raw Response"], graph, col, move)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Empty Vertices") and json.loads(row["Expected Empty Vertices"]) != sc["expected"]:
        note += " | WARNING: logged Expected Empty Vertices differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"], "Verdict Score (50)": sc["verdict_score"],
        "Identification Score (50)": sc["identification_score"], "Format Check (0-10, not scored)": sc["format_score"],
        "LLM Dead End": sc["verdict"], "Verdict Correct": sc["verdict_correct"],
        "LLM Empty Vertices": json.dumps(sc["predicted"]) if sc["predicted"] is not None else "",
        "Missed Vertices": json.dumps(sc["missed"]), "Hallucinated Vertices": json.dumps(sc["hallucinated"]),
        "Parsed": sc["parsed"], "Judge Note": note,
    }
    after = final_coloring(col, move)
    detail = "\n".join([
        f"{row['Question']} | {row['Category']} | move={move}",
        graph.coloring_description(col),
        "  domains after: " + json.dumps({v: d for v, d in graph.domains(after).items() if v not in after}),
        f"  Verdict        (50): {sc['verdict_score']:.2f}  [LLM={sc['verdict']}  expected={sc['expected_verdict']}]",
        f"  Identification (50): {sc['identification_score']:.2f}  [LLM={sc['predicted']}  expected={sc['expected']}]",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}",
    ])
    return updates, detail


def _confusion(judged: list) -> str:
    n = len(judged)
    tp = sum(r["Expected Dead End"] == "True" and r["LLM Dead End"] == "True" for r in judged)
    fn = sum(r["Expected Dead End"] == "True" and r["LLM Dead End"] != "True" for r in judged)
    fp = sum(r["Expected Dead End"] == "False" and r["LLM Dead End"] == "True" for r in judged)
    tn = sum(r["Expected Dead End"] == "False" and r["LLM Dead End"] == "False" for r in judged)
    trap = [r for r in judged if r["Category"] == "open_unsolvable"]
    return "\n".join([
        f"Verdict accuracy  : {tp + tn}/{n}  ({100 * (tp + tn) / n:.1f}%)",
        f"Verdict confusion : TP={tp}  FN={fn}  FP={fp}  TN={tn}  "
        f"no verdict={sum(r['LLM Dead End'] == '' for r in judged)}",
        f"Unsolvable trap   : {sum(r['LLM Dead End'] == 'True' for r in trap)}/{len(trap)} "
        f"open-but-unsolvable colorings wrongly called a dead end",
    ])


def run_dead_end_judge():
    common.run_judge(
        "GRAPH COLORING DEAD-END DETECTION", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE (board = current coloring, move = after a move)", QUESTIONS),
            ("Category", "BREAKDOWN BY CATEGORY", ["wipeout", "open_completable", "open_unsolvable"]),
            ("Expected Dead End", "BREAKDOWN BY TRUE ANSWER (dead end?)", ["True", "False"]),
            ("Color Budget", "BREAKDOWN BY COLOR BUDGET (tight = exactly chi colors, loose = chi + 1)",
             ["tight", "loose"]),
        ],
        extra_report=_confusion)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_dead_end_judge()
