"""CSP Task Type 2 (Constraint Violation Detection) on graph coloring.

For every graph in the dataset, COLORINGS are built from the graph's reference
coloring at several fill levels (about 20-35%, 45-60%, 70-85% and 100% of the
vertices colored, see FILL_LEVELS). Some colorings get one or two clashes
injected, so two vertices joined by an edge share a color. The SLM is shown one
graph plus one coloring per prompt and must say whether any constraint is
violated and, if so, which edges.

Each coloring is asked twice: with edge weights in the graph description and
without them (see ENCODINGS). Weights never matter for coloring, so the paired
scores show whether irrelevant numbers distract the model.

Colorings are built deterministically from COLORING_SEED, so every run asks the
same questions. The judge (run_violation_judge) is fully deterministic: it
recomputes the true violations with graph_coloring.py and scores by exact
comparison, with no LLM involved.
"""
import json
import sys
import os
import math
import random
import re

import graph_coloring_common as common
from graph_coloring import GraphColoring, normalize_color, vertex_key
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
ENCODINGS = ["weighted", "unweighted"]      # each coloring is asked once per encoding
NUMBER_OF_PROMPTS_PER_ITEM = 1              # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                    # None = all prompts; else this many, stratified (pairs kept together)
MENTION_WEIGHTS_IRRELEVANT = False          # True adds "edge weights do not matter" to the rules

# Coloring generation
COLORING_SEED = 42                          # each graph uses random.Random(f"{COLORING_SEED}:{graph_id}")
# One coloring per entry: (fill level name, min share of vertices colored, max share).
FILL_LEVELS = [("sparse", 0.20, 0.35), ("medium", 0.45, 0.60), ("dense", 0.70, 0.85), ("full", 1.0, 1.0)]
VIOLATED_COLORINGS_PER_GRAPH = 2            # how many of each graph's colorings get clashes (balanced per level)
CLASH_CANDIDATES = 25                       # a clash is the least disruptive of this many random tries

files = common.TaskFiles(LM_STUDIO_MODEL, "gc_violation")

# ============================================================================
# PROMPT
# ============================================================================

VIOLATION_PROMPT = """DO NOT USE THE INTERNET.
You are given an undirected graph and a coloring of some or all of its vertices.

GRAPH COLORING RULES (the constraints):
- Each vertex may be given one color from this list: {colors}.
- Two vertices joined by an edge must NOT have the same color.{weights_note}

GRAPH:
{graph}

CURRENT COLORING:
Each line gives one vertex and its color. "uncolored" means the vertex has no color yet.
{coloring}

YOUR TASK:
Decide whether this coloring breaks the rule above.
- A violation is an edge whose two vertices have the same color.
- Uncolored vertices never cause a violation. A coloring that is not finished is NOT a violation.
- Do not color any more vertices and do not judge whether the coloring can be finished. Only check the colors that are already given.

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
HAS_VIOLATION: True or False
VIOLATIONS: a JSON list with one entry for every edge whose two vertices have the same color. Each entry is [vertex, vertex, color]: ["V2", "V7", "Blue"] means that V2 and V7 are joined by an edge and both are colored Blue. Write each such edge once. If there is no violation, write [].
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical graph. DO NOT copy these values. It says that the edges V1 - V4 and V3 - V4 both join two Red vertices:
HAS_VIOLATION: True
VIOLATIONS: [["V1", "V4", "Red"], ["V3", "V4", "Red"]]
Do not write anything after the answer.
{closing}"""

WEIGHTS_NOTE = "\n- Edge weights have nothing to do with coloring. Ignore them."


def build_prompt(graph: GraphColoring, coloring: dict, encoding: str) -> str:
    """Prompt describing the graph and the coloring (never the reference coloring)."""
    weighted = encoding == "weighted"
    return VIOLATION_PROMPT.format(explain=af.explain(af.graph_sentences(graph.num_vertices)), closing=af.closing(af.graph_sentences(graph.num_vertices)),
        colors=", ".join(graph.colors),
        weights_note=WEIGHTS_NOTE if weighted and MENTION_WEIGHTS_IRRELEVANT else "",
        graph=graph.graph_description(weighted=weighted),
        coloring=graph.coloring_description(coloring),
    )


# ============================================================================
# COLORING GENERATION
# ============================================================================

def expected_violations(graph: GraphColoring, coloring: dict) -> list:
    """True violations as sorted [vertex, vertex, color] triples (lower vertex first)."""
    return graph.violations(coloring)


def violated_levels_for(graph_index: int, num_levels: int) -> set:
    """Which fill levels (0-based) of the graph at ``graph_index`` get clashes.

    Every fill level is violated equally often across graphs. When half the
    levels are violated, consecutive graphs get complementary sets (e.g.
    {sparse, dense} then {medium, full}), so any even number of graphs is exactly
    balanced. Otherwise all combinations are cycled through. The order is
    shuffled once with COLORING_SEED.
    """
    from itertools import combinations
    k = VIOLATED_COLORINGS_PER_GRAPH
    levels = range(num_levels)
    rng = random.Random(f"{COLORING_SEED}:violated-levels:{num_levels}:{k}")
    if 2 * k == num_levels:
        firsts = [set(c) for c in combinations(levels, k) if 0 in c]
        rng.shuffle(firsts)
        cycle = [s for first in firsts for s in (first, set(levels) - first)]
    else:
        cycle = [set(c) for c in combinations(levels, k)]
        rng.shuffle(cycle)
    return cycle[graph_index % len(cycle)]


def _colored_count(n: int, lo: float, hi: float, rng: random.Random) -> int:
    a, b = max(2, math.ceil(lo * n)), max(2, math.floor(hi * n))
    return rng.randint(min(a, b), max(a, b))


def _inject_clash(graph: GraphColoring, coloring: dict, rng: random.Random) -> dict:
    """Return a copy of ``coloring`` in which some edge joins two equal colors.

    One try: pick a colored vertex u and a neighbor w. If w is colored, w gets
    u's color; otherwise w is colored with u's color and another colored vertex
    is uncolored, so the number of colored vertices stays the same. Of
    CLASH_CANDIDATES tries, the one creating the fewest violations is kept
    (in a dense graph one recolored vertex can clash with many neighbors).
    """
    colored = list(coloring)
    best, best_count = None, None
    for _ in range(CLASH_CANDIDATES):
        new = dict(coloring)
        u = rng.choice(colored)
        w = rng.choice(graph.neighbors(u))
        if w not in new:
            others = [x for x in colored if x != u]
            if others:
                del new[rng.choice(others)]
        new[w] = new[u]
        count = len(graph.violations(new))
        if count and (best_count is None or count < best_count):
            best, best_count = new, count
    return best


def make_colorings(graph: GraphColoring, graph_index: int) -> list:
    """Build this graph's colorings (one per fill level), deterministically.

    A coloring starts as a random subset of the reference coloring, which can
    never contain a violation. VIOLATED_COLORINGS_PER_GRAPH of them (see
    :func:`violated_levels_for`) then get 1 clash (sparse level) or 1-2 clashes
    (other levels). Every coloring is checked: valid ones have no violation,
    violated ones have at least one, and no two colorings of a graph are identical.

    Returns a list of dicts: item_number, level, coloring ({vertex: color}),
    colored, violated, violations.
    """
    rng = random.Random(f"{COLORING_SEED}:{graph.graph_id}")
    violated_levels = violated_levels_for(graph_index, len(FILL_LEVELS))
    ref = graph.reference_coloring
    out, seen = [], set()
    for i, (level, lo, hi) in enumerate(FILL_LEVELS):
        violated = i in violated_levels
        for _ in range(1000):
            k = _colored_count(graph.num_vertices, lo, hi, rng)
            chosen = rng.sample(graph.vertices, k)
            coloring = {v: ref[v] for v in graph.vertices if v in chosen}
            if violated:
                for _ in range(1 if level == "sparse" else rng.choice([1, 2])):
                    coloring = _inject_clash(graph, coloring, rng)
            coloring = graph.check_coloring(coloring)
            found = expected_violations(graph, coloring)
            key = json.dumps(coloring)
            if bool(found) == violated and key not in seen:
                break
        else:
            raise RuntimeError(f"could not build a {level} coloring for {graph.graph_id}")
        seen.add(key)
        out.append({"item_number": i + 1, "level": level, "coloring": coloring,
                    "colored": len(coloring), "violated": violated, "violations": found})
    return out


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    items = []
    for graph in common.select_graphs(TIERS, DENSITIES, NUMBER_OF_GRAPHS_PER_CELL):
        for c in make_colorings(graph, common.graph_index(graph)):
            items.append({"graph_id": graph.graph_id, "tier": graph.meta["tier"],
                          "density_label": graph.meta["density_label"],
                          "item_number": c["item_number"], "level": c["level"],
                          "coloring": c["coloring"], "colored": c["colored"]})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, graph: GraphColoring) -> dict:
    expected = expected_violations(graph, combo["coloring"])
    return {
        "Fill Level": combo["level"],
        "Colored Vertices": combo["colored"],
        "Coloring": json.dumps(combo["coloring"]),
        "Expected Has Violation": bool(expected),
        "Expected Violations": json.dumps(expected),
    }


def run_slm_inference():
    common.run_inference(
        "GRAPH COLORING CONSTRAINT VIOLATION TESTER", files, make_combinations,
        lambda combo, graph: build_prompt(graph, combo["coloring"], combo["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda combo: f"({combo['level']}, {combo['colored']} colored)",
        max_prompts=MAX_PROMPTS_COUNT, seed=COLORING_SEED)


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

# "HAS_VIOLATION: True", "has violations = yes", "**HAS_VIOLATION:** false", ...
VERDICT_RE = re.compile(
    r"HAS[_ ]VIOLATIONS?\W{0,4}?[:=]\W{0,4}?(true|false|yes|no)\b", re.IGNORECASE)
# "VIOLATIONS:" but not "HAS_VIOLATION(S):"
VIOLATIONS_LABEL_RE = re.compile(r"(?<!HAS_)(?<!HAS )\bVIOLATIONS\b\W{0,4}?[:=]", re.IGNORECASE)
# A vertex name or a palette color, in order of appearance.
TOKEN_RE = re.compile(r"\bV\s*(\d+)\b|\b(red|green|blue|yellow|purple|orange)\b", re.IGNORECASE)


def _entries(region: str) -> list:
    """Read (vertex, vertex, color or None) entries from free text.

    Tokens are read left to right: two vertex names start an entry and a color
    right after them finishes it. So ["V2","V7","Blue"], ('V2', 'V7', 'blue'),
    "V2 - V7 (both Blue)" and "V2 and V7: Blue" all give (V2, V7, Blue).
    Numbers that are not vertex names (such as edge weights) are ignored.
    """
    entries, pending = [], []
    for m in TOKEN_RE.finditer(region):
        if m.group(1) is not None:
            pending.append(f"V{int(m.group(1))}")
            if len(pending) == 3:                  # a third vertex: the first pair had no color
                entries.append((pending[0], pending[1], None))
                pending = pending[2:]
        elif len(pending) == 2:
            entries.append((pending[0], pending[1], normalize_color(m.group(2))))
            pending = []
    if len(pending) == 2:
        entries.append((pending[0], pending[1], None))
    return entries


def parse_response(response: str) -> dict:
    """Extract the verdict and the listed violations, tolerating formatting slips.

    The verdict is the last "HAS_VIOLATION: True/False" (yes/no, any case, with
    markdown or spaces). The violations are read after the last "VIOLATIONS:"
    label, entry by entry (see :func:`_entries`), so JSON errors, quotes, tuples
    or prose do not matter. "[]", "none" and similar mean an empty list. If the
    list is missing but the verdict is False, the list is taken as empty.

    Returns a dict with:
        verdict          True / False, or None if not found
        violations       {(lower vertex, higher vertex): color or None}, or None
        verdict_label    whether the HAS_VIOLATION label was found
        violations_label whether the VIOLATIONS label was found
    """
    text = common.strip_reasoning(str(response))
    out = {"verdict": None, "violations": None, "verdict_label": False, "violations_label": False}

    verdicts = list(VERDICT_RE.finditer(text))
    if verdicts:
        out["verdict_label"] = True
        out["verdict"] = verdicts[-1].group(1).lower() in ("true", "yes")

    labels = list(VIOLATIONS_LABEL_RE.finditer(text))
    if labels:
        out["violations_label"] = True
        region = text[labels[-1].end():]
        later_verdict = VERDICT_RE.search(region)   # stop before a verdict written after the list
        if later_verdict:
            region = region[:later_verdict.start()]
        found = {}
        for a, b, color in _entries(region):
            if a == b:
                continue
            pair = tuple(sorted((a, b), key=vertex_key))
            found.setdefault(pair, color)          # an edge written twice: the first one counts
        out["violations"] = found                  # empty if "[]", "none" or nothing readable
    elif out["verdict"] is False:
        out["violations"] = {}                     # "no violation" implies an empty list
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → verdict        : HAS_VIOLATION matches whether the coloring has any violation
#  50 pts → identification : F1 between the listed and the true violating edges. A listed
#                            edge counts as correct if it is a true violating edge and its
#                            color (when given) is the shared color; the order of the two
#                            vertices does not matter. Both empty is full credit.
#  not scored → format check         : 5 for a readable HAS_VIOLATION line, 5 for a VIOLATIONS line.
#                            JSON syntax itself is never penalised.

def score_response(response: str, graph: GraphColoring, coloring: dict) -> dict:
    """Score one response against the violations recomputed from graph_coloring.py."""
    truth = {(a, b): c for a, b, c in expected_violations(graph, coloring)}
    has_violation = bool(truth)
    parsed = parse_response(response)
    pred = parsed["violations"]

    verdict_ok = parsed["verdict"] is not None and parsed["verdict"] == has_violation
    if pred is None:
        correct, wrong_color = set(), set()
        precision = recall = f1 = 0.0
    else:
        correct = {p for p, c in pred.items() if p in truth and c in (None, truth[p])}
        wrong_color = {p for p, c in pred.items() if p in truth and c not in (None, truth[p])}
        precision, recall, f1 = common.f1_counts(len(correct), len(pred), len(truth))

    def triples(pairs, colors):
        return [[a, b, colors.get((a, b))]
                for a, b in sorted(pairs, key=lambda p: (vertex_key(p[0]), vertex_key(p[1])))]

    result = {
        "parsed": parsed["verdict"] is not None or pred is not None,
        "verdict": parsed["verdict"],
        "expected_verdict": has_violation,
        "verdict_correct": verdict_ok,
        "predicted": triples(pred, pred) if pred is not None else None,
        "expected": triples(truth, truth),
        "missed": triples(set(truth) - correct, truth),
        "hallucinated": triples(set(pred or {}) - set(truth), pred or {}),
        "wrong_color": triples(wrong_color, pred or {}),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "verdict_score": 50.0 if verdict_ok else 0.0,
        "identification_score": round(50 * f1, 2),
        "format_score": 5.0 * parsed["verdict_label"] + 5.0 * parsed["violations_label"],
    }
    result["total_score"] = round(result["verdict_score"] + result["identification_score"], 2)
    return result


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Verdict Score (50)", "Identification Score (50)", "Format Check (0-10, not scored)",
    "LLM Has Violation", "Verdict Correct", "LLM Violations", "Missed Violations",
    "Hallucinated Violations", "Wrong Color Violations", "Parsed", "Judge Note",
]
METRICS = [("Verdict Acc", "Verdict Correct", "bool"), ("Avg Ident", "Identification Score (50)", "mean")]


def score_row(row: dict, graph: GraphColoring):
    coloring = common.coloring_from_json(row["Coloring"])
    sc = score_response(row["Raw Response"], graph, coloring)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Violations") and json.loads(row["Expected Violations"]) != sc["expected"]:
        note += " | WARNING: logged Expected Violations differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"],
        "Verdict Score (50)": sc["verdict_score"],
        "Identification Score (50)": sc["identification_score"],
        "Format Check (0-10, not scored)": sc["format_score"],
        "LLM Has Violation": sc["verdict"],
        "Verdict Correct": sc["verdict_correct"],
        "LLM Violations": json.dumps(sc["predicted"]) if sc["predicted"] is not None else "",
        "Missed Violations": json.dumps(sc["missed"]),
        "Hallucinated Violations": json.dumps(sc["hallucinated"]),
        "Wrong Color Violations": json.dumps(sc["wrong_color"]),
        "Parsed": sc["parsed"],
        "Judge Note": note,
    }
    detail = "\n".join([
        graph.coloring_description(coloring),
        f"  Verdict        (50): {sc['verdict_score']:.2f}  "
        f"[LLM={sc['verdict']}  expected={sc['expected_verdict']}]",
        f"  Identification (50): {sc['identification_score']:.2f}  "
        f"[P={sc['precision']:.3f} R={sc['recall']:.3f}]",
        f"      expected     : {sc['expected']}",
        f"      LLM          : {sc['predicted']}",
        f"      missed       : {sc['missed']}",
        f"      hallucinated : {sc['hallucinated']}",
        f"      wrong color  : {sc['wrong_color']}",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}",
    ])
    return updates, detail


def _confusion(judged: list) -> str:
    n = len(judged)
    tp = sum(r["Expected Has Violation"] == "True" and r["LLM Has Violation"] == "True" for r in judged)
    fn = sum(r["Expected Has Violation"] == "True" and r["LLM Has Violation"] != "True" for r in judged)
    fp = sum(r["Expected Has Violation"] == "False" and r["LLM Has Violation"] == "True" for r in judged)
    tn = sum(r["Expected Has Violation"] == "False" and r["LLM Has Violation"] == "False" for r in judged)
    no_verdict = sum(r["LLM Has Violation"] == "" for r in judged)
    return "\n".join([
        f"Verdict accuracy  : {tp + tn}/{n}  ({100 * (tp + tn) / n:.1f}%)",
        f"Verdict confusion : TP={tp} (violation caught)  FN={fn} (violation missed)  "
        f"FP={fp} (false alarm)  TN={tn} (valid coloring passed)  no verdict={no_verdict}",
    ])


def run_violation_judge():
    common.run_judge(
        "GRAPH COLORING CONSTRAINT VIOLATION", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[("Fill Level", "BREAKDOWN BY FILL LEVEL", [lv for lv, *_ in FILL_LEVELS]),
                          ("Expected Has Violation", "BREAKDOWN BY TRUE ANSWER (has violation?)",
                           ["True", "False"])],
        extra_report=_confusion)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_violation_judge()
