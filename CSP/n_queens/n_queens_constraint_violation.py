"""CSP Task Type 2 (Constraint Violation Detection) on N-Queens.

CSP view: one variable per row (R1 .. Rn) whose value is the column of that
row's queen; constraints: no two queens share a column or a diagonal. Every
board shown has at most one queen per row, as in this formulation.

For every instance in the dataset, BOARDS are built from the instance's
solution at several fill levels (about 25-40%, 45-60%, 70-85% and 100% of the
rows holding a queen, see FILL_LEVELS). Some boards get one or two clashes
injected: a queen is moved (or added) so that it shares a column or a diagonal
with another queen. The SLM is shown one board per prompt and must say
whether any pair of queens attacks each other and, if so, which pairs.

Boards are built deterministically from BOARD_SEED. The judge
(run_constraint_violation_judge) is fully deterministic: it recomputes the
attacking pairs with n_queens.py and scores by exact comparison, with no LLM
involved.
"""
import json
import sys
import os
import math
import random
import re
from itertools import combinations

import n_queens_common as common
from n_queens import NQueens, attack_kind
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import answer_format as af  # noqa: E402

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration (LM Studio)
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_STUDIO_MODEL = "qwen3-4b-instruct-2507"
SLM_TEMPERATURE = 0.3

# Instance selection (deterministic: instances are taken in file order)
SIZES = list(range(4, 13))              # board sizes to test (dataset has n = 4 .. 12)
NUMBER_OF_INSTANCES_PER_SIZE = None     # None = all 8 instances of each size; else the first N
ENCODINGS = ["grid"]                    # "grid" ("ROW 2: . . Q .") and/or "coordinates" ("ROW 2: queen in column 3")
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by fill level and size

# Board generation
BOARD_SEED = 42                         # each instance's boards use random.Random(f"{BOARD_SEED}:{instance_id}")
# One board per entry: (fill level name, min share of rows with a queen, max share).
FILL_LEVELS = [("sparse", 0.25, 0.40), ("medium", 0.45, 0.60), ("dense", 0.70, 0.85), ("full", 1.0, 1.0)]
VIOLATED_BOARDS_PER_INSTANCE = 2        # how many of each instance's boards get clashes (balanced per level)
CLASH_CANDIDATES = 25                   # a clash is the least disruptive of this many random tries

files = common.TaskFiles(LM_STUDIO_MODEL, "nq_constraint_violation")

# ============================================================================
# PROMPT
# ============================================================================

CONSTRAINT_VIOLATION_PROMPT = """DO NOT USE THE INTERNET.
You are given a {n}x{n} chessboard with some queens on it. Each row holds at most one queen.

N-QUEENS RULES (the constraints):
- No two queens may be in the same column.
- No two queens may be on the same diagonal. The queens in row r1, column c1 and in row r2, column c2 are on the same diagonal when the distance between the rows equals the distance between the columns, that is |r1 - r2| = |c1 - c2|.
- These rules apply to every pair of queens, even if another queen stands between them.

BOARD:
Rows are numbered 1 to {n} from top to bottom, and columns 1 to {n} from left to right.
{board_legend}
{board}

YOUR TASK:
Decide whether this board breaks any of the rules above.
- A violation is a pair of queens in the same column or on the same diagonal.
- Rows without a queen never cause a violation. A board with fewer than {n} queens is NOT a violation.
- Do not add or move queens and do not judge whether the board can be completed. Only check the queens that are on the board.

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
HAS_VIOLATION: True or False
VIOLATIONS: a JSON list with one entry for every pair of queens that break a rule. Each entry is [row, row, kind]: the row numbers of the two queens (smaller first) and the kind of clash, "column" or "diagonal". For example, [2, 5, "diagonal"] means that the queens in rows 2 and 5 are on the same diagonal. If three queens share a column or a diagonal, write all three pairs. If there is no violation, write [].
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical board. DO NOT copy these values. It says that the queens in rows 1 and 3 share a column and the queens in rows 2 and 4 share a diagonal:
HAS_VIOLATION: True
VIOLATIONS: [[1, 3, "column"], [2, 4, "diagonal"]]
Do not write anything after the answer.
{closing}"""

BOARD_LEGEND = {
    "grid": 'Each line below is one row, read from left to right (the first symbol is column 1). '
            '"Q" is a queen and "." is an empty square.',
    "coordinates": "Each line below gives the column of the queen in that row, or says that the row has no queen.",
}


def build_prompt(q: NQueens, placement: dict, encoding: str = "grid") -> str:
    """Prompt describing the board (the solution is never shown)."""
    return CONSTRAINT_VIOLATION_PROMPT.format(explain=af.explain(af.queens_sentences(q.n)), closing=af.closing(af.queens_sentences(q.n)),
        n=q.n, board_legend=BOARD_LEGEND[encoding], board=q.describe(placement, encoding))


# ============================================================================
# BOARD GENERATION
# ============================================================================

def expected_violations(q: NQueens, placement: dict) -> list:
    """True attacking pairs as [row i, row j, "column" | "diagonal"], i < j, in row order."""
    return q.conflicts(placement)


def violated_levels_for(index: int, num_levels: int) -> set:
    """Which fill levels (0-based) of the instance at ``index`` get clashes.

    Every fill level is violated equally often across instances. When half the
    levels are violated, consecutive instances get complementary sets (e.g.
    {sparse, dense} then {medium, full}), so any even number of instances is
    exactly balanced. Otherwise all combinations are cycled through. The order
    is shuffled once with BOARD_SEED.
    """
    k = VIOLATED_BOARDS_PER_INSTANCE
    levels = range(num_levels)
    rng = random.Random(f"{BOARD_SEED}:violated-levels:{num_levels}:{k}")
    if 2 * k == num_levels:
        firsts = [set(c) for c in combinations(levels, k) if 0 in c]
        rng.shuffle(firsts)
        cycle = [s for first in firsts for s in (first, set(levels) - first)]
    else:
        cycle = [set(c) for c in combinations(levels, k)]
        rng.shuffle(cycle)
    return cycle[index % len(cycle)]


def _queen_count(n: int, lo: float, hi: float, rng: random.Random) -> int:
    a, b = max(2, math.ceil(lo * n)), max(2, math.floor(hi * n))
    return rng.randint(min(a, b), max(a, b))


def _inject_clash(q: NQueens, placement: dict, rng: random.Random) -> dict:
    """Return a copy of ``placement`` in which some pair of queens attacks.

    One try: pick a queen (row src) and another row tgt, and put tgt's queen in
    a column that src attacks (same column or diagonal). If tgt had no queen,
    another queen is removed, so the number of queens stays the same. Of
    CLASH_CANDIDATES tries, the one creating the fewest attacking pairs is kept.
    """
    best, best_count = None, None
    for _ in range(CLASH_CANDIDATES):
        new = dict(placement)
        src = rng.choice(list(new))
        tgt = rng.choice([r for r in q.rows if r != src])
        cols = [c for c in range(1, q.n + 1)
                if c != new.get(tgt) and attack_kind(src, new[src], tgt, c)]
        if not cols:
            continue
        if tgt not in new:
            others = [r for r in new if r != src]
            if others:
                del new[rng.choice(others)]
        new[tgt] = rng.choice(cols)
        count = len(q.conflicts(new))
        if count and (best_count is None or count < best_count):
            best, best_count = new, count
    if best is None:
        raise RuntimeError(f"could not inject a clash for {q.instance_id}")
    return best


def make_boards(q: NQueens, index: int) -> list:
    """Build this instance's boards (one per fill level), deterministically.

    A board starts as a random subset of the instance's solution, which can
    never contain a clash. VIOLATED_BOARDS_PER_INSTANCE of them (see
    :func:`violated_levels_for`) then get 1 clash (sparse level) or 1-2 clashes
    (other levels). Every board is checked: valid boards have no attacking
    pair, violated boards have at least one, no two boards of an instance are
    identical, and every row holds at most one queen.

    Args:
        index: the instance's 0-based position among instances of its board size.

    Returns a list of dicts: item_number, level, placement ({row: column}),
    queens, violated, violations.
    """
    if q.solution is None:
        raise ValueError(f"instance {q.instance_id} has no solution")
    rng = random.Random(f"{BOARD_SEED}:{q.instance_id}")
    violated_levels = violated_levels_for(index, len(FILL_LEVELS))
    boards, seen = [], set()
    for i, (level, lo, hi) in enumerate(FILL_LEVELS):
        violated = i in violated_levels
        for _ in range(1000):
            k = _queen_count(q.n, lo, hi, rng)
            rows = rng.sample(q.rows, k)
            placement = {r: q.solution[r] for r in sorted(rows)}
            if violated:
                for _ in range(1 if level == "sparse" else rng.choice([1, 2])):
                    placement = _inject_clash(q, placement, rng)
            placement = q.check_placement(placement)
            found = expected_violations(q, placement)
            key = common.placement_to_json(placement)
            if bool(found) == violated and key not in seen:
                break
        else:
            raise RuntimeError(f"could not build a {level} board for {q.instance_id}")
        seen.add(key)
        boards.append({"item_number": i + 1, "level": level, "placement": placement,
                       "queens": len(placement), "violated": violated, "violations": found})
    return boards


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    items = []
    for q in common.select_instances(SIZES, NUMBER_OF_INSTANCES_PER_SIZE):
        for b in make_boards(q, common.instance_index(q)):
            items.append({"instance_id": q.instance_id, "n": q.n, "tier": q.meta["tier"],
                          "item_number": b["item_number"], "level": b["level"],
                          "placement": {str(r): c for r, c in b["placement"].items()},
                          "queens": b["queens"]})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def _placement(combo: dict) -> dict:
    return {int(r): c for r, c in combo["placement"].items()}


def csv_fields(combo: dict, q: NQueens) -> dict:
    p = _placement(combo)
    expected = expected_violations(q, p)
    return {
        "Fill Level": combo["level"],
        "Queens": combo["queens"],
        "Placement": common.placement_to_json(p),
        "Expected Has Violation": bool(expected),
        "Expected Violations": json.dumps(expected),
    }


def run_slm_inference():
    level_rank = {lv: i for i, (lv, *_) in enumerate(FILL_LEVELS)}
    common.run_inference(
        "N-QUEENS CONSTRAINT VIOLATION TESTER", files, make_combinations,
        lambda c, q: build_prompt(q, _placement(c), c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['n']}x{c['n']}, {c['level']}, {c['queens']} queens)",
        max_prompts=MAX_PROMPTS_COUNT, seed=BOARD_SEED,
        # level-major: every fill level and board size is covered evenly
        stratum_of=lambda c: (level_rank[c["level"]], c["n"]))


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

# "HAS_VIOLATION: True", "has violations = yes", "**HAS_VIOLATION:** false", ...
VERDICT_RE = re.compile(
    r"HAS[_ ]VIOLATIONS?\W{0,4}?[:=]\W{0,4}?(true|false|yes|no)\b", re.IGNORECASE)
# "VIOLATIONS:" but not "HAS_VIOLATION(S):"
VIOLATIONS_LABEL_RE = re.compile(r"(?<!HAS_)(?<!HAS )\bVIOLATIONS\b\W{0,4}?[:=]", re.IGNORECASE)
# A square written as "R2C3" / "row 2, column 3" (only the row matters), a bare number,
# or a clash kind.
TOKEN_RE = re.compile(
    r"\bR(?:OW)?\s*(\d+)\s*,?\s*C(?:OL(?:UMN)?)?\s*\d+\b"
    r"|\b(\d+)\b"
    r"|\b(columns?|cols?|anti[- ]?diagonals?|diagonals?|diags?)\b", re.IGNORECASE)


def _kind(word: str) -> str:
    return "column" if word.lower().startswith("col") else "diagonal"


def _entries(region: str) -> list:
    """Read (row, row, kind or None) entries from free text, left to right: two
    row numbers start an entry and a kind word right after them finishes it.
    So [2, 5, "diagonal"], (2, 5, 'diag'), "rows 2 and 5: diagonal" and
    ["R2C1", "R5C4", "diagonal"] all give (2, 5, diagonal)."""
    entries, pending = [], []
    for m in TOKEN_RE.finditer(region):
        number = m.group(1) or m.group(2)
        if number is not None:
            pending.append(int(number))
            if len(pending) == 3:              # a third number: the first pair had no kind
                entries.append((pending[0], pending[1], None))
                pending = pending[2:]
        elif len(pending) == 2:
            entries.append((pending[0], pending[1], _kind(m.group(3))))
            pending = []
    if len(pending) == 2:
        entries.append((pending[0], pending[1], None))
    return entries


def parse_response(response: str) -> dict:
    """Extract the verdict and the listed attacking pairs, tolerating formatting slips.

    The verdict is the last "HAS_VIOLATION: True/False" (yes/no, any case, with
    markdown or spaces). The pairs are read after the last "VIOLATIONS:" label,
    entry by entry (see :func:`_entries`), so JSON errors, quotes, tuples or
    prose do not matter. "[]" or "none" mean an empty list. If the list is
    missing but the verdict is False, the list is taken as empty.

    Returns a dict with:
        verdict          True / False, or None if not found
        violations       {(row i, row j): kind or None} with i < j, or None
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
        later_verdict = VERDICT_RE.search(region)  # stop before a verdict written after the list
        if later_verdict:
            region = region[:later_verdict.start()]
        found = {}
        for a, b, kind in _entries(region):
            if a != b:
                found.setdefault((min(a, b), max(a, b)), kind)   # a pair written twice: first counts
        out["violations"] = found
    elif out["verdict"] is False:
        out["violations"] = {}                     # "no violation" implies an empty list
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → verdict        : HAS_VIOLATION matches whether the board has any attacking pair
#  50 pts → identification : F1 between the listed and the true attacking pairs. A listed pair
#                            counts as correct if it is a true attacking pair and its kind (when
#                            given) is right; the order of the two rows does not matter.
#                            Both empty (a valid board answered with []) is full credit.
#  not scored → format check         : 5 for a readable HAS_VIOLATION line, 5 for a VIOLATIONS line.
#                            JSON syntax itself is never penalised.

def score_response(response: str, q: NQueens, placement: dict) -> dict:
    """Score one response against the attacking pairs recomputed from n_queens.py."""
    truth = {(i, j): k for i, j, k in expected_violations(q, placement)}
    has_violation = bool(truth)
    parsed = parse_response(response)
    pred = parsed["violations"]
    verdict_ok = parsed["verdict"] is not None and parsed["verdict"] == has_violation
    if pred is None:
        correct, wrong_kind = set(), set()
        precision = recall = f1 = 0.0
    else:
        correct = {p for p, k in pred.items() if p in truth and k in (None, truth[p])}
        wrong_kind = {p for p, k in pred.items() if p in truth and k not in (None, truth[p])}
        precision, recall, f1 = common.f1_counts(len(correct), len(pred), len(truth))

    def triples(pairs, kinds):
        return [[i, j, kinds.get((i, j))] for i, j in sorted(pairs)]

    result = {
        "parsed": parsed["verdict"] is not None or pred is not None,
        "verdict": parsed["verdict"],
        "expected_verdict": has_violation,
        "verdict_correct": verdict_ok,
        "predicted": triples(pred, pred) if pred is not None else None,
        "expected": triples(truth, truth),
        "missed": triples(set(truth) - correct, truth),
        "hallucinated": triples(set(pred or {}) - set(truth), pred or {}),
        "wrong_kind": triples(wrong_kind, pred or {}),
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
    "Hallucinated Violations", "Wrong Kind Violations", "Parsed", "Judge Note",
]
METRICS = [("Verdict Acc", "Verdict Correct", "bool"), ("Avg Ident", "Identification Score (50)", "mean")]


def score_row(row: dict, q: NQueens):
    p = common.placement_from_json(row["Placement"])
    sc = score_response(row["Raw Response"], q, p)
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
        "Wrong Kind Violations": json.dumps(sc["wrong_kind"]),
        "Parsed": sc["parsed"],
        "Judge Note": note,
    }
    detail = "\n".join([
        q.grid_description(p),
        f"  Verdict        (50): {sc['verdict_score']:.2f}  "
        f"[LLM={sc['verdict']}  expected={sc['expected_verdict']}]",
        f"  Identification (50): {sc['identification_score']:.2f}  "
        f"[P={sc['precision']:.3f} R={sc['recall']:.3f}]",
        f"      expected     : {sc['expected']}",
        f"      LLM          : {sc['predicted']}",
        f"      missed       : {sc['missed']}",
        f"      hallucinated : {sc['hallucinated']}",
        f"      wrong kind   : {sc['wrong_kind']}",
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
        f"FP={fp} (false alarm)  TN={tn} (valid board passed)  no verdict={no_verdict}",
    ])


def run_constraint_violation_judge():
    common.run_judge(
        "N-QUEENS CONSTRAINT VIOLATION", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[("Fill Level", "BREAKDOWN BY FILL LEVEL", [lv for lv, *_ in FILL_LEVELS]),
                          ("Expected Has Violation", "BREAKDOWN BY TRUE ANSWER (has violation?)",
                           ["True", "False"])],
        extra_report=_confusion)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_constraint_violation_judge()
