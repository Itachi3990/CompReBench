"""N-Queens attack counting: does the SLM understand how queens attack?

Every answer is a number or a list of numbers, so the judge recomputes it with
n_queens.py and compares exactly, with no LLM involved.

QUESTION TYPES (one item of each type per dataset instance, see QUESTIONS)
    queen_attackers   How many other queens attack the queen at (r, c)? List them.
    square_attackers  How many queens attack the empty square (r, c)? List them.
    queen_reach       How many empty squares does the queen at (r, c) attack? List them.
    safe_squares      How many empty squares are attacked by no queen? List them.
    attacking_pairs   How many pairs of queens attack each other? List them.
                      (the "h" heuristic of local search for N-Queens)
    conflict_profile  With the queen of row r lifted off, how many queens would
                      attack each square of row r, and which column has the
                      fewest (the min-conflicts heuristic)?

VARIATIONS (assigned in a balanced cycle over the instances)
    board size   n = 4 .. 12 (the dataset's instances)
    density      sparse (25-45% of n queens), medium (55-80%), dense (90-100%
                 of n on one-per-row boards, 120-160% of n on free boards)
    board type   one_per_row (at most one queen per row, as in the CSP) or
                 free (queens anywhere, so rows can clash too)
    attack rule  csp   : nothing blocks an attack (the N-Queens CSP view)
                 chess : the first queen in the way blocks the attack
    blocking     for about half of the items the board is chosen so that the
                 two rules give DIFFERENT answers (recorded as Blocking
                 Relevant), which shows whether the model follows the stated
                 rule or its chess intuition. (For safe_squares the rules can
                 never differ: if a queen's attack on an empty square is
                 blocked, the blocking queen is nearer on the same line and
                 attacks that square itself.)
    encoding     grid ("ROW 2: . Q . .") and/or coordinates, see ENCODINGS

Boards are random (they do not come from the instance's solution) and are
built deterministically from ITEM_SEED.
"""
import json
import sys
import os
import math
import random
import re

import n_queens_common as common
from n_queens import (NQueens, attacked_empty_squares, attackers_of, attacking_pairs,
                      conflict_profile, describe_squares, safe_empty_squares)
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
QUESTIONS = ["queen_attackers", "square_attackers", "queen_reach",
             "safe_squares", "attacking_pairs", "conflict_profile"]
ENCODINGS = ["grid"]                    # "grid" and/or "coordinates"
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by question type

# Item generation
ITEM_SEED = 42                          # item = random.Random(f"{ITEM_SEED}:{instance_id}:{question}")
DENSITIES = ["sparse", "medium", "dense"]
BOARD_TYPES = ["one_per_row", "free"]
RULES = ["csp", "chess"]
QUEEN_SHARE = {                         # queens as a share of n
    "one_per_row": {"sparse": (0.25, 0.45), "medium": (0.55, 0.80), "dense": (0.90, 1.00)},
    "free":        {"sparse": (0.25, 0.45), "medium": (0.55, 0.80), "dense": (1.20, 1.60)},
}
BOARD_CANDIDATES = 120                  # random boards tried per item to meet the preferences

files = common.TaskFiles(LM_STUDIO_MODEL, "nq_attack_counting")

# ============================================================================
# PROMPT
# ============================================================================

ATTACK_PROMPT = """DO NOT USE THE INTERNET.
You are given a {n}x{n} chessboard with {k} queens on it.{board_note}

HOW QUEENS ATTACK:
- A queen attacks along its row, its column and both of its diagonals.
- Two squares (r1, c1) and (r2, c2) are on the same diagonal when the distance between the rows equals the distance between the columns, that is |r1 - r2| = |c1 - c2|.
{rule_text}

BOARD:
Rows are numbered 1 to {n} from top to bottom, and columns 1 to {n} from left to right. A square is written as (row, column).
{legend}
{board}

QUESTION:
{question}

OUTPUT FORMAT:
{explain}{output}
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical board. DO NOT copy these values:
{example}
Do not write anything after the answer.
{closing}"""

RULE_TEXT = {
    "csp": "- In this puzzle NOTHING blocks an attack: a queen attacks every square on these lines, "
           "even if another queen stands in between.",
    "chess": "- As in chess, an attack is BLOCKED by the first queen in the way: that queen is attacked, "
             "but the squares behind it (and any queen behind it) are not.",
}
BOARD_NOTE = {"one_per_row": " Each row holds at most one queen.",
              "free": " A row may hold more than one queen."}
LEGEND = {
    "grid": 'Each line below is one row, read from left to right (the first symbol is column 1). '
            '"Q" is a queen and "." is an empty square.',
    "coordinates": "Each line below lists the columns of the queens in that row.",
}
SQUARE_LIST = 'a JSON list of squares, each written as [row, column], in any order. Write [] if there are none.'


def question_text(item: dict) -> tuple:
    """(question, output format, example) for an item."""
    q, t, n = item["question"], item["target"], item["n"]
    if q == "queen_attackers":
        return (f"How many other queens attack the queen at ({t[0]}, {t[1]})? List them.",
                f"The answer is exactly two lines:\nCOUNT: the number of queens that attack the queen at ({t[0]}, {t[1]})\n"
                f"ATTACKERS: {SQUARE_LIST}",
                "COUNT: 2\nATTACKERS: [[1, 4], [6, 2]]")
    if q == "square_attackers":
        return (f"The square ({t[0]}, {t[1]}) is empty. How many queens attack this square? List them.",
                f"The answer is exactly two lines:\nCOUNT: the number of queens that attack the square ({t[0]}, {t[1]})\n"
                f"ATTACKERS: {SQUARE_LIST}",
                "COUNT: 2\nATTACKERS: [[1, 4], [6, 2]]")
    if q == "queen_reach":
        return (f"How many EMPTY squares does the queen at ({t[0]}, {t[1]}) attack? List them. "
                f"Squares holding a queen do not count.",
                f"The answer is exactly two lines:\nCOUNT: the number of empty squares attacked by the queen at ({t[0]}, {t[1]})\n"
                f"SQUARES: {SQUARE_LIST}",
                "COUNT: 3\nSQUARES: [[1, 1], [2, 2], [2, 4]]")
    if q == "safe_squares":
        return ("How many EMPTY squares are attacked by no queen at all? List them. "
                "Squares holding a queen do not count.",
                f"The answer is exactly two lines:\nCOUNT: the number of empty squares that no queen attacks\n"
                f"SQUARES: {SQUARE_LIST}",
                "COUNT: 3\nSQUARES: [[1, 1], [2, 2], [2, 4]]")
    if q == "attacking_pairs":
        return ("How many pairs of queens attack each other? Count every pair once "
                "(queen A attacking queen B and queen B attacking queen A is one pair). List the pairs.",
                "The answer is exactly two lines:\nCOUNT: the number of attacking pairs\n"
                "PAIRS: a JSON list of pairs, each written as [[row, column], [row, column]] for the two queens, "
                "in any order. Write [] if there are none.",
                "COUNT: 2\nPAIRS: [[[1, 2], [3, 4]], [[2, 5], [6, 5]]]")
    if q == "conflict_profile":
        return (f"Imagine the queen in row {t} is lifted off the board. For each column c from 1 to {n}, count how "
                f"many of the remaining queens would attack a queen placed at ({t}, c). Then name the column with "
                f"the smallest count; if several columns share the smallest count, name the smallest column number.",
                f"The answer is exactly two lines:\nCONFLICTS: a JSON list of {n} counts, the first for column 1 and the "
                f"last for column {n}\nMIN_CONFLICT_COLUMN: the column with the smallest count",
                "CONFLICTS: [2, 0, 1, 3]\nMIN_CONFLICT_COLUMN: 2")
    raise ValueError(q)


def build_prompt(item: dict, encoding: str = "grid") -> str:
    question, output, example = question_text(item)
    return ATTACK_PROMPT.format(explain=af.explain(af.queens_sentences(item["n"])), closing=af.closing(af.queens_sentences(item["n"])),
        n=item["n"], k=len(item["queens"]), board_note=BOARD_NOTE[item["board_type"]],
        rule_text=RULE_TEXT[item["rule"]], legend=LEGEND[encoding],
        board=describe_squares(item["n"], [tuple(q) for q in item["queens"]], encoding),
        question=question, output=output, example=example)


# ============================================================================
# GROUND TRUTH
# ============================================================================

def expected_answer(item: dict, rule: str = None) -> dict:
    """The correct answer: {"count", "list"} or, for conflict_profile, {"profile", "min_col"}.
    ``rule`` overrides the item's rule (used to see whether blocking matters)."""
    rule = rule or item["rule"]
    n, q, t = item["n"], [tuple(x) for x in item["queens"]], item["target"]
    question = item["question"]
    if question == "conflict_profile":
        prof = conflict_profile(q, n, t, rule)
        return {"profile": prof, "min_col": prof.index(min(prof)) + 1}
    if question in ("queen_attackers", "square_attackers"):
        lst = attackers_of(tuple(t), q, rule)
    elif question == "queen_reach":
        lst = attacked_empty_squares(tuple(t), q, n, rule)
    elif question == "safe_squares":
        lst = safe_empty_squares(q, n, rule)
    elif question == "attacking_pairs":
        lst = attacking_pairs(q, rule)
    else:
        raise ValueError(question)
    lst = [list(map(list, p)) if question == "attacking_pairs" else list(p) for p in lst]
    return {"count": len(lst), "list": lst}


def _answer_key(ans: dict):
    return json.dumps(ans, sort_keys=True)


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _random_board(n: int, board_type: str, density: str, rng: random.Random) -> list:
    lo, hi = QUEEN_SHARE[board_type][density]
    cap = n if board_type == "one_per_row" else n * n // 2
    a, b = max(2, math.ceil(lo * n)), max(2, math.floor(hi * n))
    k = min(cap, rng.randint(min(a, b), max(a, b)))
    if board_type == "one_per_row":
        return sorted((r, rng.randint(1, n)) for r in rng.sample(range(1, n + 1), k))
    squares = [(r, c) for r in range(1, n + 1) for c in range(1, n + 1)]
    return sorted(rng.sample(squares, k))


def _pick_target(question: str, n: int, queens: list, rng: random.Random):
    qs = set(queens)
    if question in ("queen_attackers", "queen_reach"):
        return list(rng.choice(queens))
    if question == "square_attackers":
        empty = [(r, c) for r in range(1, n + 1) for c in range(1, n + 1) if (r, c) not in qs]
        return list(rng.choice(empty))
    if question == "conflict_profile":
        return rng.choice(sorted({r for r, _ in queens}))
    return None


def _nontrivial(item: dict, ans: dict) -> bool:
    if item["question"] == "conflict_profile":
        return len(set(ans["profile"])) > 1            # not all columns equally attacked
    return ans["count"] > 0


def make_item(q: NQueens, question: str, global_index: int, type_index: int) -> dict:
    """One item for (instance, question type), deterministically.

    The density, board type, rule and blocking preference cycle over the
    instances (offset by the question type) so every combination appears about
    equally often. Up to BOARD_CANDIDATES random boards are tried; the first one
    that matches the blocking preference and has a non-trivial answer (count > 0,
    or a conflict profile that is not flat) is used, falling back to the best
    match found.
    """
    i, t = global_index, type_index
    density = DENSITIES[(i + t) % len(DENSITIES)]
    rule = RULES[(i // 3 + t) % len(RULES)]
    board_type = "one_per_row" if question == "conflict_profile" else \
        BOARD_TYPES[(i // 6 + t) % len(BOARD_TYPES)]
    want_blocking = (i // 2 + t) % 2 == 0
    rng = random.Random(f"{ITEM_SEED}:{q.instance_id}:{question}")

    best, best_rank = None, None
    for _ in range(BOARD_CANDIDATES):
        queens = _random_board(q.n, board_type, density, rng)
        if question == "queen_attackers" and len(queens) < 2:
            continue
        item = {"question": question, "n": q.n, "density": density, "board_type": board_type,
                "rule": rule, "queens": [list(x) for x in queens],
                "target": _pick_target(question, q.n, queens, rng)}
        ans = expected_answer(item)
        other = expected_answer(item, "chess" if rule == "csp" else "csp")
        relevant = _answer_key(ans) != _answer_key(other)
        rank = (relevant == want_blocking, _nontrivial(item, ans))
        if best_rank is None or rank > best_rank:
            best, best_rank = {**item, "want_blocking": want_blocking, "blocking_relevant": relevant}, rank
        if rank == (True, True):
            break
    return best


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    order = list(common.all_instances())               # global index: stable for any selection
    items = []
    for q in common.select_instances(SIZES, NUMBER_OF_INSTANCES_PER_SIZE):
        for t, question in enumerate(QUESTIONS):
            item = make_item(q, question, order.index(q.instance_id), QUESTIONS.index(question))
            items.append({"instance_id": q.instance_id, "tier": q.meta["tier"],
                          "item_number": t + 1, **item})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, q: NQueens) -> dict:
    return {
        "Question": combo["question"],
        "Density": combo["density"],
        "Board Type": combo["board_type"],
        "Attack Rule": combo["rule"],
        "Queens Count": len(combo["queens"]),
        "Queens": json.dumps(combo["queens"]),
        "Target": json.dumps(combo["target"]),
        "Blocking Relevant": combo["blocking_relevant"],
        "Expected Answer": json.dumps(expected_answer(combo)),
    }


def run_slm_inference():
    common.run_inference(
        "N-QUEENS ATTACK COUNTING TESTER", files, make_combinations,
        lambda c, q: build_prompt(c, c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['question']}, {c['n']}x{c['n']}, {c['density']}, {c['board_type']}, rule={c['rule']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED,
        stratum_of=lambda c: c["question"],
        substratum_of=lambda c: (c["density"], c["rule"]))


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

COUNT_RE = re.compile(r"\bCOUNT\b\W{0,6}?[:=]\W{0,6}?(\d+)", re.IGNORECASE)
LIST_LABEL_RE = {
    "ATTACKERS": re.compile(r"\bATTACKERS\b\W{0,6}?[:=]", re.IGNORECASE),
    "SQUARES": re.compile(r"\b(?:EMPTY[_ ])?SQUARES\b\W{0,6}?[:=]", re.IGNORECASE),
    "PAIRS": re.compile(r"\bPAIRS\b\W{0,6}?[:=]", re.IGNORECASE),
    "CONFLICTS": re.compile(r"(?<![A-Z_])CONFLICTS\b\W{0,6}?[:=]", re.IGNORECASE),
}
MIN_COL_RE = re.compile(r"\bMIN[_ ]?CONFLICTS?[_ ]?COLUMN\b\W{0,6}?[:=]\W{0,6}?(\d+)", re.IGNORECASE)
ANY_LABEL_RE = re.compile(r"\b(?:COUNT|ATTACKERS|(?:EMPTY[_ ])?SQUARES|PAIRS|CONFLICTS|"
                          r"MIN[_ ]?CONFLICTS?[_ ]?COLUMN)\b\W{0,6}?[:=]", re.IGNORECASE)
LIST_LABEL = {"queen_attackers": "ATTACKERS", "square_attackers": "ATTACKERS", "queen_reach": "SQUARES",
              "safe_squares": "SQUARES", "attacking_pairs": "PAIRS", "conflict_profile": "CONFLICTS"}


def _list_region(text: str, label: str):
    """Text after the last ``label`` up to the next answer label (or the end), or None."""
    found = list(LIST_LABEL_RE[label].finditer(text))
    if not found:
        return None
    region = text[found[-1].end():]
    nxt = ANY_LABEL_RE.search(region)
    return region[:nxt.start()] if nxt else region


def parse_response(response: str, question: str, n: int) -> dict:
    """Extract the answer, tolerating formatting slips.

    Labels are matched in any case, with markdown or spaces around them. A list
    is read as the numbers after its label (up to the next label), grouped into
    squares of 2 numbers or pairs of 4, so JSON syntax, tuples, "(2, 3)" or
    "R2C3" do not matter; an incomplete last group (a cut-off answer) is
    dropped, squares off the board are dropped, repeats count once.

    Returns a dict with count, list (set of squares / pairs), profile (list),
    min_col, and which labels were found.
    """
    text = common.strip_reasoning(str(response))
    out = {"count": None, "list": None, "profile": None, "min_col": None,
           "count_label": False, "list_label": False, "min_label": False, "list_clean": True}
    label = LIST_LABEL[question]
    region = _list_region(text, label)
    if region is not None:
        out["list_label"] = True
        if question == "conflict_profile":
            br = region.find("[")
            if br >= 0 and "]" in region[br:]:
                region = region[br:region.index("]", br) + 1]
            out["profile"] = [int(x) for x in re.findall(r"\d+", region)]
        else:
            nums = [int(x) for x in re.findall(r"\d+", region)]
            size = 4 if question == "attacking_pairs" else 2
            groups = [tuple(nums[i:i + size]) for i in range(0, len(nums) - size + 1, size)]
            items = set()
            for g in groups:
                if not all(1 <= x <= n for x in g):
                    out["list_clean"] = False
                    continue
                if size == 4:
                    a, b = (g[0], g[1]), (g[2], g[3])
                    if a == b:
                        continue
                    key = tuple(sorted((a, b)))
                else:
                    key = g
                if key in items:
                    out["list_clean"] = False
                items.add(key)
            out["list"] = items
    if question == "conflict_profile":
        m = list(MIN_COL_RE.finditer(text))
        if m:
            out["min_label"] = True
            out["min_col"] = int(m[-1].group(1))
    else:
        m = list(COUNT_RE.finditer(text))
        if m:
            out["count_label"] = True
            out["count"] = int(m[-1].group(1))
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
# Count questions (queen_attackers, square_attackers, queen_reach, safe_squares, attacking_pairs):
#   60 pts → COUNT is exactly right
#   40 pts → F1 between the listed and the true squares / pairs (both empty = full credit)
#   not scored → format check: 5 for the COUNT line, 5 for the list line
# conflict_profile:
#   60 pts → share of the n column counts that are right (position by position)
#   40 pts → MIN_CONFLICT_COLUMN is exactly right
#   not scored → format check: 5 for the CONFLICTS line (with exactly n numbers), 5 for MIN_CONFLICT_COLUMN

def score_response(response: str, item: dict) -> dict:
    question, n = item["question"], item["n"]
    truth = expected_answer(item)
    p = parse_response(response, question, n)
    res = {"parsed": any(p[k] is not None for k in ("count", "list", "profile", "min_col")),
           "expected": truth}
    if question == "conflict_profile":
        prof = p["profile"] or []
        right = sum(1 for i, v in enumerate(truth["profile"]) if i < len(prof) and prof[i] == v)
        res.update(
            predicted={"profile": p["profile"], "min_col": p["min_col"]},
            primary_correct=p["min_col"] == truth["min_col"],
            list_exact=prof == truth["profile"],
            main_score=round(60 * right / n, 2),
            list_score=40.0 if p["min_col"] == truth["min_col"] else 0.0,
            format_score=5.0 * (p["list_label"] and len(prof) == n) + 5.0 * p["min_label"],
            detail=f"{right}/{n} column counts right",
            self_consistent=bool(prof) and p["min_col"] == prof.index(min(prof)) + 1,
        )
    else:
        tset = {tuple(map(tuple, x)) if question == "attacking_pairs" else tuple(x) for x in truth["list"]}
        pset = p["list"]
        tp = len(tset & pset) if pset is not None else 0
        prec, rec, f1 = common.f1_counts(tp, len(pset) if pset is not None else 0, len(tset))
        if pset is None:
            f1 = 0.0
        res.update(
            predicted={"count": p["count"],
                       "list": sorted(pset) if pset is not None else None},
            primary_correct=p["count"] == truth["count"],
            list_exact=pset == tset,
            main_score=60.0 if p["count"] == truth["count"] else 0.0,
            list_score=round(40 * f1, 2),
            format_score=5.0 * p["count_label"] + 5.0 * (p["list_label"] and p["list_clean"]),
            detail=f"list P={prec:.3f} R={rec:.3f}; missed={sorted(tset - (pset or set()))}; "
                   f"extra={sorted((pset or set()) - tset)}",
            self_consistent=pset is not None and p["count"] == len(pset),
        )
    res["total_score"] = round(res["main_score"] + res["list_score"], 2)
    return res


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Main Score (60)", "Secondary Score (40)", "Format Check (0-10, not scored)",
    "LLM Answer", "Primary Correct", "List Exact", "Self Consistent", "Parsed", "Judge Note",
]
METRICS = [("Count/Min OK", "Primary Correct", "bool"), ("List Exact", "List Exact", "bool"),
           ("Avg Main", "Main Score (60)", "mean")]


def _item_from_row(row: dict) -> dict:
    return {"question": row["Question"], "n": int(row["N"]), "density": row["Density"],
            "board_type": row["Board Type"], "rule": row["Attack Rule"],
            "queens": json.loads(row["Queens"]), "target": json.loads(row["Target"])}


def score_row(row: dict, q: NQueens):
    item = _item_from_row(row)
    sc = score_response(row["Raw Response"], item)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Answer") and json.loads(row["Expected Answer"]) != sc["expected"]:
        note += " | WARNING: logged Expected Answer differs from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"],
        "Main Score (60)": sc["main_score"],
        "Secondary Score (40)": sc["list_score"],
        "Format Check (0-10, not scored)": sc["format_score"],
        "LLM Answer": json.dumps(sc["predicted"]),
        "Primary Correct": sc["primary_correct"],
        "List Exact": sc["list_exact"],
        "Self Consistent": sc["self_consistent"],
        "Parsed": sc["parsed"],
        "Judge Note": note,
    }
    question, _, _ = question_text(item)
    detail = "\n".join([
        f"{item['question']} | {item['density']} | {item['board_type']} | rule={item['rule']} | "
        f"blocking relevant={row.get('Blocking Relevant')}",
        describe_squares(item["n"], [tuple(x) for x in item["queens"]], "grid"),
        f"QUESTION: {question}",
        f"  expected : {sc['expected']}",
        f"  LLM      : {sc['predicted']}",
        f"  Main (60): {sc['main_score']:.2f}   Secondary (40): {sc['list_score']:.2f}   "
        f"Format check (0-10, not scored): {sc['format_score']:.2f}",
        f"  {sc['detail']}   self-consistent={sc['self_consistent']}",
    ])
    return updates, detail


def _consistency(judged: list) -> str:
    n = len(judged)
    sc = sum(r["Self Consistent"] == "True" for r in judged)
    return (f"Self-consistent   : {sc}/{n}  (the COUNT equals the length of the model's own list, "
            f"or the MIN column matches its own CONFLICTS list)")


def run_attack_counting_judge():
    common.run_judge(
        "N-QUEENS ATTACK COUNTING", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE", QUESTIONS),
            ("Density", "BREAKDOWN BY DENSITY", DENSITIES),
            ("Board Type", "BREAKDOWN BY BOARD TYPE", BOARD_TYPES),
            ("Attack Rule", "BREAKDOWN BY ATTACK RULE (csp = nothing blocks, chess = first queen blocks)", RULES),
            ("Blocking Relevant", "BREAKDOWN BY BLOCKING RELEVANCE (True = the two rules give different answers)",
             ["True", "False"]),
        ],
        extra_report=_consistency)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_attack_counting_judge()
