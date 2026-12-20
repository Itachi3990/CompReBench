"""N-Queens dead-end detection (forward-checking failure).

CSP view: one variable per row (R1 .. Rn) whose value is the column of that
row's queen; no two queens share a column or a diagonal. The DOMAIN of an empty
row is the set of columns not attacked by any queen on the board. A DEAD END
means at least one empty row has an empty domain (a "domain wipe-out"): forward
checking has already proved that the board cannot be completed.

The SLM answers True/False plus the list of rows with an empty domain, so the
judge recomputes the answer with n_queens.py and compares exactly.

QUESTION TYPES (see QUESTIONS)
    board : is the board shown a dead end, and which rows are wiped out?
    move  : a legal queen is now placed at (r, c); after this move, is the
            board a dead end, and which rows are wiped out?

VARIATIONS
    board size      n = 4 .. 12 (the dataset's instances)
    true answer     each instance gets one dead-end and one open item per
                    question type, so True and False are balanced
    category        wipeout             : some empty row has no column left
                    open_completable    : no wipe-out, and the board can still
                                          be completed to a full solution
                    open_unsolvable     : no wipe-out, but NO completion exists
                                          (a trap: the correct answer is still
                                          False, because the task asks about
                                          empty domains, not about solvability)
                    open items alternate between the last two whenever possible
    wiped rows      1 or 2+ rows wiped out (recorded, not targeted)
    fill level      share of rows holding a queen (recorded): sparse < 35%,
                    medium < 60%, dense otherwise
    encoding        grid and/or coordinates, see ENCODINGS

Every board shown is consistent: no two of its queens attack each other, so
the only question is about the empty rows. Items are built deterministically
from ITEM_SEED, from random consistent placements (not from the solution).
"""
import json
import sys
import os
import random
import re

import n_queens_common as common
from n_queens import NQueens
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
QUESTIONS = ["board", "move"]
ENCODINGS = ["grid"]                    # "grid" and/or "coordinates"
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified (question x answer, sizes interleaved)

# Item generation
ITEM_SEED = 42                          # item = random.Random(f"{ITEM_SEED}:{instance_id}:{question}:{dead}")
MIN_EMPTY_ROWS = 2                      # empty rows left on the board the question is about
GENERATION_TRIES = 4000                 # random placements tried per item

files = common.TaskFiles(LM_STUDIO_MODEL, "nq_dead_end")

# ============================================================================
# PROMPT
# ============================================================================

DEAD_END_PROMPT = """DO NOT USE THE INTERNET.
You are given an N-Queens puzzle on a {n}x{n} chessboard. Some queens are already placed.

N-QUEENS RULES:
- {n} queens must be placed on the board, exactly one queen in each row.
- No two queens may be in the same column.
- No two queens may be on the same diagonal. The squares in row r1, column c1 and in row r2, column c2 are on the same diagonal when the distance between the rows equals the distance between the columns, that is |r1 - r2| = |c1 - c2|.
- These rules apply to every pair of queens, even if another queen stands between them.
No two of the queens on the board below attack each other.

BOARD:
Rows are numbered 1 to {n} from top to bottom, and columns 1 to {n} from left to right.
{legend}
{board}

DEFINITIONS:
- The domain of an empty row is the list of columns where a queen could still go in that row: every column whose square in that row is NOT attacked by a queen on the board (not in the same column as a queen, and not on the same diagonal as a queen).
- The board is a DEAD END if at least one empty row has an empty domain, that is, every square of that row is attacked.

QUESTION:
{question}
Only look at the domains of the empty rows. Do not try to solve the puzzle: a board that is not a dead end might still be impossible to complete, and that does NOT make it a dead end here.

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
DEAD_END: True or False
EMPTY_DOMAIN_ROWS: a JSON list of the row numbers of the empty rows whose domain is empty, in ascending order. Write [] if there are none.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical board. DO NOT copy these values:
DEAD_END: True
EMPTY_DOMAIN_ROWS: [3, 5]
Do not write anything after the answer.
{closing}"""

QUESTION_TEXT = {
    "board": "Is this board a dead end? Which empty rows have an empty domain?",
    "move": "A queen is now placed in row {r}, column {c}. Row {r} was empty and this square is not attacked, "
            "so the move is legal. After this move, is the board a dead end? Which empty rows have an empty domain?",
}
LEGEND = {
    "grid": 'Each line below is one row, read from left to right (the first symbol is column 1). '
            '"Q" is a queen and "." is an empty square.',
    "coordinates": "Each line below gives the column of the queen in that row, or says that the row has no queen.",
}


def build_prompt(n: int, placement: dict, question: str, move=None, encoding: str = "grid") -> str:
    board = NQueens(n)
    text = QUESTION_TEXT[question].format(r=move[0], c=move[1]) if move else QUESTION_TEXT[question]
    return DEAD_END_PROMPT.format(explain=af.explain(af.queens_sentences(n)), closing=af.closing(af.queens_sentences(n)), n=n, legend=LEGEND[encoding],
                                  board=board.describe(placement, encoding), question=text)


# ============================================================================
# GROUND TRUTH
# ============================================================================

def final_placement(placement: dict, move=None) -> dict:
    p = dict(placement)
    if move:
        p[move[0]] = move[1]
    return p


def wiped_rows(n: int, placement: dict, move=None) -> list:
    """Empty rows with an empty domain (after the move, if any), ascending."""
    board = NQueens(n)
    p = final_placement(placement, move)
    return [r for r in board.rows if r not in p and not board.domain(r, p)]


def category_of(n: int, placement: dict, move=None) -> str:
    p = final_placement(placement, move)
    if wiped_rows(n, placement, move):
        return "wipeout"
    return "open_completable" if NQueens(n).solutions(p, limit=1) else "open_unsolvable"


def fill_level(n: int, queens: int) -> str:
    share = queens / n
    return "sparse" if share < 0.35 else "medium" if share < 0.60 else "dense"


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _random_consistent(board: NQueens, k: int, rng: random.Random):
    """k non-attacking queens placed one by one in random rows and random legal
    columns; None if the placement got stuck before k queens."""
    p = {}
    for _ in range(k):
        rows = [r for r in board.rows if r not in p and board.domain(r, p)]
        if not rows:
            return None
        r = rng.choice(rows)
        p[r] = rng.choice(board.domain(r, p))
    return dict(sorted(p.items()))


def make_item(q: NQueens, question: str, dead: bool, want: str) -> dict:
    """One item, deterministically.

    board: a random consistent placement with at least MIN_EMPTY_ROWS empty rows
           whose answer is ``dead``.
    move : a random consistent placement without a wipe-out, plus a legal move
           (a column from the row's domain), so that after the move at least
           MIN_EMPTY_ROWS rows are empty and the answer is ``dead``.
    For open items, ``want`` ("open_completable" / "open_unsolvable") is
    preferred; the first item of the wanted category is used, else the first
    open item found.
    """
    n, board = q.n, NQueens(q.n)
    rng = random.Random(f"{ITEM_SEED}:{q.instance_id}:{question}:{dead}")
    extra = 1 if question == "move" else 0
    k_hi = n - MIN_EMPTY_ROWS - extra
    k_lo = min(2, k_hi)
    fallback = None
    for _ in range(GENERATION_TRIES):
        p = _random_consistent(board, rng.randint(max(1, k_lo), max(1, k_hi)), rng)
        if p is None:
            continue
        move = None
        if question == "move":
            if wiped_rows(n, p):
                continue                       # the board before the move must be open
            rows = [r for r in board.rows if r not in p]
            r = rng.choice(rows)
            move = (r, rng.choice(board.domain(r, p)))
        if n - len(final_placement(p, move)) < MIN_EMPTY_ROWS:
            continue
        cat = category_of(n, p, move)
        if (cat == "wipeout") != dead:
            continue
        item = {"question": question, "n": n, "placement": p, "move": list(move) if move else None,
                "category": cat, "want": want}
        if dead or cat == want:
            return item
        fallback = fallback or item
    if fallback is None:
        raise RuntimeError(f"no {question} item (dead={dead}) for {q.instance_id}")
    return fallback


def make_items(q: NQueens, global_index: int) -> list:
    """Four items per instance: (board, dead), (board, open), (move, dead), (move, open).
    Open items alternate between wanting open_completable and open_unsolvable."""
    items = []
    for qi, question in enumerate(QUESTIONS):
        for dead in (True, False):
            want = "wipeout" if dead else ["open_completable", "open_unsolvable"][(global_index + qi) % 2]
            items.append(make_item(q, question, dead, want))
    return items


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def _placement(combo: dict) -> dict:
    return {int(r): c for r, c in combo["placement"].items()}


def make_combinations() -> list:
    order = list(common.all_instances())
    items = []
    for q in common.select_instances(SIZES, NUMBER_OF_INSTANCES_PER_SIZE):
        for i, it in enumerate(make_items(q, order.index(q.instance_id)), 1):
            items.append({"instance_id": q.instance_id, "tier": q.meta["tier"], "item_number": i,
                          **it, "placement": {str(r): c for r, c in it["placement"].items()},
                          "expected_dead": it["category"] == "wipeout"})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, q: NQueens) -> dict:
    p, move = _placement(combo), combo["move"]
    wiped = wiped_rows(q.n, p, move)
    return {
        "Question": combo["question"],
        "Placement": common.placement_to_json(p),
        "Move": json.dumps(move),
        "Queens": len(final_placement(p, move)),
        "Fill Level": fill_level(q.n, len(final_placement(p, move))),
        "Category": combo["category"],
        "Expected Dead End": bool(wiped),
        "Expected Empty Rows": json.dumps(wiped),
        "Wiped Rows": "0" if not wiped else "1" if len(wiped) == 1 else "2+",
    }


def run_slm_inference():
    common.run_inference(
        "N-QUEENS DEAD-END DETECTION TESTER", files, make_combinations,
        lambda c, q: build_prompt(q.n, _placement(c), c["question"], c["move"], c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['question']}, {c['n']}x{c['n']}, {c['category']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED,
        stratum_of=lambda c: (c["question"], c["expected_dead"]),
        substratum_of=lambda c: c["n"])


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

VERDICT_RE = re.compile(r"DEAD[_ -]?END\b\W{0,6}?[:=]\W{0,6}?(true|false|yes|no)\b", re.IGNORECASE)
ROWS_LABEL_RE = re.compile(r"EMPTY[_ ]DOMAIN[_ ]ROWS?\b\W{0,6}?[:=]", re.IGNORECASE)


def parse_response(response: str, n: int) -> dict:
    """Verdict = the last "DEAD_END: True/False" (yes/no, any case, markdown).
    Rows = the numbers after the last "EMPTY_DOMAIN_ROWS:" label (up to a later
    verdict line), so JSON syntax, "row 3" or "R3" do not matter; numbers off
    the board are dropped. A missing list with verdict False means []."""
    text = common.strip_reasoning(str(response))
    out = {"verdict": None, "rows": None, "verdict_label": False, "rows_label": False}
    v = list(VERDICT_RE.finditer(text))
    if v:
        out["verdict_label"] = True
        out["verdict"] = v[-1].group(1).lower() in ("true", "yes")
    labels = list(ROWS_LABEL_RE.finditer(text))
    if labels:
        out["rows_label"] = True
        region = text[labels[-1].end():]
        later = VERDICT_RE.search(region)
        if later:
            region = region[:later.start()]
        out["rows"] = {int(x) for x in re.findall(r"\d+", region) if 1 <= int(x) <= n}
    elif out["verdict"] is False:
        out["rows"] = set()
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → verdict        : DEAD_END matches whether some empty row has an empty domain
#  50 pts → identification : F1 between the listed and the true wiped-out rows
#                            (both empty = full credit)
#  not scored → format check         : 5 for the DEAD_END line, 5 for the EMPTY_DOMAIN_ROWS line

def score_response(response: str, n: int, placement: dict, move=None) -> dict:
    truth = set(wiped_rows(n, placement, move))
    p = parse_response(response, n)
    pred = p["rows"]
    verdict_ok = p["verdict"] is not None and p["verdict"] == bool(truth)
    tp = len(truth & pred) if pred is not None else 0
    prec, rec, f1 = common.f1_counts(tp, len(pred) if pred is not None else 0, len(truth))
    if pred is None:
        f1 = 0.0
    res = {
        "parsed": p["verdict"] is not None or pred is not None,
        "verdict": p["verdict"], "expected_verdict": bool(truth), "verdict_correct": verdict_ok,
        "predicted": sorted(pred) if pred is not None else None, "expected": sorted(truth),
        "missed": sorted(truth - (pred or set())), "hallucinated": sorted((pred or set()) - truth),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "verdict_score": 50.0 if verdict_ok else 0.0,
        "identification_score": round(50 * f1, 2),
        "format_score": 5.0 * p["verdict_label"] + 5.0 * p["rows_label"],
    }
    res["total_score"] = round(res["verdict_score"] + res["identification_score"], 2)
    return res


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Verdict Score (50)", "Identification Score (50)", "Format Check (0-10, not scored)",
    "LLM Dead End", "Verdict Correct", "LLM Empty Rows", "Missed Rows", "Hallucinated Rows",
    "Parsed", "Judge Note",
]
METRICS = [("Verdict Acc", "Verdict Correct", "bool"), ("Avg Ident", "Identification Score (50)", "mean")]


def score_row(row: dict, q: NQueens):
    p = common.placement_from_json(row["Placement"])
    move = json.loads(row["Move"]) if row.get("Move") else None
    sc = score_response(row["Raw Response"], q.n, p, move)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Empty Rows") and json.loads(row["Expected Empty Rows"]) != sc["expected"]:
        note += " | WARNING: logged Expected Empty Rows differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"],
        "Verdict Score (50)": sc["verdict_score"],
        "Identification Score (50)": sc["identification_score"],
        "Format Check (0-10, not scored)": sc["format_score"],
        "LLM Dead End": sc["verdict"],
        "Verdict Correct": sc["verdict_correct"],
        "LLM Empty Rows": json.dumps(sc["predicted"]) if sc["predicted"] is not None else "",
        "Missed Rows": json.dumps(sc["missed"]),
        "Hallucinated Rows": json.dumps(sc["hallucinated"]),
        "Parsed": sc["parsed"],
        "Judge Note": note,
    }
    board = NQueens(q.n)
    after = final_placement(p, move)
    detail = "\n".join([
        f"{row['Question']} | {row['Category']} | move={move}",
        board.grid_description(p),
        "  domains after: " + json.dumps({k: v for k, v in board.domains(after).items()
                                          if int(k[1:]) not in after}),
        f"  Verdict        (50): {sc['verdict_score']:.2f}  [LLM={sc['verdict']}  expected={sc['expected_verdict']}]",
        f"  Identification (50): {sc['identification_score']:.2f}  [P={sc['precision']:.3f} R={sc['recall']:.3f}]",
        f"      expected     : {sc['expected']}",
        f"      LLM          : {sc['predicted']}",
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
    fell = sum(r["LLM Dead End"] == "True" for r in trap)
    return "\n".join([
        f"Verdict accuracy  : {tp + tn}/{n}  ({100 * (tp + tn) / n:.1f}%)",
        f"Verdict confusion : TP={tp} (dead end caught)  FN={fn} (dead end missed)  "
        f"FP={fp} (false alarm)  TN={tn} (open board passed)  "
        f"no verdict={sum(r['LLM Dead End'] == '' for r in judged)}",
        f"Unsolvable trap   : {fell}/{len(trap)} open-but-unsolvable boards wrongly called a dead end",
    ])


def run_dead_end_judge():
    common.run_judge(
        "N-QUEENS DEAD-END DETECTION", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE (board = current board, move = after a move)", QUESTIONS),
            ("Category", "BREAKDOWN BY CATEGORY", ["wipeout", "open_completable", "open_unsolvable"]),
            ("Expected Dead End", "BREAKDOWN BY TRUE ANSWER (dead end?)", ["True", "False"]),
            ("Wiped Rows", "BREAKDOWN BY NUMBER OF WIPED-OUT ROWS", ["0", "1", "2+"]),
            ("Fill Level", "BREAKDOWN BY FILL LEVEL", ["sparse", "medium", "dense"]),
        ],
        extra_report=_confusion)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_dead_end_judge()
