"""N-Queens DOMAIN RESTORATION: the reverse of domain reduction (backtracking).

CSP view: one variable per row (R1 .. Rn) whose value is the column of that
row's queen; constraints: no two queens share a column or a diagonal.

When a backtracking search undoes an assignment, the queen leaves the board and
the columns it attacked in the other rows may come back. The SLM sees a board
with some queens and is told that the queen of row r is REMOVED. It must write:
    OLD_DOMAINS     the domain of every EMPTY row (other than r) before the removal
    NEW_DOMAINS     the domain of the same rows after the removal
    CLEARED_DOMAIN  the domain of row r itself after the removal
Why every empty row and not only "the queens it attacked": on a legal board no
queen attacks another queen, and rows with a queen have no domain to restore.
The removed queen attacks its column in EVERY other row (plus up to two diagonal
squares), so every empty row shares a constraint with it and may change; this
is the N-Queens counterpart of "the empty peers" of a Sudoku cell.
A column comes back to a row only if no OTHER placed queen still attacks that
square. Rows where nothing comes back are the real test: a model that simply
"adds the freed squares back" gets them wrong.

ITEMS: ITEMS_PER_INSTANCE per instance. The board is the instance's initial
queens plus further queens of its solution (FILL_SHARE of the rows in total,
leaving at least 2 empty rows); the removed queen is one of the added ones (an
initial queen is never removed). Balanced by cycling over the items:
    variant   some_blocked (at least one empty row gets no column back) /
              none_blocked (every empty row gets at least one column back)
    position  the removed row: top / middle / bottom third of the board
Every item restores at least one column. Items are built deterministically from
ITEM_SEED. The format example gets random values per item.

SCORING (100, deterministic, see domain_restoration_core.py): scope 15, old
domains 25, new domains 25, cleared row 15, restored (row, column) pairs F1 20.
Output format is reported ("Format Check") but not scored.
"""
import json
import os
import random
import re
import sys

import n_queens_common as common
from n_queens import NQueens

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

# Instance selection (deterministic: instances are taken in file order)
SIZES = list(range(4, 13))              # board sizes to test (dataset has n = 4 .. 12)
NUMBER_OF_INSTANCES_PER_SIZE = None     # None = all 8 instances of each size; else the first N
ENCODINGS = ["grid"]                    # "grid" ("ROW 2: . . Q .") and/or "coordinates" ("ROW 2: queen in column 3")
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by board size

# Item generation
ITEMS_PER_INSTANCE = 2
ITEM_SEED = 42                          # item j uses random.Random(f"{ITEM_SEED}:{instance_id}:{j}")
FILL_SHARE = (0.35, 0.75)               # share of the rows holding a queen before the removal
MIN_EMPTY_ROWS = 2                      # empty rows before the removal
POSITIONS = ["top", "middle", "bottom"]
GENERATION_TRIES = 200

files = common.TaskFiles(LM_STUDIO_MODEL, "nq_domain_restoration")

# ============================================================================
# PROMPT
# ============================================================================

RESTORATION_PROMPT = """DO NOT USE THE INTERNET.
You are given an N-Queens puzzle on a {n}x{n} chessboard with some queens placed. A search that places the queens step by step now takes back one of its steps: one queen is REMOVED from the board.

N-QUEENS RULES:
- {n} queens must be placed on the board, exactly one queen in each row.
- No two queens may be in the same column.
- No two queens may be on the same diagonal. The squares in row r1, column c1 and in row r2, column c2 are on the same diagonal when the distance between the rows equals the distance between the columns, that is |r1 - r2| = |c1 - c2|.
- These rules apply to every pair of queens, even if another queen stands between them.

BOARD (before the removal):
Rows are numbered 1 to {n} from top to bottom, and columns 1 to {n} from left to right.
{board_legend}
{board}

REMOVAL:
The queen in row {row}, column {col} is removed. After the removal, row {row} has no queen and every other queen stays where it is.

DEFINITIONS:
- The domain of a row without a queen is the list of columns from 1 to {n} whose square in that row is NOT attacked by any placed queen (no placed queen in the same column or on the same diagonal).
- Row r is written as the key Rr, for example R2 for row 2.

YOUR TASK:
1. Find every row WITHOUT a queen on the board above, other than row {row}. The removed queen attacked a square in each of them (its column runs through every row), so only their domains can change.
2. For each of them, write its domain BEFORE the removal and its domain AFTER the removal.
3. Write the domain of row {row} itself AFTER the removal.
Do not make any other deductions and do not try to solve the puzzle.

OUTPUT FORMAT:
{explain}The answer is exactly three lines:
OLD_DOMAINS: a JSON object with one key per row from step 1, in row order; each value is the JSON list of its columns BEFORE the removal, ascending ([] if no column is free)
NEW_DOMAINS: a JSON object with the same keys; each value is the JSON list of its columns AFTER the removal, ascending
CLEARED_DOMAIN: the JSON list of the columns row {row} can take after the removal, ascending
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical board. DO NOT copy these values:
{example}
Do not write anything after the answer.
{closing}"""

BOARD_LEGEND = {
    "grid": 'Each line below is one row, read from left to right (the first symbol is column 1). '
            '"Q" is a queen and "." is an empty square.',
    "coordinates": "Each line below gives the column of the queen in that row, or says that the row has no queen yet.",
}


def build_prompt(q: NQueens, placement: dict, row: int, encoding: str = "grid",
                 example: str = None) -> str:
    """Prompt describing the board before the removal and the removal (never the solution)."""
    return RESTORATION_PROMPT.format(explain=af.explain(af.queens_sentences(q.n)), closing=af.closing(af.queens_sentences(q.n)),
        n=q.n, board_legend=BOARD_LEGEND[encoding], board=q.describe(placement, encoding),
        row=row, col=placement[row],
        example=example or 'OLD_DOMAINS: {"R2": [4], "R5": []}\n'
                           'NEW_DOMAINS: {"R2": [1, 4], "R5": [3]}\nCLEARED_DOMAIN: [1, 3]')


# ============================================================================
# GROUND TRUTH
# ============================================================================

def _name(r: int) -> str:
    return f"R{r}"


def expected(q: NQueens, placement: dict, row: int) -> dict:
    """Truth for removing the queen of ``row`` (see core.make_truth)."""
    after = {r: c for r, c in placement.items() if r != row}
    scope = [r for r in q.rows if r not in placement]
    return core.make_truth(_name(row), [_name(r) for r in scope],
                           {_name(r): q.domain(r, placement) for r in scope},
                           {_name(r): q.domain(r, after) for r in scope}, q.domain(row, after))


def position_of(q: NQueens, row: int) -> str:
    return POSITIONS[min(2, 3 * (row - 1) // q.n)]


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _example(q: NQueens, truth: dict, rng: random.Random) -> str:
    """Format-example lines whose values are not the true answer."""
    n = q.n
    for _ in range(100):
        a, b = sorted(rng.sample(q.rows, 2))
        old_a = sorted(rng.sample(range(1, n + 1), rng.randint(0, 2)))
        back = rng.choice([c for c in range(1, n + 1) if c not in old_a])
        old_b = sorted(rng.sample(range(1, n + 1), rng.randint(0, 2)))
        cleared = sorted(rng.sample(range(1, n + 1), rng.randint(1, 3)))
        if cleared != truth["cleared"]:
            return (f"OLD_DOMAINS: {json.dumps({_name(a): old_a, _name(b): old_b})}\n"
                    f"NEW_DOMAINS: {json.dumps({_name(a): sorted(old_a + [back]), _name(b): old_b})}\n"
                    f"CLEARED_DOMAIN: {json.dumps(cleared)}")
    return None


def make_items(q: NQueens, index: int) -> list:
    """ITEMS_PER_INSTANCE items: (placement, removed row) pairs, balanced over
    the variant and the band of the removed row (``index`` = instance position
    among instances of its board size)."""
    n, initial = q.n, dict(q.initial)
    free = [r for r in q.rows if r not in initial]
    lo = max(len(initial) + 1, round(FILL_SHARE[0] * n))
    hi = max(lo, min(n - MIN_EMPTY_ROWS, round(FILL_SHARE[1] * n)))
    if lo > n - MIN_EMPTY_ROWS:
        raise RuntimeError(f"instance {q.instance_id} leaves no room for a removable queen")
    items = []
    for j in range(ITEMS_PER_INSTANCE):
        slot = index * ITEMS_PER_INSTANCE + j
        want = (core.VARIANTS[slot % 2], POSITIONS[(slot // 2) % 3])
        rng = random.Random(f"{ITEM_SEED}:{q.instance_id}:{j}")
        best = None
        for _ in range(GENERATION_TRIES):
            added = rng.sample(free, rng.randint(lo, hi) - len(initial))
            placement = {**initial, **{r: q.solution[r] for r in added}}
            placement = {r: placement[r] for r in sorted(placement)}
            for r in rng.sample(added, len(added)):
                t = expected(q, placement, r)
                if not t["scope"] or not any(t["restored"].values()):
                    continue
                variant = "some_blocked" if t["blocked"] else "none_blocked"
                key = (variant == want[0], position_of(q, r) == want[1])
                if best is None or key > best[0]:
                    best = (key, placement, r, t)
                if all(key):
                    break
            if best and all(best[0]):
                break
        if best is None:
            raise RuntimeError(f"no restoration item found for {q.instance_id} item {j + 1}")
        _, placement, row, t = best
        items.append({"item_number": j + 1, "placement": common.placement_to_json(placement),
                      "row": row, "col": placement[row], "want": f"{want[0]}/{want[1]}",
                      "example": _example(q, t, random.Random(f"{ITEM_SEED}:{q.instance_id}:{j}:example"))})
    return items


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    items = []
    for q in common.select_instances(SIZES, NUMBER_OF_INSTANCES_PER_SIZE):
        for it in make_items(q, common.instance_index(q)):
            items.append({"instance_id": q.instance_id, "n": q.n, "tier": q.meta["tier"], **it})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, q: NQueens) -> dict:
    placement, row = common.placement_from_json(combo["placement"]), combo["row"]
    t = expected(q, placement, row)
    return {
        "Queens": len(placement),
        "Placement": combo["placement"],
        "Removed Row": row,
        "Removed Column": placement[row],
        "Removed Position": position_of(q, row),
        "Scope Size": len(t["scope"]),
        "Blocked Rows": json.dumps(t["blocked"]),
        "Variant": "some_blocked" if t["blocked"] else "none_blocked",
        "Wanted": combo["want"],
        "Example Values": combo.get("example") or "",
        "Expected": json.dumps({k: t[k] for k in ("old", "new", "cleared")}),
    }


def run_slm_inference():
    common.run_inference(
        "N-QUEENS DOMAIN RESTORATION TESTER", files, make_combinations,
        lambda c, q: build_prompt(q, common.placement_from_json(c["placement"]), c["row"],
                                  c["encoding"], c.get("example")),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['n']}x{c['n']}, remove the queen of row {c['row']}, column {c['col']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED)


# ============================================================================
# RESPONSE PARSING + SCORING  (see domain_restoration_core.py)
# ============================================================================

# A row key: R3, "R3", 'r3', **R3**, "Row 3", ROW_3 followed by ":" or "=".
KEY_RE = re.compile(r"[\"'`*]*\bR(?:OW)?[\s_]*(\d+)\b[\"'`*]*\s*[:=]", re.IGNORECASE)


def _key(k):
    m = re.search(r"\bR(?:OW)?[\s_]*(\d+)", str(k), re.IGNORECASE) or re.fullmatch(r"\s*(\d+)\s*", str(k))
    return f"R{int(m.group(1))}" if m else None


def _columns(text: str) -> set:
    return {int(d) for d in re.findall(r"\d+", text)}


def parse_response(response: str) -> dict:
    return core.parse_response(response, KEY_RE, _key, _columns)


def score_response(response: str, q: NQueens, placement: dict, row: int) -> dict:
    t = expected(q, placement, row)
    p = parse_response(response)
    return {**core.score(t, p), "truth": t, "response": p}


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = core.SCORE_COLUMNS


def score_row(row: dict, q: NQueens):
    placement = common.placement_from_json(row["Placement"])
    removed = int(row["Removed Row"])
    sc = score_response(row["Raw Response"], q, placement, removed)
    t, p = sc["truth"], sc["response"]
    updates = core.score_updates(sc, p, sorted)
    if row.get("Expected") and json.loads(row["Expected"]) != {k: t[k] for k in ("old", "new", "cleared")}:
        updates["Judge Note"] += " | WARNING: logged Expected differs from recomputed ground truth"
    detail = "\n".join([
        q.grid_description(placement),
        f"REMOVAL: queen of row {removed} (column {placement[removed]})   scope (empty rows): {t['scope']}",
        f"  rows that get nothing back: {t['blocked'] or 'none'}",
        f"  expected OLD: {t['old']}", f"  expected NEW: {t['new']}", f"  expected CLEARED: {t['cleared']}",
        f"  LLM      OLD: {updates['LLM Old Domains'] or None}",
        f"  LLM      NEW: {updates['LLM New Domains'] or None}",
        f"  LLM  CLEARED: {updates['LLM Cleared Domain'] or None}",
        *core.score_lines(sc, t)])
    updates["Scope Bucket"] = core.scope_bucket(len(t["scope"]))
    return updates, detail


def run_restoration_judge():
    common.run_judge(
        "N-QUEENS DOMAIN RESTORATION", files, SCORE_COLUMNS + ["Scope Bucket"], score_row, core.METRICS,
        extra_breakdowns=[
            ("Variant", "BREAKDOWN BY VARIANT (does some empty row get no column back?)", core.VARIANTS),
            ("Removed Position", "BREAKDOWN BY BAND OF THE REMOVED ROW", POSITIONS),
            ("Scope Bucket", "BREAKDOWN BY NUMBER OF EMPTY ROWS ASKED", core.SCOPE_BUCKETS),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_restoration_judge()
