"""Sudoku DOMAIN RESTORATION: the reverse of domain reduction (backtracking).

When a backtracking search undoes an assignment, the digit leaves its cell and
the candidates it had removed may come back. The SLM sees a partly filled grid
and is told that one placed digit d is REMOVED from cell X. It must write:
    OLD_DOMAINS     the candidates of every EMPTY peer of X (same row, column or
                    box) before the removal
    NEW_DOMAINS     the candidates of the same cells after the removal
    CLEARED_DOMAIN  the candidates of X itself after the removal
Only the empty peers of X can change, so only they are asked (not all N*N cells).
A peer Y gets d back only if no OTHER filled peer of Y still holds d. Peers where
d stays blocked are the real test: a model that simply "adds d back to every
peer" gets them wrong.

ITEMS: ITEMS_PER_PUZZLE per puzzle. The grid is the puzzle's givens plus a
random share of further solution digits (EXTRA_FILL_SHARE of the empty cells);
the removed digit is one of those added digits (a given is never removed).
Balanced by cycling over the items:
    variant   some_blocked (d stays blocked for at least one empty peer) /
              none_blocked (d comes back to every empty peer)
    position  the row band of X: top / middle / bottom third of the grid
Every item restores at least one candidate. Items are built deterministically
from ITEM_SEED. The format example gets random values per item.

SCORING (100, deterministic, see domain_restoration_core.py): scope 15, old
domains 25, new domains 25, cleared cell 15, restored (cell, digit) pairs F1 20.
Output format is reported ("Format Check") but not scored.
"""
import json
import os
import random
import re
import sys

import sudoku_common as common
from sudoku import Sudoku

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

# Puzzle selection (deterministic: puzzles are taken in file order)
SIZES = ["4x4", "6x6", "9x9"]
NUMBER_OF_PUZZLES_PER_SIZE = None       # None = all puzzles of each size; else the first N
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by grid size

# Item generation
ITEMS_PER_PUZZLE = 2
ITEM_SEED = 42                          # item j uses random.Random(f"{ITEM_SEED}:{puzzle_id}:{j}")
EXTRA_FILL_SHARE = (0.2, 0.6)           # share of the empty cells filled from the solution before the removal
POSITIONS = ["top", "middle", "bottom"]
GENERATION_TRIES = 60

files = common.TaskFiles(LM_STUDIO_MODEL, "sudoku_domain_restoration")

# ============================================================================
# PROMPT
# ============================================================================

RESTORATION_PROMPT = """DO NOT USE THE INTERNET.
You are given a partly filled {dimension} Sudoku grid. A search that fills the grid step by step now takes back one of its steps: one digit is REMOVED from the grid.

SUDOKU RULES:
- The grid has {n} rows and {n} columns. Each cell must hold one digit from 1 to {n}.
- No digit may appear more than once in the same row, the same column or the same box.
- The grid is divided into {n} boxes, each {box_rows} rows tall and {box_cols} columns wide:
{box_layout}

CELL NAMES:
The cell in row r and column c is called RrCc. For example, R2C3 is the cell in row 2, column 3. Rows are numbered from the top and columns from the left, both starting at 1.

GRID (before the removal):
Each line below is one row, read from left to right (the first character is column 1). A digit means the cell is filled. A "." means the cell is empty.
{grid}

REMOVAL:
The digit {digit} is removed from cell {cell}. After the removal, {cell} is empty and every other cell stays as it is.

DEFINITIONS:
- The peers of a cell are the other cells in the same row, the same column or the same box.
- The domain of an empty cell is the list of digits from 1 to {n} that no filled peer holds.

YOUR TASK:
1. Find the EMPTY peers of {cell}: the cells in the same row, column or box as {cell} that are empty in the grid above. Only their domains can change.
2. For each of them, write its domain BEFORE the removal and its domain AFTER the removal.
3. Write the domain of {cell} itself AFTER the removal.
Do not make any other deductions and do not try to solve the puzzle.

OUTPUT FORMAT:
{explain}The answer is exactly three lines:
OLD_DOMAINS: a JSON object with one key per empty peer of {cell}, in reading order (row 1 from left to right, then row 2, ...); each value is the JSON list of its digits BEFORE the removal, ascending
NEW_DOMAINS: a JSON object with the same keys; each value is the JSON list of its digits AFTER the removal, ascending
CLEARED_DOMAIN: the JSON list of the digits {cell} can take after the removal, ascending
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical grid. DO NOT copy these values:
{example}
Do not write anything after the answer.
{closing}"""


def build_prompt(board: Sudoku, cell: str, example: str = None) -> str:
    return RESTORATION_PROMPT.format(explain=af.explain(af.sudoku_sentences(board.size)), closing=af.closing(af.sudoku_sentences(board.size)),
        dimension=board.dimension, n=board.size, box_rows=board.box_rows, box_cols=board.box_cols,
        box_layout=board.box_layout_description(), grid=board.row_description(initial=True),
        digit=board.get(cell), cell=cell,
        example=example or 'OLD_DOMAINS: {"R1C2": [3], "R4C5": [1, 7]}\n'
                           'NEW_DOMAINS: {"R1C2": [3, 6], "R4C5": [1, 7]}\nCLEARED_DOMAIN: [2, 6]')


# ============================================================================
# GROUND TRUTH
# ============================================================================

def _reading(cells) -> list:
    return sorted(cells, key=lambda v: tuple(int(x) for x in re.findall(r"\d+", v)))


def _domain_without(board: Sudoku, var: str, removed: str) -> list:
    """Domain of the empty cell ``var`` once the digit of ``removed`` is gone."""
    used = {board.get(p) for p in board.peers(var) if p != removed}
    return [d for d in range(1, board.size + 1) if d not in used]


def expected(board: Sudoku, cell: str) -> dict:
    """Truth for removing the digit of ``cell`` from ``board`` (see core.make_truth)."""
    scope = _reading(p for p in board.peers(cell) if board.is_empty(p))
    return core.make_truth(cell, scope, {v: board.domain(v) for v in scope},
                           {v: _domain_without(board, v, cell) for v in scope},
                           _domain_without(board, cell, cell))


def position_of(board: Sudoku, cell: str) -> str:
    return POSITIONS[min(2, 3 * board.cell_of(cell)[0] // board.size)]


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _example(board: Sudoku, truth: dict, rng: random.Random) -> str:
    """Format-example lines whose values are not the true answer."""
    n = board.size
    for _ in range(100):
        a, b = sorted(rng.sample(board.variables, 2), key=lambda v: board.cell_of(v))
        old_a = sorted(rng.sample(range(1, n + 1), rng.randint(1, 2)))
        back = rng.choice([d for d in range(1, n + 1) if d not in old_a])
        old_b = sorted(rng.sample(range(1, n + 1), rng.randint(1, 2)))
        cleared = sorted(rng.sample(range(1, n + 1), rng.randint(1, 3)))
        if cleared != sorted(truth["cleared"]):
            return (f"OLD_DOMAINS: {json.dumps({a: old_a, b: old_b})}\n"
                    f"NEW_DOMAINS: {json.dumps({a: sorted(old_a + [back]), b: old_b})}\n"
                    f"CLEARED_DOMAIN: {json.dumps(cleared)}")
    return None


def make_items(p: Sudoku, index: int) -> list:
    """ITEMS_PER_PUZZLE items: (grid, removed cell) pairs, balanced over the
    variant and the row band of the removed cell (``index`` = puzzle position
    among puzzles of its size)."""
    items = []
    for j in range(ITEMS_PER_PUZZLE):
        slot = index * ITEMS_PER_PUZZLE + j
        want = (core.VARIANTS[slot % 2], POSITIONS[(slot // 2) % 3])
        rng = random.Random(f"{ITEM_SEED}:{p.puzzle_id}:{j}")
        best = None
        for _ in range(GENERATION_TRIES):
            base = p.copy()
            base.reset()
            grid = base.initial_grid
            empties = base.unassigned_variables()
            k = max(1, round(rng.uniform(*EXTRA_FILL_SHARE) * len(empties)))
            added = rng.sample(empties, k)
            for v in added:
                r, c = base.cell_of(v)
                grid[r][c] = p.solution[r][c]
            board = Sudoku(grid, box_shape=(p.box_rows, p.box_cols), puzzle_id=p.puzzle_id)
            for v in rng.sample(added, len(added)):
                t = expected(board, v)
                if not t["scope"] or not any(t["restored"].values()):
                    continue
                variant = "some_blocked" if t["blocked"] else "none_blocked"
                key = (variant == want[0], position_of(board, v) == want[1])
                if best is None or key > best[0]:
                    best = (key, board, v, t)
                if all(key):
                    break
            if best and all(best[0]):
                break
        if best is None:
            raise RuntimeError(f"no restoration item found for {p.puzzle_id} item {j + 1}")
        _, board, cell, t = best
        items.append({"item_number": j + 1, "board": board.to_string(initial=True), "cell": cell,
                      "digit": board.get(cell), "want": f"{want[0]}/{want[1]}",
                      "example": _example(board, t, random.Random(f"{ITEM_SEED}:{p.puzzle_id}:{j}:example"))})
    return items


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    items = []
    for p in common.select_puzzles(SIZES, NUMBER_OF_PUZZLES_PER_SIZE):
        for it in make_items(p, common.puzzle_index(p)):
            items.append({"puzzle_id": p.puzzle_id, "size": p.dimension, **it})
    return common.expand_items(items, ["grid"], NUMBER_OF_PROMPTS_PER_ITEM)


def _board(combo: dict, puzzle: Sudoku) -> Sudoku:
    return common.board_from_string(combo["board"], puzzle)


def csv_fields(combo: dict, puzzle: Sudoku) -> dict:
    board = _board(combo, puzzle)
    t = expected(board, combo["cell"])
    return {
        "Board": combo["board"],
        "Filled Cells": board.filled_count,
        "Removed Cell": combo["cell"],
        "Removed Digit": combo["digit"],
        "Removed Position": position_of(board, combo["cell"]),
        "Scope Size": len(t["scope"]),
        "Blocked Cells": json.dumps(t["blocked"]),
        "Variant": "some_blocked" if t["blocked"] else "none_blocked",
        "Wanted": combo["want"],
        "Example Values": combo.get("example") or "",
        "Expected": json.dumps({k: t[k] for k in ("old", "new", "cleared")}),
    }


def run_slm_inference():
    common.run_inference(
        "SUDOKU DOMAIN RESTORATION TESTER", files, make_combinations,
        lambda c, p: build_prompt(_board(c, p), c["cell"], c.get("example")),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['size']}, remove {c['digit']} from {c['cell']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED)


# ============================================================================
# RESPONSE PARSING + SCORING  (see domain_restoration_core.py)
# ============================================================================

KEY_RE = re.compile(r"[\"'`*]*\bR\s*(\d+)\s*C\s*(\d+)\b[\"'`*]*\s*[:=]", re.IGNORECASE)


def _key(k):
    m = re.search(r"R\s*(\d+)\s*C\s*(\d+)", str(k), re.IGNORECASE)
    return f"R{int(m.group(1))}C{int(m.group(2))}" if m else None


def _digits(text: str) -> set:
    return {int(d) for d in re.findall(r"\d+", text)}


def parse_response(response: str) -> dict:
    return core.parse_response(response, KEY_RE, _key, _digits)


def score_response(response: str, board: Sudoku, cell: str) -> dict:
    t = expected(board, cell)
    p = parse_response(response)
    return {**core.score(t, p), "truth": t, "response": p}


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = core.SCORE_COLUMNS


def score_row(row: dict, puzzle: Sudoku):
    board = common.board_from_string(row["Board"], puzzle)
    cell = row["Removed Cell"]
    sc = score_response(row["Raw Response"], board, cell)
    t, p = sc["truth"], sc["response"]
    updates = core.score_updates(sc, p, sorted)
    if row.get("Expected") and json.loads(row["Expected"]) != {k: t[k] for k in ("old", "new", "cleared")}:
        updates["Judge Note"] += " | WARNING: logged Expected differs from recomputed ground truth"
    detail = "\n".join([
        board.row_description(initial=True),
        f"REMOVAL: digit {board.get(cell)} from {cell}   scope (empty peers): {t['scope']}",
        f"  digit stays blocked for: {t['blocked'] or 'none'}",
        f"  expected OLD: {t['old']}", f"  expected NEW: {t['new']}", f"  expected CLEARED: {t['cleared']}",
        f"  LLM      OLD: {updates['LLM Old Domains'] or None}",
        f"  LLM      NEW: {updates['LLM New Domains'] or None}",
        f"  LLM  CLEARED: {updates['LLM Cleared Domain'] or None}",
        *core.score_lines(sc, t)])
    updates["Scope Bucket"] = core.scope_bucket(len(t["scope"]))
    return updates, detail


def run_restoration_judge():
    common.run_judge(
        "SUDOKU DOMAIN RESTORATION", files, SCORE_COLUMNS + ["Scope Bucket"], score_row, core.METRICS,
        extra_breakdowns=[
            ("Variant", "BREAKDOWN BY VARIANT (does the digit stay blocked for some empty peer?)", core.VARIANTS),
            ("Removed Position", "BREAKDOWN BY ROW BAND OF THE REMOVED CELL", POSITIONS),
            ("Scope Bucket", "BREAKDOWN BY NUMBER OF EMPTY PEERS ASKED", core.SCOPE_BUCKETS),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_restoration_judge()
