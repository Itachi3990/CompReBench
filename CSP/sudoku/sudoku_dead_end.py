"""Sudoku dead-end detection (forward-checking failure).

The candidates of an empty cell are the digits that no filled peer (same row,
column or box) holds. A grid is a DEAD END if it already shows that it can
never be completed, in either of two ways:
    empty cell     : an empty cell has no candidate at all;
    blocked digit  : in some row, column or box, a digit that is not yet
                     placed cannot go into any of that unit's empty cells
                     (it is not a candidate of any of them).
The SLM answers True/False plus both lists, so the judge recomputes the answer
with sudoku.py and compares exactly.

QUESTION TYPES (see QUESTIONS)
    board : is the grid shown a dead end?
    move  : a legal digit is now written into an empty cell; after this move,
            is the grid a dead end?

VARIATIONS
    grid size       4x4, 6x6, 9x9 (every puzzle of the dataset)
    true answer     per puzzle one dead-end and one open item per question
                    type, so True and False are balanced
    category        empty_cell       : only empty cells without candidates
                    blocked_digit    : no empty cell is stuck, but some digit
                                       cannot be placed in some unit (harder:
                                       it needs reasoning across a whole unit)
                    both             : both kinds at once
                    open_solvable    : no dead end, and the grid can still be
                                       solved
                    open_unsolvable  : no dead end, but NO solution exists (a
                                       trap: the correct answer is still False,
                                       because the task asks about candidates,
                                       not about solvability)
                    dead items alternate between wanting empty_cell and
                    blocked_digit, open items between the two open kinds
    fill level      share of filled cells (recorded)

Every grid shown is consistent: no digit repeats in a row, column or box.
Grids are the puzzle's givens plus some solution digits plus (for dead and
unsolvable items) some legal but wrong digits. Items are built
deterministically from ITEM_SEED.
"""
import json
import sys
import os
import random
import re

import sudoku_common as common
from sudoku import Sudoku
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
QUESTIONS = ["board", "move"]
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified (question x answer, sizes interleaved)

# Item generation
ITEM_SEED = 42                          # item = random.Random(f"{ITEM_SEED}:{puzzle_id}:{question}:{dead}")
SOLUTION_FILL_SHARE = (0.0, 0.4)        # share of the empty cells filled with solution digits
WRONG_DIGITS_SHARE = 0.25               # at most this share of the empty cells gets legal but wrong digits
MIN_EMPTY_CELLS = 3
GENERATION_TRIES = 3000

ENCODINGS = ["grid"]
files = common.TaskFiles(LM_STUDIO_MODEL, "sudoku_dead_end")

# ============================================================================
# PROMPT
# ============================================================================

DEAD_END_PROMPT = """DO NOT USE THE INTERNET.
You are given a partly filled {dimension} Sudoku grid.

SUDOKU RULES:
- The grid has {n} rows and {n} columns. Each cell must hold one digit from 1 to {n}.
- No digit may appear more than once in the same row, the same column or the same box.
- The grid is divided into {n} boxes, each {box_rows} rows tall and {box_cols} columns wide:
{box_layout}
No digit repeats in any row, column or box of the grid below.

CELL NAMES:
The cell in row r and column c is called RrCc. For example, R2C3 is the cell in row 2, column 3. Rows are numbered from the top and columns from the left, both starting at 1.

GRID:
Each line below is one row, read from left to right (the first character is column 1). A digit means the cell is filled. A "." means the cell is empty.
{grid}

DEFINITIONS:
- The candidates of an empty cell are the digits from 1 to {n} that do not appear in the same row, the same column or the same box.
- The grid is a DEAD END if at least one of these is true:
  (a) EMPTY CELL: some empty cell has no candidate at all.
  (b) BLOCKED DIGIT: in some row, column or box, a digit that does not appear in it yet is not a candidate of any empty cell of that row, column or box.

QUESTION:
{question}
Only check the candidates. Do not try to solve the puzzle: a grid that is not a dead end might still have no solution, and that does NOT make it a dead end here.

OUTPUT FORMAT:
{explain}The answer is exactly three lines:
DEAD_END: True or False
EMPTY_CELLS: a JSON list of the empty cells that have no candidate, for example ["R2C3", "R4C1"]. Write [] if there are none.
BLOCKED_DIGITS: a JSON list with one entry [unit, number, digit] for every blocked digit, where unit is "row", "column" or "box" and number is the row, column or box number (boxes as listed above). For example ["box", 4, 7] means the digit 7 cannot be placed anywhere in box 4. Write [] if there are none.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical grid. DO NOT copy these values:
DEAD_END: True
EMPTY_CELLS: ["R1C2"]
BLOCKED_DIGITS: [["row", 3, 5]]
Do not write anything after the answer.
{closing}"""

QUESTION_TEXT = {
    "board": "Is this grid a dead end? Which empty cells have no candidate, and which digits are blocked?",
    "move": "The digit {d} is now written into the empty cell {cell}. The move is legal: {d} does not appear "
            "in the same row, column or box. After this move, is the grid a dead end? Which empty cells "
            "have no candidate, and which digits are blocked?",
}


def build_prompt(board: Sudoku, question: str, move=None) -> str:
    text = QUESTION_TEXT[question].format(cell=move[0], d=move[1]) if move else QUESTION_TEXT[question]
    return DEAD_END_PROMPT.format(explain=af.explain(af.sudoku_sentences(board.size)), closing=af.closing(af.sudoku_sentences(board.size)),
        dimension=board.dimension, n=board.size, box_rows=board.box_rows, box_cols=board.box_cols,
        box_layout=board.box_layout_description(), grid=board.row_description(initial=True),
        question=text)


# ============================================================================
# GROUND TRUTH
# ============================================================================

def after_move(board: Sudoku, move=None) -> Sudoku:
    b = board.copy()
    if move:
        r, c = b.cell_of(move[0])
        grid = b.initial_grid
        grid[r][c] = move[1]
        b = Sudoku(grid, box_shape=(b.box_rows, b.box_cols), puzzle_id=b.puzzle_id)
    return b


def dead_end_facts(board: Sudoku, move=None) -> dict:
    """{"empty_cells": [cells without candidates], "blocked": [[unit, number, digit], ...]}
    for the grid after the move (if any), both in reading / unit order."""
    b = after_move(board, move)
    empty_cells = [v for v in b.unassigned_variables() if not b.domain(v)]
    blocked = []
    units = ([("row", i, u) for i, u in enumerate(b.rows(), 1)]
             + [("column", i, u) for i, u in enumerate(b.columns(), 1)]
             + [("box", i, u) for i, u in enumerate(b.boxes(), 1)])
    for kind, number, names in units:
        placed = {b.get(v) for v in names if not b.is_empty(v)}
        empties = [v for v in names if b.is_empty(v)]
        for d in b.values:
            if d not in placed and not any(d in b.domain(v) for v in empties):
                blocked.append([kind, number, d])
    return {"empty_cells": empty_cells, "blocked": blocked}


def category_of(board: Sudoku, move=None) -> str:
    f = dead_end_facts(board, move)
    if f["empty_cells"] and f["blocked"]:
        return "both"
    if f["empty_cells"]:
        return "empty_cell"
    if f["blocked"]:
        return "blocked_digit"
    return "open_solvable" if after_move(board, move).count_solutions(limit=1) else "open_unsolvable"


def fill_level(board: Sudoku) -> str:
    share = board.pre_assigned_count / board.num_variables
    return "low" if share < 0.5 else "medium" if share < 0.75 else "high"


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _grid_with(p: Sudoku, rng: random.Random, wrong: bool):
    """Givens + a random share of solution digits + (if ``wrong``) 1..k legal
    but wrong digits written one by one. Returns a Sudoku or None."""
    sol = p.solution
    base = p.copy()
    base.reset()
    empties = base.unassigned_variables()
    grid = base.initial_grid
    for v in rng.sample(empties, round(rng.uniform(*SOLUTION_FILL_SHARE) * len(empties))):
        r, c = base.cell_of(v)
        grid[r][c] = sol[r][c]
    board = Sudoku(grid, box_shape=(p.box_rows, p.box_cols), puzzle_id=p.puzzle_id)
    if wrong:
        k = rng.randint(1, max(1, round(WRONG_DIGITS_SHARE * len(empties))))
        for _ in range(k):
            open_cells = [v for v in board.unassigned_variables() if board.domain(v)]
            if not open_cells:
                break
            v = rng.choice(open_cells)
            board.assign(v, rng.choice(board.domain(v)))      # in place; rebuilt once below
        board = Sudoku.from_string(board.to_string(), box_shape=(p.box_rows, p.box_cols),
                                   puzzle_id=p.puzzle_id)
    return board


def make_item(p: Sudoku, question: str, dead: bool, want: str) -> dict:
    """One item, deterministically: the first random grid (and move) whose
    category is ``want``; else the first one with the right answer."""
    rng = random.Random(f"{ITEM_SEED}:{p.puzzle_id}:{question}:{dead}")
    fallback = None
    for _ in range(GENERATION_TRIES):
        # open_solvable needs solution digits only. Otherwise wrong digits are needed, on the
        # grid itself (board questions) or on the grid and/or in the move (move questions).
        if want == "open_solvable":
            wrong = False
        else:
            wrong = question == "board" or rng.random() < 0.5
        board = _grid_with(p, rng, wrong=wrong)
        move = None
        if question == "move":
            if dead_end_facts(board)["empty_cells"] or dead_end_facts(board)["blocked"]:
                continue                       # the grid before the move must be open
            cells = [v for v in board.unassigned_variables() if board.domain(v)]
            if not cells:
                continue
            v = rng.choice(cells)
            r, c = board.cell_of(v)
            digit = p.solution[r][c] if want == "open_solvable" else rng.choice(board.domain(v))
            if digit not in board.domain(v):
                continue
            move = (v, digit)
        final = after_move(board, move)
        if len(final.unassigned_variables()) < MIN_EMPTY_CELLS:
            continue
        cat = category_of(board, move)
        if (cat in ("empty_cell", "blocked_digit", "both")) != dead:
            continue
        item = {"question": question, "board": board.to_string(initial=True),
                "move": list(move) if move else None, "category": cat, "want": want}
        if cat == want:
            return item
        fallback = fallback or item
    if fallback is None:
        raise RuntimeError(f"no {question} item (dead={dead}) for {p.puzzle_id}")
    return fallback


def make_items(p: Sudoku, index: int) -> list:
    """Four items: (board, dead), (board, open), (move, dead), (move, open)."""
    items = []
    for qi, question in enumerate(QUESTIONS):
        for dead in (True, False):
            kinds = ["empty_cell", "blocked_digit"] if dead else ["open_solvable", "open_unsolvable"]
            items.append(make_item(p, question, dead, kinds[(index + qi) % 2]))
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
        for i, it in enumerate(make_items(p, common.puzzle_index(p)), 1):
            items.append({"puzzle_id": p.puzzle_id, "size": p.dimension, "item_number": i, **it,
                          "expected_dead": it["category"] in ("empty_cell", "blocked_digit", "both")})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, p: Sudoku) -> dict:
    board = common.board_from_string(combo["board"], p)
    move = combo["move"]
    facts = dead_end_facts(board, move)
    return {
        "Question": combo["question"],
        "Board": combo["board"],
        "Move": json.dumps(move),
        "Filled Cells": after_move(board, move).pre_assigned_count,
        "Fill Level": fill_level(after_move(board, move)),
        "Category": combo["category"],
        "Expected Dead End": bool(facts["empty_cells"] or facts["blocked"]),
        "Expected Empty Cells": json.dumps(facts["empty_cells"]),
        "Expected Blocked Digits": json.dumps(facts["blocked"]),
    }


def run_slm_inference():
    common.run_inference(
        "SUDOKU DEAD-END DETECTION TESTER", files, make_combinations,
        lambda c, p: build_prompt(common.board_from_string(c["board"], p), c["question"], c["move"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['question']}, {c['size']}, {c['category']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED,
        stratum_of=lambda c: (c["question"], c["expected_dead"]),
        substratum_of=lambda c: c["size"])


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

VERDICT_RE = re.compile(r"DEAD[_ -]?END\b\W{0,6}?[:=]\W{0,6}?(true|false|yes|no)\b", re.IGNORECASE)
CELLS_LABEL_RE = re.compile(r"EMPTY[_ ]CELLS?\b\W{0,6}?[:=]", re.IGNORECASE)
BLOCKED_LABEL_RE = re.compile(r"BLOCKED[_ ]DIGITS?\b\W{0,6}?[:=]", re.IGNORECASE)
ANY_LABEL_RE = re.compile(r"(?:DEAD[_ -]?END|EMPTY[_ ]CELLS?|BLOCKED[_ ]DIGITS?)\b\W{0,6}?[:=]", re.IGNORECASE)
CELL_RE = re.compile(r"R\s*(\d+)\s*,?\s*C\s*(\d+)", re.IGNORECASE)
ENTRY_RE = re.compile(
    r"\b(rows?|columns?|cols?|boxe?s?|blocks?|squares?)\b\D{0,12}?(\d+)\D{1,14}?(\d+)", re.IGNORECASE)


def _unit(word: str) -> str:
    w = word.lower()
    return "row" if w.startswith("row") else "column" if w.startswith("col") else "box"


def _region(text: str, label_re):
    found = list(label_re.finditer(text))
    if not found:
        return None
    region = text[found[-1].end():]
    nxt = ANY_LABEL_RE.search(region)
    return region[:nxt.start()] if nxt else region


def parse_response(response: str) -> dict:
    """Verdict = the last "DEAD_END: True/False". EMPTY_CELLS = every RrCc after
    its label. BLOCKED_DIGITS = every (unit word, number, digit) after its label,
    so JSON syntax, quotes or prose such as "box 4 digit 7" do not matter. A
    missing list counts as empty when the verdict is False."""
    text = common.strip_reasoning(str(response))
    out = {"verdict": None, "cells": None, "blocked": None,
           "verdict_label": False, "cells_label": False, "blocked_label": False}
    v = list(VERDICT_RE.finditer(text))
    if v:
        out["verdict_label"] = True
        out["verdict"] = v[-1].group(1).lower() in ("true", "yes")
    cr = _region(text, CELLS_LABEL_RE)
    if cr is not None:
        out["cells_label"] = True
        out["cells"] = {f"R{int(a)}C{int(b)}" for a, b in CELL_RE.findall(cr)}
    br = _region(text, BLOCKED_LABEL_RE)
    if br is not None:
        out["blocked_label"] = True
        out["blocked"] = {(_unit(m.group(1)), int(m.group(2)), int(m.group(3))) for m in ENTRY_RE.finditer(br)}
    if out["verdict"] is False:
        out["cells"] = out["cells"] if out["cells"] is not None else set()
        out["blocked"] = out["blocked"] if out["blocked"] is not None else set()
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → verdict      : DEAD_END matches the truth
#  25 pts → empty cells  : F1 between the listed and the true candidate-less cells (both empty = full)
#  25 pts → blocked      : F1 between the listed and the true blocked (unit, number, digit) entries
#  not scored → format check       : 5 for DEAD_END, 2.5 each for the EMPTY_CELLS and BLOCKED_DIGITS lines

def score_response(response: str, board: Sudoku, move=None) -> dict:
    facts = dead_end_facts(board, move)
    t_cells = set(facts["empty_cells"])
    t_block = {tuple(x) for x in facts["blocked"]}
    truth = bool(t_cells or t_block)
    p = parse_response(response)

    def f1(pred, true):
        if pred is None:
            return 0.0
        return common.f1_counts(len(pred & true), len(pred), len(true))[2]

    f_cells, f_block = f1(p["cells"], t_cells), f1(p["blocked"], t_block)
    verdict_ok = p["verdict"] is not None and p["verdict"] == truth
    res = {
        "parsed": any(p[k] is not None for k in ("verdict", "cells", "blocked")),
        "verdict": p["verdict"], "expected_verdict": truth, "verdict_correct": verdict_ok,
        "predicted_cells": sorted(p["cells"]) if p["cells"] is not None else None,
        "predicted_blocked": sorted(p["blocked"]) if p["blocked"] is not None else None,
        "expected_cells": facts["empty_cells"], "expected_blocked": facts["blocked"],
        "verdict_score": 50.0 if verdict_ok else 0.0,
        "cells_score": round(25 * f_cells, 2), "blocked_score": round(25 * f_block, 2),
        "format_score": 5.0 * p["verdict_label"] + 2.5 * p["cells_label"] + 2.5 * p["blocked_label"],
    }
    res["total_score"] = round(res["verdict_score"] + res["cells_score"] + res["blocked_score"], 2)
    return res


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Verdict Score (50)", "Empty Cells Score (25)", "Blocked Digits Score (25)",
    "Format Check (0-10, not scored)", "LLM Dead End", "Verdict Correct", "LLM Empty Cells", "LLM Blocked Digits",
    "Parsed", "Judge Note",
]
METRICS = [("Verdict Acc", "Verdict Correct", "bool"), ("Avg Cells", "Empty Cells Score (25)", "mean"),
           ("Avg Blocked", "Blocked Digits Score (25)", "mean")]


def score_row(row: dict, p: Sudoku):
    board = common.board_from_string(row["Board"], p)
    move = json.loads(row["Move"]) if row.get("Move") else None
    sc = score_response(row["Raw Response"], board, move)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Empty Cells") and (json.loads(row["Expected Empty Cells"]) != sc["expected_cells"]
                                            or json.loads(row["Expected Blocked Digits"]) != sc["expected_blocked"]):
        note += " | WARNING: logged expected answers differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"], "Verdict Score (50)": sc["verdict_score"],
        "Empty Cells Score (25)": sc["cells_score"], "Blocked Digits Score (25)": sc["blocked_score"],
        "Format Check (0-10, not scored)": sc["format_score"], "LLM Dead End": sc["verdict"],
        "Verdict Correct": sc["verdict_correct"],
        "LLM Empty Cells": json.dumps(sc["predicted_cells"]) if sc["predicted_cells"] is not None else "",
        "LLM Blocked Digits": json.dumps(sc["predicted_blocked"]) if sc["predicted_blocked"] is not None else "",
        "Parsed": sc["parsed"], "Judge Note": note,
    }
    detail = "\n".join([
        f"{row['Question']} | {row['Category']} | move={move}",
        board.row_description(initial=True),
        f"  Verdict (50): {sc['verdict_score']:.2f}  [LLM={sc['verdict']}  expected={sc['expected_verdict']}]",
        f"  Empty cells (25): {sc['cells_score']:.2f}  [LLM={sc['predicted_cells']}  expected={sc['expected_cells']}]",
        f"  Blocked digits (25): {sc['blocked_score']:.2f}  [LLM={sc['predicted_blocked']}  "
        f"expected={sc['expected_blocked']}]",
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
        f"open-but-unsolvable grids wrongly called a dead end",
    ])


def run_dead_end_judge():
    common.run_judge(
        "SUDOKU DEAD-END DETECTION", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE (board = current grid, move = after a move)", QUESTIONS),
            ("Category", "BREAKDOWN BY CATEGORY",
             ["empty_cell", "blocked_digit", "both", "open_solvable", "open_unsolvable"]),
            ("Expected Dead End", "BREAKDOWN BY TRUE ANSWER (dead end?)", ["True", "False"]),
            ("Fill Level", "BREAKDOWN BY FILL LEVEL (share of filled cells)", ["low", "medium", "high"]),
        ],
        extra_report=_confusion)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_dead_end_judge()
