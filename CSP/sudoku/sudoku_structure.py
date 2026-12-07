"""Sudoku structure questions: does the SLM understand the grid's layout and
constraint structure, separately from any reasoning?

Every answer is a number, a True/False or a list, so the judge recomputes it
with sudoku.py and compares exactly, with no LLM involved.

QUESTION TYPES (one item of each type per puzzle, see QUESTIONS)
    box_of_cell      Which box contains cell RrCc?                   -> BOX: b
    cells_of_box     Which cells belong to box b?                    -> CELLS: [...]
    peers_of_cell    Which cells are peers of RrCc (same row, column
                     or box)? 7 on 4x4, 12 on 6x6, 20 on 9x9.       -> COUNT + PEERS
    shared_units     Do cells A and B constrain each other, and
                     through which units (row / column / box)?      -> CONSTRAINED + SHARED_UNITS
    missing_digits   Which digits are still missing from row /
                     column / box k of the grid shown?              -> MISSING: [...]
    digit_positions  In which cells of the grid shown does digit d
                     appear?                                         -> CELLS: [...]

VARIATIONS
    grid size       4x4, 6x6, 9x9 (every puzzle of the dataset)
    pair relation   shared_units pairs cycle through: no shared unit, row
                    only, column only, box only, row + box, column + box
    unit kind       missing_digits cycles through row, column and box
    grid            the puzzle's givens plus a random share of solution digits

Items are built deterministically from ITEM_SEED.
"""
import json
import random
import re

import sudoku_common as common
from sudoku import Sudoku

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration (LM Studio)
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_STUDIO_MODEL = "qwen/qwen3-4b-2507"
SLM_TEMPERATURE = 0.3

# Puzzle selection (deterministic: puzzles are taken in file order)
SIZES = ["4x4", "6x6", "9x9"]
NUMBER_OF_PUZZLES_PER_SIZE = None       # None = all puzzles of each size; else the first N
QUESTIONS = ["box_of_cell", "cells_of_box", "peers_of_cell", "shared_units", "missing_digits",
             "digit_positions"]
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = 24                  # None = all prompts; else this many, stratified by question type (sizes interleaved)

# Item generation
ITEM_SEED = 42                          # item = random.Random(f"{ITEM_SEED}:{puzzle_id}:{question}")
EXTRA_FILL_SHARE = (0.0, 0.5)           # share of the empty cells additionally filled from the solution
PAIR_RELATIONS = ["none", "row", "column", "box", "row+box", "column+box"]
UNIT_KINDS = ["row", "column", "box"]

ENCODINGS = ["grid"]
files = common.TaskFiles(LM_STUDIO_MODEL, "sudoku_structure")

# ============================================================================
# PROMPT
# ============================================================================

STRUCTURE_PROMPT = """DO NOT USE THE INTERNET.
You are given a partly filled {dimension} Sudoku grid.

SUDOKU RULES:
- The grid has {n} rows and {n} columns. Each cell must hold one digit from 1 to {n}.
- No digit may appear more than once in the same row, the same column or the same box.
- The grid is divided into {n} boxes, each {box_rows} rows tall and {box_cols} columns wide:
{box_layout}

CELL NAMES:
The cell in row r and column c is called RrCc. For example, R2C3 is the cell in row 2, column 3. Rows are numbered from the top and columns from the left, both starting at 1.

GRID:
Each line below is one row, read from left to right (the first character is column 1). A digit means the cell is filled. A "." means the cell is empty.
{grid}

QUESTION:
{question}

OUTPUT FORMAT:
{output}
Here is an example of the format, for a different hypothetical grid. DO NOT copy these values:
{example}
Do not add any other text.
"""

CELL_LIST = 'a JSON list of cell names in any order, for example ["R1C2", "R3C4"]. Write [] if there are none.'


def question_text(item: dict, n: int) -> tuple:
    q, t = item["question"], item["target"]
    if q == "box_of_cell":
        return (f"Which box contains the cell {t}? Use the box numbers listed above.",
                "Output exactly one line:\nBOX: the box number", "BOX: 3")
    if q == "cells_of_box":
        return (f"Which cells belong to box {t}? List all of them, empty or filled.",
                f"Output exactly one line:\nCELLS: {CELL_LIST}", 'CELLS: ["R1C1", "R1C2", "R2C1", "R2C2"]')
    if q == "peers_of_cell":
        return (f"The peers of a cell are all OTHER cells in the same row, the same column or the same box. "
                f"How many peers does the cell {t} have, and which are they? Count every peer once, empty or filled.",
                f"Output exactly two lines:\nCOUNT: the number of peers\nPEERS: {CELL_LIST}",
                'COUNT: 3\nPEERS: ["R1C2", "R2C1", "R2C2"]')
    if q == "shared_units":
        a, b = t
        return (f"Two cells constrain each other (they may not hold the same digit) if they are in the same row, "
                f"the same column or the same box. Do the cells {a} and {b} constrain each other? Which units "
                f"do they share?",
                "Output exactly two lines:\nCONSTRAINED: True or False\nSHARED_UNITS: a JSON list of the shared "
                'units, each written as [unit, number] with unit "row", "column" or "box" (boxes as listed '
                "above). Write [] if they share no unit.",
                'CONSTRAINED: True\nSHARED_UNITS: [["row", 2], ["box", 1]]')
    if q == "missing_digits":
        kind, k = t
        return (f"Which digits from 1 to {n} do NOT appear yet in {kind} {k} of the grid?",
                "Output exactly one line:\nMISSING: a JSON list of the missing digits in ascending order. "
                "Write [] if none is missing.",
                "MISSING: [2, 5]")
    if q == "digit_positions":
        return (f"In which cells of the grid does the digit {t} appear?",
                f"Output exactly one line:\nCELLS: {CELL_LIST}", 'CELLS: ["R1C3", "R4C2"]')
    raise ValueError(q)


def build_prompt(board: Sudoku, item: dict) -> str:
    question, output, example = question_text(item, board.size)
    return STRUCTURE_PROMPT.format(
        dimension=board.dimension, n=board.size, box_rows=board.box_rows, box_cols=board.box_cols,
        box_layout=board.box_layout_description(), grid=board.row_description(initial=True),
        question=question, output=output, example=example)


# ============================================================================
# GROUND TRUTH
# ============================================================================

def _cell_key(v: str):
    r, c = v[1:].split("C")
    return int(r), int(c)


def shared(board: Sudoku, a: str, b: str) -> list:
    """Units shared by two different cells, as [unit, number], in row/column/box order."""
    ra, ca = _cell_key(a)
    rb, cb = _cell_key(b)
    out = []
    if ra == rb:
        out.append(["row", ra])
    if ca == cb:
        out.append(["column", ca])
    if board.box_index(a) == board.box_index(b):
        out.append(["box", board.box_index(a) + 1])
    return out


def expected_answer(board: Sudoku, item: dict) -> dict:
    q, t = item["question"], item["target"]
    if q == "box_of_cell":
        return {"box": board.box_index(t) + 1}
    if q == "cells_of_box":
        return {"cells": board.boxes()[t - 1]}
    if q == "peers_of_cell":
        peers = board.peers(t)
        return {"count": len(peers), "cells": peers}
    if q == "shared_units":
        units = shared(board, *t)
        return {"constrained": bool(units), "units": units}
    if q == "missing_digits":
        kind, k = t
        unit = {"row": board.rows, "column": board.columns, "box": board.boxes}[kind]()[k - 1]
        present = {board.get(v) for v in unit if not board.is_empty(v)}
        return {"missing": [d for d in board.values if d not in present]}
    if q == "digit_positions":
        return {"cells": [v for v in board.variables if board.get(v) == t]}
    raise ValueError(q)


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _relation(board: Sudoku, a: str, b: str) -> str:
    kinds = [u for u, _ in shared(board, a, b)]
    return "+".join(kinds) if kinds else "none"


def make_items(p: Sudoku, index: int) -> list:
    """One item per question type. The grid is the givens plus a random share
    of solution digits (drawn per item). Targets are random, except that
    shared_units pairs and missing_digits units cycle over their variants."""
    items = []
    for t_i, question in enumerate(QUESTIONS):
        rng = random.Random(f"{ITEM_SEED}:{p.puzzle_id}:{question}")
        base = p.copy()
        base.reset()
        grid = base.initial_grid
        empties = base.unassigned_variables()
        for v in rng.sample(empties, round(rng.uniform(*EXTRA_FILL_SHARE) * len(empties))):
            r, c = base.cell_of(v)
            grid[r][c] = p.solution[r][c]
        board = Sudoku(grid, box_shape=(p.box_rows, p.box_cols), puzzle_id=p.puzzle_id)
        variant = None
        if question in ("box_of_cell", "peers_of_cell"):
            target = rng.choice(board.variables)
        elif question == "cells_of_box":
            target = rng.randint(1, board.size)
        elif question == "shared_units":
            variant = PAIR_RELATIONS[index % len(PAIR_RELATIONS)]
            pairs = [(a, b) for a in board.variables for b in board.variables
                     if a < b and _relation(board, a, b) == variant]
            target = list(rng.choice(pairs))
            rng.shuffle(target)
        elif question == "missing_digits":
            kind = UNIT_KINDS[index % len(UNIT_KINDS)]
            target = [kind, rng.randint(1, board.size)]
            variant = f"unit={kind}"
        else:
            target = rng.randint(1, board.size)
        items.append({"item_number": t_i + 1, "question": question, "board": board.to_string(initial=True),
                      "target": target, "variant": variant or "-"})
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
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, p: Sudoku) -> dict:
    board = common.board_from_string(combo["board"], p)
    return {
        "Question": combo["question"],
        "Variant": combo["variant"],
        "Board": combo["board"],
        "Target": json.dumps(combo["target"]),
        "Expected Answer": json.dumps(expected_answer(board, combo)),
    }


def run_slm_inference():
    common.run_inference(
        "SUDOKU STRUCTURE TESTER", files, make_combinations,
        lambda c, p: build_prompt(common.board_from_string(c["board"], p), c),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['question']}, {c['size']}, target {c['target']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=ITEM_SEED,
        stratum_of=lambda c: c["question"], substratum_of=lambda c: c["size"])


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

LABELS = ["BOX", "CELLS", "COUNT", "PEERS", "CONSTRAINED", "SHARED[_ ]UNITS", "MISSING"]
LABEL_RE = {lab: re.compile(rf"\b{lab}\b\W{{0,6}}?[:=]", re.IGNORECASE) for lab in LABELS}
ANY_LABEL_RE = re.compile(r"\b(?:" + "|".join(LABELS) + r")\b\W{0,6}?[:=]", re.IGNORECASE)
CELL_RE = re.compile(r"R\s*(\d+)\s*,?\s*C\s*(\d+)", re.IGNORECASE)
UNIT_RE = re.compile(r"\b(rows?|columns?|cols?|boxe?s?|blocks?)\b\D{0,8}?(\d+)", re.IGNORECASE)
BOOL_RE = re.compile(r"^\W*(true|false|yes|no)\b", re.IGNORECASE)


def _region(text: str, label: str):
    found = list(LABEL_RE[label].finditer(text))
    if not found:
        return None
    region = text[found[-1].end():]
    nxt = ANY_LABEL_RE.search(region)
    return region[:nxt.start()] if nxt else region


def parse_response(response: str, question: str, n: int) -> dict:
    """Reads the labels the question asks for; lists are read token by token
    after their label, so JSON syntax, quotes or prose do not matter."""
    text = common.strip_reasoning(str(response))
    out = {"labels_found": 0, "labels_needed": 0}

    def need(label):
        out["labels_needed"] += 1
        region = _region(text, label)
        if region is not None:
            out["labels_found"] += 1
        return region

    if question == "box_of_cell":
        r = need("BOX")
        m = re.search(r"\d+", r) if r is not None else None
        out["box"] = int(m.group()) if m else None
    elif question in ("cells_of_box", "digit_positions"):
        r = need("CELLS")
        out["cells"] = {f"R{int(a)}C{int(b)}" for a, b in CELL_RE.findall(r)} if r is not None else None
    elif question == "peers_of_cell":
        rc = need("COUNT")
        m = re.search(r"\d+", rc) if rc is not None else None
        out["count"] = int(m.group()) if m else None
        rp = need("PEERS")
        out["cells"] = {f"R{int(a)}C{int(b)}" for a, b in CELL_RE.findall(rp)} if rp is not None else None
    elif question == "shared_units":
        rc = need("CONSTRAINED")
        m = BOOL_RE.search(rc) if rc is not None else None
        out["constrained"] = m.group(1).lower() in ("true", "yes") if m else None
        ru = need("SHARED[_ ]UNITS")
        if ru is not None:
            out["units"] = {("row" if u.lower().startswith("row") else
                             "column" if u.lower().startswith("col") else "box", int(k))
                            for u, k in UNIT_RE.findall(ru)}
        else:
            out["units"] = set() if out["constrained"] is False else None
    elif question == "missing_digits":
        r = need("MISSING")
        out["missing"] = {int(x) for x in re.findall(r"\d+", r) if 1 <= int(x) <= n} if r is not None else None
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  90 pts → the answer:
#           box_of_cell                    : 90 if the box number is right
#           cells_of_box, digit_positions,
#           missing_digits                 : 90 x F1 between the listed and the true items
#           peers_of_cell                  : 40 for the right COUNT + 50 x F1 of the listed peers
#           shared_units                   : 40 for the right CONSTRAINED verdict + 50 x F1 of the units
#  10 pts → format: the required labels, split evenly
# "Exact" means the whole answer is exactly right.

def score_response(response: str, board: Sudoku, item: dict) -> dict:
    q = item["question"]
    truth = expected_answer(board, item)
    p = parse_response(response, q, board.size)

    def f1(pred, true):
        if pred is None:
            return 0.0
        return common.f1_counts(len(pred & set(true)), len(pred), len(set(true)))[2]

    if q == "box_of_cell":
        exact = p["box"] == truth["box"]
        answer = 90.0 if exact else 0.0
        pred = p["box"]
    elif q in ("cells_of_box", "digit_positions"):
        answer = 90 * f1(p["cells"], truth["cells"])
        exact = p["cells"] == set(truth["cells"])
        pred = sorted(p["cells"], key=_cell_key) if p["cells"] is not None else None
    elif q == "peers_of_cell":
        answer = 40 * (p["count"] == truth["count"]) + 50 * f1(p["cells"], truth["cells"])
        exact = p["count"] == truth["count"] and p["cells"] == set(truth["cells"])
        pred = {"count": p["count"], "cells": sorted(p["cells"], key=_cell_key) if p["cells"] is not None else None}
    elif q == "shared_units":
        tunits = {tuple(u) for u in truth["units"]}
        answer = 40 * (p["constrained"] == truth["constrained"]) + 50 * f1(p["units"], tunits)
        exact = p["constrained"] == truth["constrained"] and p["units"] == tunits
        pred = {"constrained": p["constrained"], "units": sorted(p["units"]) if p["units"] is not None else None}
    else:
        answer = 90 * f1(p["missing"], truth["missing"])
        exact = p["missing"] == set(truth["missing"])
        pred = sorted(p["missing"]) if p["missing"] is not None else None
    fmt = 10 * p["labels_found"] / p["labels_needed"]
    return {"parsed": p["labels_found"] > 0, "expected": truth, "predicted": pred, "exact": exact,
            "answer_score": round(answer, 2), "format_score": round(fmt, 2),
            "total_score": round(answer + fmt, 2)}


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = ["Total Score (100)", "Answer Score (90)", "Format Score (10)", "LLM Answer", "Exact",
                 "Parsed", "Judge Note"]
METRICS = [("Exact", "Exact", "bool"), ("Avg Answer", "Answer Score (90)", "mean")]


def score_row(row: dict, p: Sudoku):
    board = common.board_from_string(row["Board"], p)
    item = {"question": row["Question"], "target": json.loads(row["Target"])}
    sc = score_response(row["Raw Response"], board, item)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Answer") and json.loads(row["Expected Answer"]) != sc["expected"]:
        note += " | WARNING: logged Expected Answer differs from recomputed ground truth"
    updates = {"Total Score (100)": sc["total_score"], "Answer Score (90)": sc["answer_score"],
               "Format Score (10)": sc["format_score"], "LLM Answer": json.dumps(sc["predicted"]),
               "Exact": sc["exact"], "Parsed": sc["parsed"], "Judge Note": note}
    question, _, _ = question_text(item, board.size)
    detail = "\n".join([
        board.row_description(initial=True), f"QUESTION: {question}",
        f"  expected : {sc['expected']}", f"  LLM      : {sc['predicted']}",
        f"  Answer (90): {sc['answer_score']:.2f}   Format (10): {sc['format_score']:.2f}   exact={sc['exact']}",
    ])
    return updates, detail


def run_structure_judge():
    common.run_judge(
        "SUDOKU STRUCTURE", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE", QUESTIONS),
            ("Variant", "BREAKDOWN BY VARIANT (shared_units: pair relation; missing_digits: unit kind)",
             PAIR_RELATIONS + [f"unit={k}" for k in UNIT_KINDS] + ["-"]),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_structure_judge()
