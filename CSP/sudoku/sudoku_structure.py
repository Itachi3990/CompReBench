"""Sudoku structure questions: does the SLM understand the grid's layout and
constraint structure, separately from any reasoning?

Every answer is a number, a True/False or a list, so the judge recomputes it
with sudoku.py and compares exactly, with no LLM involved.

QUESTION TYPES (one item of each type per puzzle, see QUESTIONS; 4 x 150 = 600 items)
    cells_of_box     Which cells belong to box b?                    -> CELLS: [...]
    peers_of_cell    Which cells are peers of RrCc (same row, column
                     or box)? 7 on 4x4, 12 on 6x6, 20 on 9x9.       -> COUNT + PEERS
    shared_units     Do cells A and B constrain each other, and
                     through which units (row / column / box)?      -> CONSTRAINED + SHARED_UNITS
    missing_digits   Which digits are still missing from row /
                     column / box k of the grid shown?              -> MISSING: [...]

    Two earlier types were dropped to keep the task at 600 prompts: box_of_cell
    (covered by cells_of_box) and digit_positions (covered by missing_digits).
    Their scoring code is kept, so CSVs logged with them still judge.

VARIATIONS
    grid size       4x4, 6x6, 9x9 (every puzzle of the dataset)
    pair relation   shared_units pairs: half share no unit (alternating
                    "none_near", boxes in the same band, and "none_far"), half
                    share one: row, column, box, row + box, column + box
                    (PAIR_RELATIONS), so CONSTRAINED is True / False 50/50
    unit kind       missing_digits cycles through row, column and box
    grid            the puzzle's givens plus a random share of solution digits

BIAS CONTROLS
    Targets         the asked box / cell / unit number cycles over the
                    grid, so no region or number is favored.
    Example         the format example's values are drawn per item and never
                    equal the true answer, so copying it can never score.
    The judge adds "Target Position" and "Answer Size" columns and a
    breakdown by each.

Items are built deterministically from ITEM_SEED.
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
QUESTIONS = ["cells_of_box", "peers_of_cell", "shared_units", "missing_digits"]
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by question type (sizes interleaved)

# Item generation
ITEM_SEED = 42                          # item = random.Random(f"{ITEM_SEED}:{puzzle_id}:{question}")
EXTRA_FILL_SHARE = (0.0, 0.5)           # share of the empty cells additionally filled from the solution
# shared_units: half of the pairs share NO unit (answer False), so "always True" cannot score well.
# The unconstrained pairs alternate between "near" (boxes side by side or one above the other)
# and "far" (boxes in a different band both ways).
PAIR_RELATIONS = ["none", "row", "none", "column", "none", "box", "none", "row+box", "none", "column+box"]
NONE_KINDS = ["none_near", "none_far"]
UNIT_KINDS = ["row", "column", "box"]
VARIANTS = NONE_KINDS + ["row", "column", "box", "row+box", "column+box"] + [f"unit={k}" for k in UNIT_KINDS]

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
{explain}{output}
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical grid. DO NOT copy these values:
{example}
Do not write anything after the answer.
{closing}"""

CELL_LIST = 'a JSON list of cell names in any order, for example ["R1C2", "R3C4"]. Write [] if there are none.'


def question_text(item: dict, n: int) -> tuple:
    q, t = item["question"], item["target"]
    if q == "box_of_cell":
        return (f"Which box contains the cell {t}? Use the box numbers listed above.",
                "The answer is exactly one line:\nBOX: the box number", "BOX: 3")
    if q == "cells_of_box":
        return (f"Which cells belong to box {t}? List all of them, empty or filled.",
                f"The answer is exactly one line:\nCELLS: {CELL_LIST}", 'CELLS: ["R1C1", "R1C2", "R2C1", "R2C2"]')
    if q == "peers_of_cell":
        return (f"The peers of a cell are all OTHER cells in the same row, the same column or the same box. "
                f"How many peers does the cell {t} have, and which are they? Count every peer once, empty or filled.",
                f"The answer is exactly two lines:\nCOUNT: the number of peers\nPEERS: {CELL_LIST}",
                'COUNT: 3\nPEERS: ["R1C2", "R2C1", "R2C2"]')
    if q == "shared_units":
        a, b = t
        return (f"Two cells constrain each other (they may not hold the same digit) if they are in the same row, "
                f"the same column or the same box. Do the cells {a} and {b} constrain each other? Which units "
                f"do they share?",
                "The answer is exactly two lines:\nCONSTRAINED: True or False\nSHARED_UNITS: a JSON list of the shared "
                'units, each written as [unit, number] with unit "row", "column" or "box" (boxes as listed '
                "above). Write [] if they share no unit.",
                'CONSTRAINED: True\nSHARED_UNITS: [["row", 2], ["box", 1]]')
    if q == "missing_digits":
        kind, k = t
        return (f"Which digits from 1 to {n} do NOT appear yet in {kind} {k} of the grid?",
                "The answer is exactly one line:\nMISSING: a JSON list of the missing digits in ascending order. "
                "Write [] if none is missing.",
                "MISSING: [2, 5]")
    if q == "digit_positions":
        return (f"In which cells of the grid does the digit {t} appear?",
                f"The answer is exactly one line:\nCELLS: {CELL_LIST}", 'CELLS: ["R1C3", "R4C2"]')
    raise ValueError(q)


def build_prompt(board: Sudoku, item: dict) -> str:
    """``item["example"]`` (if present) replaces the default format example."""
    question, output, example = question_text(item, board.size)
    example = item.get("example") or example
    return STRUCTURE_PROMPT.format(explain=af.explain(af.sudoku_sentences(board.size)), closing=af.closing(af.sudoku_sentences(board.size)),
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
    """"row", "box", "row+box", ... or, for cells sharing no unit, "none_near"
    (their boxes are in the same band of boxes) or "none_far"."""
    kinds = [u for u, _ in shared(board, a, b)]
    if kinds:
        return "+".join(kinds)
    (ra, ca), (rb, cb) = _cell_key(a), _cell_key(b)
    same_band = (ra - 1) // board.box_rows == (rb - 1) // board.box_rows or \
                (ca - 1) // board.box_cols == (cb - 1) // board.box_cols
    return "none_near" if same_band else "none_far"


def _example(board: Sudoku, item: dict, rng: random.Random) -> str:
    """A format example for this item whose values are NOT the true answer."""
    n, q = board.size, item["question"]
    truth = expected_answer(board, item)
    cells = board.variables
    while True:
        if q == "box_of_cell":
            ex = {"box": rng.randint(1, n)}
            text = f"BOX: {ex['box']}"
        elif q in ("cells_of_box", "digit_positions"):
            ex = {"cells": sorted(rng.sample(cells, rng.choice([2, 3])), key=_cell_key)}
            text = "CELLS: " + json.dumps(ex["cells"])
        elif q == "peers_of_cell":
            k = rng.choice([2, 3, 4])
            ex = {"count": k, "cells": sorted(rng.sample(cells, k), key=_cell_key)}
            text = f"COUNT: {k}\nPEERS: " + json.dumps(ex["cells"])
        elif q == "shared_units":
            units = [[u, rng.randint(1, n)] for u in ("row", "column", "box") if rng.random() < 0.4]
            ex = {"constrained": bool(units), "units": units}
            text = f"CONSTRAINED: {bool(units)}\nSHARED_UNITS: " + json.dumps(units)
        else:
            ex = {"missing": sorted(rng.sample(range(1, n + 1), rng.choice([1, 2, 3])))}
            text = "MISSING: " + json.dumps(ex["missing"])
        if ex != truth:
            return text


def target_position(board: Sudoku, item: dict) -> str:
    """Where the question points: the box of the target cell(s), the unit, or the digit."""
    q, t = item["question"], item["target"]
    if q in ("box_of_cell", "peers_of_cell"):
        return f"box {board.box_index(t) + 1}"
    if q == "cells_of_box":
        return f"box {t}"
    if q == "shared_units":
        return _relation(board, *t)
    if q == "missing_digits":
        return f"{t[0]} {t[1]}"
    return f"digit {t}"


def answer_size(truth: dict) -> str:
    """Length of the list the model must write, as a difficulty bucket."""
    for key in ("cells", "units", "missing"):
        if key in truth:
            k = len(truth[key])
            return "0" if k == 0 else "1-2" if k <= 2 else "3-5" if k <= 5 else "6+"
    return "-"


def make_items(p: Sudoku, index: int) -> list:
    """One item per question type. The grid is the givens plus a random share
    of solution digits (drawn per item). Targets are balanced by cycling over
    the puzzles of a size (``index`` = position among them):
      peers_of_cell              : the box of the target cell cycles 1 .. n
      cells_of_box               : the box cycles 1 .. n
      shared_units               : PAIR_RELATIONS (half of the pairs share no unit)
      missing_digits             : the unit kind cycles row / column / box and the
                                   unit number cycles 1 .. n
    The format example of every item gets random values that are not its answer."""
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
        n = board.size
        if question in ("box_of_cell", "peers_of_cell"):
            box = 1 + (index + (0 if question == "box_of_cell" else n // 2)) % n
            target = rng.choice(board.boxes()[box - 1])
        elif question == "cells_of_box":
            target = 1 + (index + 1) % n
        elif question == "shared_units":
            variant = PAIR_RELATIONS[index % len(PAIR_RELATIONS)]
            if variant == "none":                     # the k-th unconstrained pair is near, then far, ...
                nones_before = sum(1 for i in range(index) if PAIR_RELATIONS[i % len(PAIR_RELATIONS)] == "none")
                variant = NONE_KINDS[nones_before % 2]
            pairs = [(a, b) for a in board.variables for b in board.variables
                     if a < b and _relation(board, a, b) == variant]
            target = list(rng.choice(pairs))
            rng.shuffle(target)
        elif question == "missing_digits":
            kind = UNIT_KINDS[index % len(UNIT_KINDS)]
            target = [kind, 1 + (index // len(UNIT_KINDS)) % n]
            variant = f"unit={kind}"
        else:
            target = 1 + (index + 2) % n
        item = {"item_number": t_i + 1, "question": question, "board": board.to_string(initial=True),
                "target": target, "variant": variant or "-"}
        item["example"] = _example(board, item, random.Random(f"{ITEM_SEED}:{p.puzzle_id}:{question}:example"))
        items.append(item)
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
        "Example Values": combo.get("example", ""),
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

    def single(label):
        """For a question with ONE labelled line: if the label is missing but the model wrote its
        answer after FINAL ANSWER, read that bare answer (nothing else it could mean). Questions
        with two labelled lines keep the strict rule, since a bare value would be ambiguous."""
        region = need(label)
        if region is None:
            bare = af.bare_answer(str(response))
            if bare is not None:
                out["labels_found"] += 1
                out["bare"] = True
                return bare
        return region

    if question == "box_of_cell":
        r = single("BOX")
        m = re.search(r"\d+", r) if r is not None else None
        out["box"] = int(m.group()) if m else None
    elif question in ("cells_of_box", "digit_positions"):
        r = single("CELLS")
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
        r = single("MISSING")
        out["missing"] = {int(x) for x in re.findall(r"\d+", r) if 1 <= int(x) <= n} if r is not None else None
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  100 pts → the answer:
#           box_of_cell                    : 100 if the box number is right
#           cells_of_box, digit_positions,
#           missing_digits                 : 100 x F1 between the listed and the true items
#           peers_of_cell                  : 40 for the right COUNT + 60 x F1 of the listed peers
#           shared_units                   : 40 for the right CONSTRAINED verdict + 60 x F1 of the units
#  not scored → format check: the required labels, split evenly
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
        answer = 100.0 if exact else 0.0
        pred = p["box"]
    elif q in ("cells_of_box", "digit_positions"):
        answer = 100 * f1(p["cells"], truth["cells"])
        exact = p["cells"] == set(truth["cells"])
        pred = sorted(p["cells"], key=_cell_key) if p["cells"] is not None else None
    elif q == "peers_of_cell":
        answer = 40 * (p["count"] == truth["count"]) + 60 * f1(p["cells"], truth["cells"])
        exact = p["count"] == truth["count"] and p["cells"] == set(truth["cells"])
        pred = {"count": p["count"], "cells": sorted(p["cells"], key=_cell_key) if p["cells"] is not None else None}
    elif q == "shared_units":
        tunits = {tuple(u) for u in truth["units"]}
        answer = 40 * (p["constrained"] == truth["constrained"]) + 60 * f1(p["units"], tunits)
        exact = p["constrained"] == truth["constrained"] and p["units"] == tunits
        pred = {"constrained": p["constrained"], "units": sorted(p["units"]) if p["units"] is not None else None}
    else:
        answer = 100 * f1(p["missing"], truth["missing"])
        exact = p["missing"] == set(truth["missing"])
        pred = sorted(p["missing"]) if p["missing"] is not None else None
    fmt = 10 * p["labels_found"] / p["labels_needed"]
    return {"parsed": p["labels_found"] > 0, "bare": bool(p.get("bare")), "expected": truth, "predicted": pred, "exact": exact,
            "answer_score": round(answer, 2), "format_score": round(fmt, 2),
            "total_score": round(answer , 2)}


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = ["Total Score (100)", "Answer Score (100)", "Format Check (0-10, not scored)", "LLM Answer", "Exact",
                 "Target Position", "Answer Size", "Parsed", "Judge Note"]
METRICS = [("Exact", "Exact", "bool"), ("Avg Answer", "Answer Score (100)", "mean")]


def score_row(row: dict, p: Sudoku):
    board = common.board_from_string(row["Board"], p)
    item = {"question": row["Question"], "target": json.loads(row["Target"])}
    sc = score_response(row["Raw Response"], board, item)
    note = "ok" if sc["parsed"] else "could not parse response"
    if sc["bare"]:
        note = "ok (label missing: read the bare answer after FINAL ANSWER)"
    if row.get("Expected Answer") and json.loads(row["Expected Answer"]) != sc["expected"]:
        note += " | WARNING: logged Expected Answer differs from recomputed ground truth"
    updates = {"Total Score (100)": sc["total_score"], "Answer Score (100)": sc["answer_score"],
               "Format Check (0-10, not scored)": sc["format_score"], "LLM Answer": json.dumps(sc["predicted"]),
               "Exact": sc["exact"], "Target Position": target_position(board, item),
               "Answer Size": answer_size(sc["expected"]), "Parsed": sc["parsed"], "Judge Note": note}
    question, _, _ = question_text(item, board.size)
    detail = "\n".join([
        board.row_description(initial=True), f"QUESTION: {question}",
        f"  expected : {sc['expected']}", f"  LLM      : {sc['predicted']}",
        f"  Answer (100): {sc['answer_score']:.2f}   Format check (0-10, not scored): {sc['format_score']:.2f}   exact={sc['exact']}",
    ])
    return updates, detail


def run_structure_judge():
    common.run_judge(
        "SUDOKU STRUCTURE", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("Question", "BREAKDOWN BY QUESTION TYPE", QUESTIONS),
            ("Variant", "BREAKDOWN BY VARIANT (shared_units: pair relation; missing_digits: unit kind)",
             VARIANTS + ["-"]),
            ("Target Position", "BREAKDOWN BY TARGET POSITION (box of the target cell, the unit, the digit, "
             "or the pair relation)",
             [f"box {b}" for b in range(1, 10)] + [f"{u} {k}" for u in UNIT_KINDS for k in range(1, 10)]
             + [f"digit {d}" for d in range(1, 10)] + NONE_KINDS),
            ("Answer Size", "BREAKDOWN BY TARGET DIFFICULTY (number of items in the correct list)",
             ["0", "1-2", "3-5", "6+", "-"]),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_structure_judge()
