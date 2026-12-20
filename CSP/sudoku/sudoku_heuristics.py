"""Sudoku variable / value ordering heuristics (MRV and LCV).

For every puzzle, STATES_PER_PUZZLE items are built. An item is a grid: the
puzzle's givens plus a random share of further cells filled from the solution
(so every empty cell keeps at least its solution digit as a candidate). The SLM must:

  PART 1 (MRV) name the empty cell that the Minimum Remaining Values heuristic
         fills next;
  PART 2 (LCV) order the candidates of a GIVEN empty cell by the Least
         Constraining Value heuristic.

Why each part has exactly one correct answer: the prompt fixes every tie-break.
  MRV: fewest candidates -> then most empty peers (cells in the same row,
       column or box) -> then the first cell in reading order (row by row,
       left to right). The last rule never ties.
  LCV: candidates sorted by how many empty peers also have that digit as a
       candidate (they would lose it), smallest first; equal counts in
       ascending digit order.

The LCV cell is never the MRV answer, so part 2 does not reveal part 1. Items
are built so the three MRV tie situations (unique fewest / decided by empty
peers / decided by reading order) appear about equally often, and so the LCV
counts are not all equal whenever possible. The judge recomputes both answers
and compares exactly, with no LLM involved.

BIAS CONTROLS
    LCV cell     cycles over candidate counts (2 / 3 / 4+) and over the boxes,
                 so its difficulty and its place in the grid are balanced
                 (4x4 grids rarely have a 4+ cell, so they fall back).
    Part order   half the items ask LCV first, half MRV first (PART_ORDERS).
    Example      the format example's values are drawn per item and never
                 equal the true answers, so copying it can never score.
    The judge adds "LCV Cell Candidates" and "LCV Cell Box" columns and
    breakdowns by them and by Part Order.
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
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by size and MRV tie

# Item generation
STATES_PER_PUZZLE = 2
STATE_SEED = 42                         # item j uses random.Random(f"{STATE_SEED}:{puzzle_id}:{j}")
EXTRA_FILL_SHARE = (0.0, 0.5)           # share of the empty cells additionally filled from the solution
MRV_TIE_CYCLE = ["none", "degree", "reading_order"]
LCV_SIZE_CYCLE = ["2", "3", "4+"]       # wanted number of candidates of the LCV cell, cycled over items
PART_ORDERS = ["mrv_first", "lcv_first"]  # the two items of a puzzle get different part orders
STATE_TRIES = 300

ENCODINGS = ["grid"]
files = common.TaskFiles(LM_STUDIO_MODEL, "sudoku_heuristics")

# ============================================================================
# PROMPT
# ============================================================================

HEURISTICS_PROMPT = """DO NOT USE THE INTERNET.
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

DEFINITIONS:
- The peers of a cell are the other cells in the same row, the same column or the same box.
- The candidates of an empty cell are the digits from 1 to {n} that no filled peer holds.

YOUR TASK has two parts. The two parts are independent: answer each one on its own. Do not fill any cell and do not try to solve the puzzle.

{parts}

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
{format_lines}
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical grid. DO NOT copy these values:
{example_lines}
Do not write anything after the answer.
{closing}"""

MRV_PART = """PART {k} (MRV, minimum remaining values): find the empty cell that should be filled next.
1. Choose the empty cell with the fewest candidates.
2. If several empty cells are tied, choose among them the one with the most EMPTY peers.
3. If they are still tied, choose the one that comes first in reading order (row 1 from left to right, then row 2, and so on)."""

LCV_PART = """PART {k} (LCV, least constraining value): order the candidates of cell {lcv_cell}.
1. For each candidate d of {lcv_cell}, count the empty peers of {lcv_cell} that also have d as a candidate. (These peers would lose d if {lcv_cell} took it.)
2. List the candidates of {lcv_cell} from the smallest count to the largest count.
3. If two or more candidates have the same count (a tie), put the smaller digit first."""

DEFAULT_EXAMPLE = {"mrv": "R3C1", "lcv": [2, 1]}


def build_prompt(board: Sudoku, lcv_cell: str, part_order: str = "mrv_first", example: dict = None) -> str:
    """``part_order`` is "mrv_first" or "lcv_first"; ``example`` holds the
    values shown in the format example ({"mrv": cell, "lcv": [digits]})."""
    ex = example or DEFAULT_EXAMPLE
    mrv_k, lcv_k = (1, 2) if part_order == "mrv_first" else (2, 1)
    mrv = (MRV_PART.format(k=mrv_k),
           f"MRV_CELL: the cell you chose in part {mrv_k}", f"MRV_CELL: {ex['mrv']}")
    lcv = (LCV_PART.format(k=lcv_k, lcv_cell=lcv_cell),
           f"LCV_ORDER: a JSON list of the candidates of {lcv_cell}, in the order of part {lcv_k}",
           f"LCV_ORDER: {json.dumps(ex['lcv'])}")
    first, second = (mrv, lcv) if part_order == "mrv_first" else (lcv, mrv)
    return HEURISTICS_PROMPT.format(explain=af.explain(af.sudoku_sentences(board.size)), closing=af.closing(af.sudoku_sentences(board.size)),
        dimension=board.dimension, n=board.size, box_rows=board.box_rows, box_cols=board.box_cols,
        box_layout=board.box_layout_description(), grid=board.row_description(initial=True),
        parts=first[0] + "\n\n" + second[0], format_lines=first[1] + "\n" + second[1],
        example_lines=first[2] + "\n" + second[2])


# ============================================================================
# GROUND TRUTH
# ============================================================================

def mrv_choice(board: Sudoku) -> dict:
    """{"cell", "remaining", "tie_break"}: tie_break says which rule decided
    ("none" = unique fewest, "degree" = most empty peers, "reading_order")."""
    empties = board.unassigned_variables()                       # reading order
    size = {v: len(board.domain(v)) for v in empties}
    fewest = min(size.values())
    tier1 = [v for v in empties if size[v] == fewest]
    if len(tier1) == 1:
        return {"cell": tier1[0], "remaining": fewest, "tie_break": "none"}
    free = {v: sum(board.is_empty(p) for p in board.peers(v)) for v in tier1}
    most = max(free.values())
    tier2 = [v for v in tier1 if free[v] == most]
    return {"cell": tier2[0], "remaining": fewest,
            "tie_break": "degree" if len(tier2) == 1 else "reading_order"}


def lcv_order(board: Sudoku, cell: str) -> dict:
    """{"order", "counts", "informative"} for the candidates of ``cell``."""
    cands = board.domain(cell)
    empty_peers = [p for p in board.peers(cell) if board.is_empty(p)]
    peer_dom = {p: set(board.domain(p)) for p in empty_peers}
    counts = {d: sum(d in peer_dom[p] for p in empty_peers) for d in cands}
    order = sorted(cands, key=lambda d: (counts[d], d))
    return {"order": order, "counts": counts, "informative": len(set(counts.values())) > 1}


def expected_answers(board: Sudoku, lcv_cell: str) -> dict:
    return {"mrv": mrv_choice(board), "lcv": lcv_order(board, lcv_cell)}


# ============================================================================
# ITEM GENERATION
# ============================================================================

def size_bucket(k: int) -> str:
    """Candidate count of the LCV cell as a difficulty bucket: "2", "3" or "4+"."""
    return "2" if k <= 2 else "3" if k == 3 else "4+"


def box_of(board: Sudoku, cell: str) -> int:
    """Box number of a cell (boxes numbered row by row, starting at 1)."""
    r, c = board.cell_of(cell)
    return (r // board.box_rows) * (board.size // board.box_cols) + c // board.box_cols + 1


def _pick_lcv_cell(board: Sudoku, options: list, want_size: str, want_box: int, rng: random.Random):
    """The LCV cell among ``options``, preferring (in this order) an informative
    cell, the wanted candidate count, the wanted box. Returns (cell, key)."""
    groups = {}
    for v in options:
        key = (size_bucket(len(board.domain(v))) == want_size, box_of(board, v) == want_box)
        groups.setdefault(key, []).append(v)
    for key in sorted(groups, reverse=True):
        informative = [v for v in groups[key] if lcv_order(board, v)["informative"]]
        if informative:
            return rng.choice(informative), (True,) + key
    key = max(groups)
    return rng.choice(groups[key]), (False,) + key


def _example(n: int, exclude_cells: set, true_order: list, rng: random.Random) -> dict:
    """Values for the format example that are NOT the true answers."""
    cells = [f"R{r}C{c}" for r in range(1, n + 1) for c in range(1, n + 1) if f"R{r}C{c}" not in exclude_cells]
    while True:
        order = rng.sample(range(1, n + 1), rng.choice([2, 3]))
        if order != true_order:
            return {"mrv": rng.choice(cells), "lcv": order}


def make_items(p: Sudoku, index: int) -> list:
    """STATES_PER_PUZZLE items, deterministically.

    Targets cycle over the items, so they stay balanced:
      * the MRV tie situation (MRV_TIE_CYCLE),
      * the LCV cell's number of candidates (LCV_SIZE_CYCLE) and its box (1 .. n),
      * the order of the two parts (PART_ORDERS; the two items of a puzzle differ).
    Up to STATE_TRIES random states are tried; the first that meets every target
    with an informative LCV cell is used, else the best one found. The format
    example gets random values that differ from the true answers.

    Returns dicts with item_number, board (row-major string), filled, lcv_cell,
    target_tie, target_size, target_box, part_order, example."""
    sol = p.solution
    items = []
    for j in range(1, STATES_PER_PUZZLE + 1):
        slot = index * STATES_PER_PUZZLE + j - 1
        target = MRV_TIE_CYCLE[slot % len(MRV_TIE_CYCLE)]
        want_size = LCV_SIZE_CYCLE[slot % len(LCV_SIZE_CYCLE)]
        want_box = 1 + (slot // len(LCV_SIZE_CYCLE)) % p.size
        rng = random.Random(f"{STATE_SEED}:{p.puzzle_id}:{j}")
        best, best_rank = None, None
        for _ in range(STATE_TRIES):
            base = p.copy()
            base.reset()
            empties = base.unassigned_variables()
            k = round(rng.uniform(*EXTRA_FILL_SHARE) * len(empties))
            k = min(k, len(empties) - 3)
            grid = [row[:] for row in base.initial_grid]
            for v in rng.sample(empties, max(0, k)):
                r, c = base.cell_of(v)
                grid[r][c] = sol[r][c]
            board = Sudoku(grid, box_shape=(p.box_rows, p.box_cols), puzzle_id=p.puzzle_id)
            mrv = mrv_choice(board)
            options = [v for v in board.unassigned_variables()
                       if v != mrv["cell"] and len(board.domain(v)) >= 2
                       and any(board.is_empty(x) for x in board.peers(v))]
            if not options:
                continue
            lcv_cell, key = _pick_lcv_cell(board, options, want_size, want_box, rng)
            rank = (mrv["tie_break"] == target,) + key
            if best_rank is None or rank > best_rank:
                best, best_rank = (board, lcv_cell), rank
            if all(rank):
                break
        board, lcv_cell = best
        truth = expected_answers(board, lcv_cell)
        ex_rng = random.Random(f"{STATE_SEED}:{p.puzzle_id}:{j}:example")
        items.append({"item_number": j, "board": board.to_string(initial=True),
                      "filled": board.pre_assigned_count, "lcv_cell": lcv_cell, "target_tie": target,
                      "target_size": want_size, "target_box": want_box,
                      "part_order": PART_ORDERS[(index + j) % 2],
                      "example": _example(p.size, {truth["mrv"]["cell"], lcv_cell}, truth["lcv"]["order"], ex_rng)})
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
            board = common.board_from_string(it["board"], p)
            items.append({"puzzle_id": p.puzzle_id, "size": p.dimension, **it,
                          "tie": mrv_choice(board)["tie_break"]})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, p: Sudoku) -> dict:
    board = common.board_from_string(combo["board"], p)
    exp = expected_answers(board, combo["lcv_cell"])
    return {
        "Board": combo["board"],
        "Filled Cells": combo["filled"],
        "LCV Cell": combo["lcv_cell"],
        "Expected MRV Cell": exp["mrv"]["cell"],
        "MRV Remaining": exp["mrv"]["remaining"],
        "MRV Tie Break": exp["mrv"]["tie_break"],
        "Expected LCV Order": json.dumps(exp["lcv"]["order"]),
        "LCV Counts": json.dumps(exp["lcv"]["counts"]),
        "LCV Informative": exp["lcv"]["informative"],
        "Part Order": combo.get("part_order", "mrv_first"),
        "Example Values": json.dumps(combo.get("example") or DEFAULT_EXAMPLE),
    }


def run_slm_inference():
    common.run_inference(
        "SUDOKU HEURISTICS (MRV / LCV) TESTER", files, make_combinations,
        lambda c, p: build_prompt(common.board_from_string(c["board"], p), c["lcv_cell"],
                                  c.get("part_order", "mrv_first"), c.get("example")),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['size']}, {c['filled']} filled, LCV cell {c['lcv_cell']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=STATE_SEED,
        stratum_of=lambda c: c["size"], substratum_of=lambda c: c["tie"])


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

MRV_RE = re.compile(r"\bMRV(?:[_ ]?CELL)?\b\W{0,6}?[:=][^\n\w]{0,8}R\s*(\d+)\s*,?\s*C\s*(\d+)", re.IGNORECASE)
LCV_LABEL_RE = re.compile(r"\bLCV(?:[_ ]?ORDER)?\b\W{0,6}?[:=]", re.IGNORECASE)


def parse_response(response: str) -> dict:
    """MRV: the last "MRV_CELL: RrCc" (any case, quotes, markdown, "R3 C5").
    LCV: the digits after the last "LCV_ORDER:" label, up to the end of that
    line (or of the list if it spans lines). A repeated digit counts once and
    makes the list unclean."""
    text = common.strip_reasoning(str(response))
    out = {"mrv": None, "lcv": None, "mrv_label": False, "lcv_label": False, "lcv_clean": False}
    m = list(MRV_RE.finditer(text))
    if m:
        out["mrv_label"] = True
        out["mrv"] = f"R{int(m[-1].group(1))}C{int(m[-1].group(2))}"
    labels = list(LCV_LABEL_RE.finditer(text))
    if labels:
        out["lcv_label"] = True
        region = text[labels[-1].end():]
        nxt = MRV_RE.search(region)
        if nxt:
            region = region[:nxt.start()]
        stripped = region.lstrip()
        if stripped.startswith("[") and "]" in stripped:
            region = stripped[:stripped.index("]") + 1]
        else:
            region = stripped.split("\n", 1)[0]
        digits = [int(x) for x in re.findall(r"\d+", region)]
        order = list(dict.fromkeys(digits))
        out["lcv"] = order
        out["lcv_clean"] = len(order) == len(digits)
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → MRV cell   : exactly the cell chosen by the three MRV rules
#  50 pts → LCV order  : exactly right = 50; otherwise 20 x Jaccard similarity between the
#                        listed and the true candidates + 30 x the share of candidate pairs
#                        (from the true order) in the same relative order in the answer
#  not scored → format check     : 5 for an MRV_CELL line, 5 for an LCV_ORDER line without repeats

def score_response(response: str, board: Sudoku, lcv_cell: str) -> dict:
    exp = expected_answers(board, lcv_cell)
    true_mrv, true_order = exp["mrv"]["cell"], exp["lcv"]["order"]
    p = parse_response(response)
    pred = p["lcv"] or []
    pset, tset = set(pred), set(true_order)
    jaccard = len(pset & tset) / len(pset | tset) if pset | tset else 0.0
    pairs = [(a, b) for i, a in enumerate(true_order) for b in true_order[i + 1:]]
    pos = {d: i for i, d in enumerate(pred)}
    in_order = sum(a in pos and b in pos and pos[a] < pos[b] for a, b in pairs)
    share = in_order / len(pairs) if pairs else float(pred == true_order)
    exact = pred == true_order
    res = {
        "parsed": p["mrv"] is not None or p["lcv"] is not None,
        "mrv": p["mrv"], "expected_mrv": true_mrv, "mrv_correct": p["mrv"] == true_mrv,
        "mrv_tie_break": exp["mrv"]["tie_break"], "mrv_remaining": exp["mrv"]["remaining"],
        "lcv": p["lcv"], "expected_lcv": true_order, "lcv_exact": exact,
        "lcv_counts": exp["lcv"]["counts"], "pairs_in_order": f"{in_order}/{len(pairs)}",
        "mrv_score": 50.0 if p["mrv"] == true_mrv else 0.0,
        "lcv_score": 50.0 if exact else round(20 * jaccard + 30 * share, 2),
        "format_score": 5.0 * p["mrv_label"] + 5.0 * (p["lcv_label"] and p["lcv_clean"]),
    }
    res["total_score"] = round(res["mrv_score"] + res["lcv_score"], 2)
    return res


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "MRV Score (50)", "LCV Score (50)", "Format Check (0-10, not scored)",
    "LLM MRV Cell", "MRV Correct", "LLM LCV Order", "LCV Exact", "LCV Pairs In Order",
    "LCV Cell Candidates", "LCV Cell Box", "Parsed", "Judge Note",
]
METRICS = [("MRV Acc", "MRV Correct", "bool"), ("LCV Exact", "LCV Exact", "bool"),
           ("Avg LCV", "LCV Score (50)", "mean")]


def score_row(row: dict, p: Sudoku):
    board = common.board_from_string(row["Board"], p)
    sc = score_response(row["Raw Response"], board, row["LCV Cell"])
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected MRV Cell") and (row["Expected MRV Cell"] != sc["expected_mrv"]
                                         or json.loads(row["Expected LCV Order"]) != sc["expected_lcv"]):
        note += " | WARNING: logged expected answers differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"], "MRV Score (50)": sc["mrv_score"],
        "LCV Score (50)": sc["lcv_score"], "Format Check (0-10, not scored)": sc["format_score"],
        "LLM MRV Cell": sc["mrv"] or "", "MRV Correct": sc["mrv_correct"],
        "LLM LCV Order": json.dumps(sc["lcv"]) if sc["lcv"] is not None else "",
        "LCV Exact": sc["lcv_exact"], "LCV Pairs In Order": sc["pairs_in_order"],
        "LCV Cell Candidates": size_bucket(len(board.domain(row["LCV Cell"]))),
        "LCV Cell Box": f"box {box_of(board, row['LCV Cell'])}",
        "Parsed": sc["parsed"], "Judge Note": note,
    }
    detail = "\n".join([
        board.row_description(initial=True),
        f"  MRV (50): {sc['mrv_score']:.2f}  [LLM={sc['mrv']}  expected={sc['expected_mrv']}  "
        f"({sc['mrv_remaining']} candidates, tie decided by: {sc['mrv_tie_break']})]",
        f"  LCV (50): {sc['lcv_score']:.2f}  [cell {row['LCV Cell']}, counts {sc['lcv_counts']}]",
        f"      expected : {sc['expected_lcv']}",
        f"      LLM      : {sc['lcv']}   (pairs in order {sc['pairs_in_order']})",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}",
    ])
    return updates, detail


def run_heuristics_judge():
    common.run_judge(
        "SUDOKU HEURISTICS (MRV / LCV)", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("MRV Tie Break", "BREAKDOWN BY MRV TIE SITUATION (none = unique fewest; degree = decided by "
             "empty peers; reading_order = decided by position)", MRV_TIE_CYCLE),
            ("LCV Informative", "BREAKDOWN BY LCV INFORMATIVENESS (False = all counts equal)", ["True", "False"]),
            ("LCV Cell Candidates", "BREAKDOWN BY TARGET DIFFICULTY (number of candidates of the LCV cell)",
             LCV_SIZE_CYCLE),
            ("LCV Cell Box", "BREAKDOWN BY TARGET POSITION (box of the LCV cell)",
             [f"box {b}" for b in range(1, 10)]),
            ("Part Order", "BREAKDOWN BY PART ORDER (which question came first in the prompt)", PART_ORDERS),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_heuristics_judge()
