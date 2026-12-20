"""CSP Task Type 3 (Constraint Violation Detection) on Sudoku.

For every puzzle in the dataset, BOARDS are built from the puzzle's solution at
several fill levels (e.g. 2-3 cells, 6-8, 10-12, all 16 for 4x4; 6x6 and 9x9 have
their own ranges, see FILL_LEVELS). Some boards
get one or two clashes injected, so a digit repeats in a row, column or box.
The SLM is shown one board per prompt and must say whether any constraint is
violated and, if so, which rows, columns and boxes.

Boards are built deterministically from BOARD_SEED, so every run asks the same
questions. The judge (run_constraint_violation_judge) is fully deterministic:
it recomputes the true violations with sudoku.py and scores by exact
comparison, with no LLM involved.

4x4 (2x2 boxes), 6x6 (2x3 boxes) and 9x9 (3x3 boxes) are configured; the board
generation, prompt and judge work for any size that has a FILL_LEVELS entry.
"""
import csv
import json
import os
import random
import re
import sys
import time

from tqdm import tqdm

from sudoku import Sudoku
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import answer_format as af  # noqa: E402

# Fix stdout encoding for printing emojis on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration (LM Studio)
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_STUDIO_MODEL = "qwen3-4b-instruct-2507"
SLM_TEMPERATURE = 0.3

# Puzzle selection (deterministic: puzzles are taken in file order)
SIZES = ["4x4", "6x6", "9x9"]       # sizes to test (each needs a FILL_LEVELS entry)
NUMBER_OF_PUZZLES_PER_SIZE = None   # None = all puzzles of each size; else the first N of each size
NUMBER_OF_PROMPTS_PER_BOARD = 1     # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None          # None = send all prompts; else this many, stratified by fill level

# Board generation
BOARD_SEED = 42                     # each puzzle's boards use random.Random(f"{BOARD_SEED}:{puzzle_id}")
# One board per entry: (fill level name, min filled cells, max filled cells).
FILL_LEVELS = {
    "4x4": [("sparse", 2, 3), ("medium", 6, 8), ("dense", 10, 12), ("full", 16, 16)],
    "6x6": [("sparse", 4, 6), ("medium", 14, 18), ("dense", 24, 28), ("full", 36, 36)],
    "9x9": [("sparse", 8, 12), ("medium", 30, 40), ("dense", 55, 65), ("full", 81, 81)],
}
VIOLATED_BOARDS_PER_PUZZLE = 2      # how many of each puzzle's boards get clashes (balanced per fill level)

# Paths
CSP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the CSP folder
BASE_DIR = CSP_DIR
DATASET_FILE = os.path.join(CSP_DIR, "Datasets", "sudoku_nikoli", "test.jsonl")
OUTPUT_DIR = os.path.join(BASE_DIR, LM_STUDIO_MODEL)
os.makedirs(OUTPUT_DIR, exist_ok=True)
LLM_LOG_FILE = os.path.join(OUTPUT_DIR, "llm_log_sudoku_constraint_violation.txt")
LLM_CSV_LOG_FILE = os.path.join(OUTPUT_DIR, "llm_log_sudoku_constraint_violation.csv")
JUDGE_LOG_FILE = os.path.join(OUTPUT_DIR, "judge_log_sudoku_constraint_violation.txt")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, "progress_sudoku_constraint_violation.json")

# Sampling seed for the model only (does not affect the boards)
_model_seed_rng = random.SystemRandom()

# ============================================================================
# PROMPT
# ============================================================================

CONSTRAINT_VIOLATION_PROMPT = """DO NOT USE THE INTERNET.
You are given a {dimension} Sudoku grid that is partly or completely filled.

SUDOKU RULES (the constraints):
- The grid has {n} rows and {n} columns. A filled cell holds one digit from 1 to {n}.
- No digit may appear more than once in the same row.
- No digit may appear more than once in the same column.
- No digit may appear more than once in the same box. The grid is divided into {n} boxes, each {box_rows} rows tall and {box_cols} columns wide.

BOX NUMBERS:
The boxes are numbered 1 to {n}. Each box covers these rows and columns:
{box_layout}

GRID:
Each line below is one row, read from left to right (the first character is column 1).
A digit means the cell is filled with that digit. A "." means the cell is empty.
{grid}

YOUR TASK:
Decide whether this grid breaks any of the rules above.
- A violation means that some digit appears two or more times in the same row, the same column or the same box.
- Empty cells never cause a violation. An incomplete grid is NOT a violation.
- Do not try to solve the puzzle and do not judge whether it can be completed. Only check the digits that are already in the grid.

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
HAS_VIOLATION: True or False
VIOLATIONS: a JSON list with one entry for every row, column and box in which a digit repeats. Each entry has three parts, [unit, number, digit]:
- ["row", r, d] means the digit d appears more than once in row r (rows are numbered from the top, starting at 1).
- ["column", c, d] means the digit d appears more than once in column c (columns are numbered from the left, starting at 1).
- ["box", b, d] means the digit d appears more than once in box b, using the box numbers listed under BOX NUMBERS above (box b is the box listed as BOX b).
If one repeated digit breaks a row and also a box, write one entry for the row and one for the box. If there is no violation, write [].
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical grid. DO NOT copy these values. It says that the digit 3 repeats in row 2 and in box 1:
HAS_VIOLATION: True
VIOLATIONS: [["row", 2, 3], ["box", 1, 3]]
Do not write anything after the answer.
{closing}"""


def build_prompt(board: Sudoku) -> str:
    """Prompt describing the board (the solution is never shown)."""
    return CONSTRAINT_VIOLATION_PROMPT.format(explain=af.explain(af.sudoku_sentences(board.size)), closing=af.closing(af.sudoku_sentences(board.size)),
        dimension=board.dimension,
        n=board.size,
        box_rows=board.box_rows,
        box_cols=board.box_cols,
        box_layout=board.box_layout_description(),
        grid=board.row_description(initial=True),
    )


# ============================================================================
# BOARD GENERATION
# ============================================================================

def expected_violations(board: Sudoku) -> list:
    """True violations as sorted [unit, index, digit] triples, e.g. ["row", 2, 3].
    Units are "row", "column" or "box"; indices are 1-based."""
    return sorted([v["unit"], v["index"], v["value"]]
                  for v in board.violations() if v["kind"] == "AllDifferent")


def _inject_clash(values: dict, template: Sudoku, rng: random.Random) -> None:
    """Make one digit repeat in some row, column or box, in place.

    Picks a filled cell X with digit d. If X has a filled peer, that peer is
    overwritten with d (the filled count stays the same). Otherwise d is written
    into an empty peer of X and some other filled cell is cleared, again keeping
    the filled count.
    """
    order = template.variables
    filled = [v for v in order if v in values]
    src = rng.choice(filled)
    digit = values[src]
    filled_peers = [p for p in template.peers(src) if p in values]
    if filled_peers:
        values[rng.choice(filled_peers)] = digit
        return
    target = rng.choice(template.peers(src))
    others = [v for v in filled if v != src]
    if others:
        del values[rng.choice(others)]
    values[target] = digit


def violated_levels_for(puzzle_index: int, num_levels: int) -> set:
    """Which fill levels (0-based) of the puzzle at ``puzzle_index`` get clashes.

    Chosen so every fill level is violated equally often across puzzles, so
    "sparse" vs "full" comparisons are not skewed by the valid/violated mix.
    When half the levels are violated, consecutive puzzles get complementary
    sets (e.g. {sparse, dense} then {medium, full}), so any even number of
    puzzles is exactly balanced. Otherwise all combinations are cycled through.
    The order is shuffled once with BOARD_SEED.
    """
    from itertools import combinations
    k = VIOLATED_BOARDS_PER_PUZZLE
    levels = range(num_levels)
    rng = random.Random(f"{BOARD_SEED}:violated-levels:{num_levels}:{k}")
    if 2 * k == num_levels:
        firsts = [set(c) for c in combinations(levels, k) if 0 in c]
        rng.shuffle(firsts)
        cycle = [s for first in firsts for s in (first, set(levels) - first)]
    else:
        cycle = [set(c) for c in combinations(levels, k)]
        rng.shuffle(cycle)
    return cycle[puzzle_index % len(cycle)]


def make_boards(sudoku: Sudoku, puzzle_index: int) -> list:
    """Build this puzzle's boards (one per fill level), deterministically.

    A board starts as a random subset of the puzzle's solution, which can never
    contain a violation. VIOLATED_BOARDS_PER_PUZZLE of the boards (see
    :func:`violated_levels_for`) then get 1 clash (sparse level) or 1-2 clashes
    (other levels). Every board is checked: valid boards have no violation,
    violated boards have at least one, and no two boards of a puzzle are identical.

    Args:
        puzzle_index: the puzzle's 0-based position among puzzles of its size
            in the dataset file.

    Returns a list of dicts: board_number, level, board (row-major string),
    filled, violated, violations.
    """
    if sudoku.solution is None:
        raise ValueError(f"puzzle {sudoku.puzzle_id} has no solution")
    levels = FILL_LEVELS[sudoku.dimension]
    template = Sudoku([[0] * sudoku.size for _ in range(sudoku.size)],
                      box_shape=(sudoku.box_rows, sudoku.box_cols))
    order = template.variables
    solution = {var: sudoku.solution[r][c] for var, (r, c) in zip(order, template.cells)}

    rng = random.Random(f"{BOARD_SEED}:{sudoku.puzzle_id}")
    violated_levels = violated_levels_for(puzzle_index, len(levels))
    boards, seen = [], set()
    for i, (level, lo, hi) in enumerate(levels):
        violated = i in violated_levels
        for _ in range(1000):
            k = rng.randint(lo, hi)
            values = {v: solution[v] for v in rng.sample(order, k)}
            if violated:
                for _ in range(1 if level == "sparse" else rng.choice([1, 2])):
                    _inject_clash(values, template, rng)
            grid = [[values.get(template.var_name((r, c)), 0) for c in range(sudoku.size)]
                    for r in range(sudoku.size)]
            board = Sudoku(grid, box_shape=(sudoku.box_rows, sudoku.box_cols))
            found = expected_violations(board)
            key = board.to_string(initial=True)
            if bool(found) == violated and key not in seen:
                break
        else:
            raise RuntimeError(f"could not build a {level} board for {sudoku.puzzle_id}")
        seen.add(key)
        boards.append({"board_number": i + 1, "level": level, "board": key,
                       "filled": board.pre_assigned_count, "violated": violated,
                       "violations": found})
    return boards


# ============================================================================
# LLM / SLM INFERENCE HELPER
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    import requests
    response = requests.post(
        LM_STUDIO_URL,
        # max_tokens = the token limit set for this prompt (answer_format.token_limit)
        json=af.lm_studio_payload(LM_STUDIO_MODEL, prompt, SLM_TEMPERATURE, _model_seed_rng.randint(1, 10000000)),
    )
    if response.status_code != 200:
        print(f"LM Studio API Error: {response.status_code} - {response.text}")
    response.raise_for_status()
    data = response.json()
    af.warn_if_cut(data)
    return data["choices"][0]["message"]["content"].strip()


# ============================================================================
# LOGGING
# ============================================================================

def save_to_log(message):
    with open(LLM_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def clear_logs():
    for path in (LLM_LOG_FILE, LLM_CSV_LOG_FILE):
        with open(path, "w", encoding="utf-8") as f:
            f.write("")


def log_to_csv(filepath, row_dict):
    file_exists = os.path.isfile(filepath) and os.path.getsize(filepath) > 0
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def select_puzzles():
    """(puzzle, index among its size) for the chosen sizes, in file order, at most N per size."""
    selected = []
    for size in SIZES:
        if size not in FILL_LEVELS:
            raise ValueError(f"no FILL_LEVELS configured for {size}")
        puzzles = list(enumerate(Sudoku.load_jsonl(DATASET_FILE, size)))
        if NUMBER_OF_PUZZLES_PER_SIZE is not None:
            puzzles = puzzles[:NUMBER_OF_PUZZLES_PER_SIZE]
        selected.extend((p, i) for i, p in puzzles)
    return selected


def stratified_limit(combinations, limit):
    """Keep ``limit`` combinations, spread evenly over (size, fill level).

    Deterministic (seeded by BOARD_SEED). Within each stratum, combinations are
    shuffled inside each attempt number, so every distinct board is used once
    before any is repeated. Strata are then taken round-robin (level-major, so every
    size is hit before any size gets a second extra), so counts differ by at most 1;
    a stratum that runs out drops out and the others fill its share.
    """
    rng = random.Random(f"{BOARD_SEED}:stratified")
    strata = []
    for c in combinations:
        key = (c["size"], c["level"])
        if key not in strata:
            strata.append(key)
    # Level-major order (sparse 4x4, sparse 6x6, sparse 9x9, medium 4x4, ...): when the
    # limit is not a multiple of the number of strata, the leftover prompts then go to
    # different sizes instead of all to the first size.
    strata.sort(key=lambda k: ([lv for lv, *_ in FILL_LEVELS[k[0]]].index(k[1]),
                               SIZES.index(k[0]) if k[0] in SIZES else len(SIZES)))
    queues = []
    for key in strata:
        group = [c for c in combinations if (c["size"], c["level"]) == key]
        ordered = []
        for attempt in sorted({c["attempt"] for c in group}):
            same_attempt = [c for c in group if c["attempt"] == attempt]
            rng.shuffle(same_attempt)
            ordered.extend(same_attempt)
        queues.append(ordered)

    picked = []
    while len(picked) < limit and any(queues):
        for queue in queues:
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    return picked


def run_slm_inference():
    print("=" * 80)
    print("SUDOKU CONSTRAINT VIOLATION TESTER - SLM INFERENCE")
    print("=" * 80)

    state = None
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
            print(f"\n[INFO] Loaded progress from {PROGRESS_FILE}. Resuming...")
        except Exception as e:
            print(f"  ❌ ERROR loading progress file: {e}. Starting fresh.")
            state = None

    if state:
        combinations = state["combinations"]
        start_idx = state["next_idx"]
        save_to_log("=" * 80)
        save_to_log(f"RESUMING SUDOKU CONSTRAINT VIOLATION LOG (from index {start_idx + 1})")
        save_to_log("=" * 80 + "\n")
    else:
        clear_logs()
        save_to_log("=" * 80)
        save_to_log("SUDOKU CONSTRAINT VIOLATION LOG")
        save_to_log("=" * 80 + "\n")

        selected = select_puzzles()
        boards = {p.puzzle_id: make_boards(p, i) for p, i in selected}
        selected = [p for p, _ in selected]
        n_boards = sum(len(b) for b in boards.values())
        n_violated = sum(b["violated"] for bs in boards.values() for b in bs)
        print(f"\n[STEP 1] Selected {len(selected)} puzzles -> {n_boards} boards "
              f"({n_violated} with a violation, {n_boards - n_violated} without)")
        combinations = [{"puzzle_id": p.puzzle_id, "size": p.dimension, "attempt": attempt,
                         "board_number": b["board_number"], "level": b["level"],
                         "board": b["board"], "filled": b["filled"]}
                        for attempt in range(1, NUMBER_OF_PROMPTS_PER_BOARD + 1)
                        for p in selected
                        for b in boards[p.puzzle_id]]
        if MAX_PROMPTS_COUNT:
            combinations = stratified_limit(combinations, MAX_PROMPTS_COUNT)
            levels = sorted({c["level"] for c in combinations})
            print(f"  Limited to {len(combinations)} prompts, stratified by fill level: "
                  + ", ".join(f"{lv}={sum(c['level'] == lv for c in combinations)}" for lv in levels))
        print(f"  Total prompts to be sent: {len(combinations)}")
        start_idx = 0

    print("\n[STEP 2] Processing boards...\n")
    progress_bar = tqdm(enumerate(combinations[start_idx:], start_idx + 1),
                        total=len(combinations), initial=start_idx,
                        desc="Processing boards", dynamic_ncols=True)
    for idx, combo in progress_bar:
        board = Sudoku.from_string(combo["board"], puzzle_id=combo["puzzle_id"])
        attempt = combo["attempt"]
        expected = expected_violations(board)
        af.set_token_limit(af.sudoku_token_limit(board.size))
        prompt = build_prompt(board)

        print(f"[{idx}/{len(combinations)}] {combo['puzzle_id']} board #{combo['board_number']} "
              f"({combo['level']}, {combo['filled']} filled, violation={bool(expected)})")
        print(prompt)

        start_time = time.time()
        try:
            response = call_model(prompt)
            print("LLM's Complete, Unedited Response:", response)
        except Exception as e:
            response = f"ERROR: {e}"
            print(f"  ❌ Inference failed: {e}")
        print("-" * 80)
        duration = round(time.time() - start_time, 2)

        save_to_log(f"\n[{idx} - Attempt {attempt}] {combo['puzzle_id']} board #{combo['board_number']} "
                    f"({combo['level']}, {combo['filled']} filled)")
        save_to_log(f"Prompt to the LLM: \n{prompt}")
        save_to_log(f"LLM's Complete, Unedited Response: \n{response}")

        log_to_csv(LLM_CSV_LOG_FILE, {
            "Attempt": attempt,
            "Puzzle ID": combo["puzzle_id"],
            "Size": combo["size"],
            "Board #": combo["board_number"],
            "Fill Level": combo["level"],
            "Filled Cells": combo["filled"],
            "Board": combo["board"],
            "Expected Has Violation": bool(expected),
            "Expected Violations": json.dumps(expected),
            "Execution Time (s)": duration,
            "Prompt Length (chars)": len(prompt),
            "Response Length (chars)": len(response),
            "Raw Response": response,
        })

        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump({"combinations": combinations, "next_idx": idx}, f, indent=4)

    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
    print("\n✅ SLM Inference completed.")


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

# "HAS_VIOLATION: True", "has violations = yes", "**HAS_VIOLATION:** false", ...
VERDICT_RE = re.compile(
    r"HAS[_ ]VIOLATIONS?\W{0,4}?[:=]\W{0,4}?(true|false|yes|no)\b", re.IGNORECASE)
# "VIOLATIONS:" but not "HAS_VIOLATION(S):"
VIOLATIONS_LABEL_RE = re.compile(r"(?<!HAS_)(?<!HAS )\bVIOLATIONS\b\W{0,4}?[:=]", re.IGNORECASE)
# One entry: ["row", 2, 3]  ('row', 2, 3)  row 2 digit 3  [column, 1, 4]  "col": 1, "digit": 4 ...
ENTRY_RE = re.compile(
    r"\b(rows?|columns?|cols?|boxe?s?|blocks?|squares?)\b\D{0,12}?(\d+)\D{1,14}?(\d+)", re.IGNORECASE)
NONE_RE = re.compile(r"^\W*(\[\s*\]|none|no violations?|nothing|n/?a|null)\b", re.IGNORECASE)

UNIT_ALIASES = {"row": "row", "col": "column", "column": "column",
                "box": "box", "block": "box", "square": "box"}


def _strip_reasoning(text: str) -> str:
    """The answer part of a reply: after the last </think> and after the last
    "FINAL ANSWER:" line (see answer_format.split_reply)."""
    return af.answer_part(text)


def _unit_name(word: str) -> str:
    w = word.lower()
    for prefix, name in UNIT_ALIASES.items():
        if w.startswith(prefix):
            return name
    return w


def parse_response(response: str) -> dict:
    """Extract the verdict and the listed violations, tolerating formatting slips.

    The verdict is the last "HAS_VIOLATION: True/False" (yes/no, any case, with
    markdown or spaces). The violations are read after the last "VIOLATIONS:"
    label, entry by entry, so JSON errors, quotes, tuples or prose such as
    "row 2 digit 3" do not matter. "[]", "none" and similar mean an empty list.
    If the list is missing but the verdict is False, the list is taken as empty.

    Returns a dict with:
        verdict          True / False, or None if not found
        violations       set of (unit, index, digit) tuples, or None if not found
        verdict_label    whether the HAS_VIOLATION label was found
        violations_label whether the VIOLATIONS label was found
    """
    text = _strip_reasoning(str(response))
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
        found = {(_unit_name(m.group(1)), int(m.group(2)), int(m.group(3)))
                 for m in ENTRY_RE.finditer(region)}
        if found or NONE_RE.match(region) or not region.strip():
            out["violations"] = found
        else:
            out["violations"] = set()              # label present but nothing readable
    elif out["verdict"] is False:
        out["violations"] = set()                  # "no violation" implies an empty list
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → verdict        : HAS_VIOLATION matches whether the board has any violation
#  50 pts → identification : F1 between the listed and the true (unit, index, digit)
#                            triples. Both empty (a valid board answered with []) is full credit.
#  not scored → format check         : 5 for a readable HAS_VIOLATION line, 5 for a VIOLATIONS line.
#                            JSON syntax itself is never penalised.
# A response with neither a verdict nor a list scores 0.

def score_response(response: str, board: Sudoku) -> dict:
    """Score one response against the violations recomputed from sudoku.py."""
    truth = {tuple(t) for t in expected_violations(board)}
    has_violation = bool(truth)
    parsed = parse_response(response)
    pred = parsed["violations"]

    verdict_ok = parsed["verdict"] is not None and parsed["verdict"] == has_violation
    if pred is None:
        precision = recall = f1 = 0.0
        tp = 0
    elif not truth and not pred:
        precision = recall = f1 = 1.0
        tp = 0
    else:
        tp = len(pred & truth)
        precision = tp / len(pred) if pred else 0.0
        recall = tp / len(truth) if truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    result = {
        "parsed": parsed["verdict"] is not None or pred is not None,
        "verdict": parsed["verdict"],
        "expected_verdict": has_violation,
        "verdict_correct": verdict_ok,
        "predicted": sorted(pred) if pred is not None else None,
        "expected": sorted(truth),
        "missed": sorted(truth - (pred or set())),
        "hallucinated": sorted((pred or set()) - truth),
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
    "Hallucinated Violations", "Parsed", "Judge Note",
]


def _breakdown(rows, key, title) -> str:
    """Average scores and verdict accuracy grouped by ``key``."""
    lines = ["", "=" * 92, title, "=" * 92,
             f"{'Group':<16} {'Judged':<8} {'Avg Total':<11} {'Verdict Acc':<14} "
             f"{'Avg Ident':<11} {'Perfect':<12}", "-" * 92]
    groups = []
    for r in rows:
        if r[key] not in groups:
            groups.append(r[key])
    for g in groups:
        grp = [r for r in rows if r[key] == g]
        n = len(grp)
        tot = sum(float(r["Total Score (100)"]) for r in grp) / n
        acc = sum(r["Verdict Correct"] == "True" for r in grp)
        ident = sum(float(r["Identification Score (50)"]) for r in grp) / n
        perfect = sum(float(r["Total Score (100)"]) >= 100 for r in grp)
        lines.append(f"{str(g):<16} {n:<8} {tot:<11.2f} {f'{acc}/{n} ({100 * acc / n:.0f}%)':<14} "
                     f"{ident:<11.2f} {f'{perfect}/{n}':<12}")
    lines.append("=" * 92)
    return "\n".join(lines)


def run_constraint_violation_judge():
    """Score every row of the inference CSV and write the scores back to it.

    Every row is re-scored on each run (cheap and deterministic). Rows whose
    inference failed are left unscored and counted separately.
    """
    print("=" * 80)
    print("SUDOKU CONSTRAINT VIOLATION JUDGE  (100-point rubric, deterministic)")
    print("=" * 80)

    if not os.path.exists(LLM_CSV_LOG_FILE) or os.path.getsize(LLM_CSV_LOG_FILE) == 0:
        print(f"❌ CSV log file not found at {LLM_CSV_LOG_FILE}. Run slm inference first.")
        return

    with open(LLM_CSV_LOG_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    # drop score columns of an older rubric (e.g. "Format Score (10)") so they are not left stale
    stale = [c for c in fieldnames if c not in SCORE_COLUMNS and re.search(r"(Score|Check) \(\d|Format Score", c)]
    fieldnames = [c for c in fieldnames if c not in stale]
    for row in rows:
        for c in stale:
            row.pop(c, None)
    fieldnames += [c for c in SCORE_COLUMNS if c not in fieldnames]

    log = ["=" * 80, "SUDOKU CONSTRAINT VIOLATION JUDGE — DETAILED LOG", "=" * 80]
    judged, unjudged = [], []
    for i, row in enumerate(tqdm(rows, desc="Judging responses", dynamic_ncols=True), 1):
        for col in SCORE_COLUMNS:
            row[col] = ""
        response = row.get("Raw Response", "") or ""
        if response.startswith("ERROR:") or not response.strip():
            row["Judge Note"] = "Inference error / empty response"
            unjudged.append(row)
            continue

        board = Sudoku.from_string(row["Board"], puzzle_id=row["Puzzle ID"])
        sc = score_response(response, board)
        note = "ok" if sc["parsed"] else "could not parse response"
        if row.get("Expected Violations") and json.loads(row["Expected Violations"]) != \
                [list(t) for t in sc["expected"]]:
            note += " | WARNING: logged Expected Violations differ from recomputed ground truth"

        row.update({
            "Total Score (100)": sc["total_score"],
            "Verdict Score (50)": sc["verdict_score"],
            "Identification Score (50)": sc["identification_score"],
            "Format Check (0-10, not scored)": sc["format_score"],
            "LLM Has Violation": sc["verdict"],
            "Verdict Correct": sc["verdict_correct"],
            "LLM Violations": json.dumps([list(t) for t in sc["predicted"]])
                              if sc["predicted"] is not None else "",
            "Missed Violations": json.dumps([list(t) for t in sc["missed"]]),
            "Hallucinated Violations": json.dumps([list(t) for t in sc["hallucinated"]]),
            "Parsed": sc["parsed"],
            "Judge Note": note,
        })
        judged.append(row)

        log.append("\n".join([
            "", "=" * 80,
            f"[{i}] PUZZLE: {row['Puzzle ID']} ({row['Size']})   Board #{row.get('Board #', '?')} "
            f"({row.get('Fill Level', '?')}, {row.get('Filled Cells', '?')} filled)   "
            f"Attempt: {row.get('Attempt', '?')}",
            f"TOTAL SCORE: {sc['total_score']:.2f} / 100   ({note})",
            "=" * 80,
            board.row_description(initial=True),
            f"  Verdict        (50): {sc['verdict_score']:.2f}  "
            f"[LLM={sc['verdict']}  expected={sc['expected_verdict']}]",
            f"  Identification (50): {sc['identification_score']:.2f}  "
            f"[P={sc['precision']:.3f} R={sc['recall']:.3f}]",
            f"      expected     : {[list(t) for t in sc['expected']]}",
            f"      LLM          : {[list(t) for t in sc['predicted']] if sc['predicted'] is not None else None}",
            f"      missed       : {[list(t) for t in sc['missed']]}",
            f"      hallucinated : {[list(t) for t in sc['hallucinated']]}",
            f"  Format check (0-10, not scored): {sc['format_score']:.2f}",
        ]))

    with open(LLM_CSV_LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for r in judged:                   # normalise to the text form read back from CSV
        r["Verdict Correct"] = str(r["Verdict Correct"])
        r["Expected Has Violation"] = str(r.get("Expected Has Violation", ""))
    n = len(judged)
    scores = [float(r["Total Score (100)"]) for r in judged]
    tp = sum(r["Expected Has Violation"] == "True" and r["LLM Has Violation"] is True for r in judged)
    fn = sum(r["Expected Has Violation"] == "True" and r["LLM Has Violation"] is not True for r in judged)
    fp = sum(r["Expected Has Violation"] == "False" and r["LLM Has Violation"] is True for r in judged)
    tn = sum(r["Expected Has Violation"] == "False" and r["LLM Has Violation"] is False for r in judged)
    no_verdict = sum(r["LLM Has Violation"] is None for r in judged)
    report = "\n".join([
        "", "=" * 80, "FINAL STATISTICS", "=" * 80,
        f"Total rows        : {len(rows)}",
        f"Judged            : {n}",
        f"Unjudged (errors) : {len(unjudged)}",
        f"Unparseable       : {sum(r['Parsed'] is False for r in judged)}",
        f"Average score     : {sum(scores) / n if n else 0:.2f} / 100",
        f"Perfect (100/100) : {sum(s >= 100 for s in scores)}"
        f"  ({100 * sum(s >= 100 for s in scores) / n if n else 0:.1f}%)",
        f"Verdict accuracy  : {tp + tn}/{n}  ({100 * (tp + tn) / n if n else 0:.1f}%)",
        f"Verdict confusion : TP={tp} (violation caught)  FN={fn} (violation missed)  "
        f"FP={fp} (false alarm)  TN={tn} (valid board passed)  no verdict={no_verdict}",
    ])
    if judged:
        level_order = {lv: i for i, (lv, *_) in enumerate(next(iter(FILL_LEVELS.values())))}
        for r in judged:
            r["Size / Fill Level"] = f"{r['Size']} {r['Fill Level']}"
        by_size_level = sorted(judged, key=lambda r: (int(r["Size"].split("x")[0]),
                                                      level_order.get(r["Fill Level"], 99)))
        if len({r["Size"] for r in judged}) > 1:
            report += _breakdown(by_size_level, "Size / Fill Level", "BREAKDOWN BY GRID SIZE AND FILL LEVEL")
        report += _breakdown(sorted(judged, key=lambda r: level_order.get(r["Fill Level"], 99)),
                             "Fill Level", "BREAKDOWN BY FILL LEVEL (all sizes together)")
        report += _breakdown(judged, "Expected Has Violation", "BREAKDOWN BY TRUE ANSWER (has violation?)")
        if len({r["Size"] for r in judged}) > 1:
            report += _breakdown(sorted(judged, key=lambda r: int(r["Size"].split("x")[0])),
                                 "Size", "BREAKDOWN BY GRID SIZE")
    if unjudged:
        report += "\n\nUNJUDGED ROWS (inference error / empty response):\n" + "\n".join(
            f"  {r['Puzzle ID']} board #{r.get('Board #', '?')} attempt {r.get('Attempt', '?')}: "
            f"{(r.get('Raw Response') or '')[:60]}" for r in unjudged)
    print(report)
    log.append(report)

    with open(JUDGE_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"\n📄 Scores written to: {LLM_CSV_LOG_FILE}")
    print(f"📄 Detailed judge log written to: {JUDGE_LOG_FILE}")


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_constraint_violation_judge()
