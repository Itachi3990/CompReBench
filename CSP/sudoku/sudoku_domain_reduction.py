"""CSP Task Type 4 (Domain Reduction) on Sudoku.

For each puzzle the SLM is shown only the initial grid (never the solution),
told about one move, and asked for the updated domain of every cell. Each
puzzle gets MOVES_PER_PUZZLE different moves, one per prompt. Every move is
applied to the initial grid on its own; moves are not cumulative.

Moves are chosen deterministically from MOVE_SEED, so every run asks the same
questions. The judge (run_domain_reduction_judge) is fully deterministic: it
recomputes the ground truth with sudoku.py and scores by exact comparison,
with no LLM involved.
"""
import ast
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
SIZES = ["4x4", "6x6", "9x9"]      # which sizes to test
NUMBER_OF_PUZZLES_PER_SIZE = None  # None = all puzzles of each size; else the first N of each size
NUMBER_OF_PROMPTS_PER_PUZZLE = 1   # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None         # None = send all prompts; else stop after this many

# Move generation
MOVE_SEED = 42                     # each puzzle's moves use random.Random(f"{MOVE_SEED}:{puzzle_id}")
MOVES_PER_PUZZLE = 2               # different moves (different cells) per puzzle, one prompt each
MOVE_FROM_SOLUTION = True          # True: place the cell's solution digit (never leads to a dead end)
                                   # False: place a random digit from the cell's current domain

# Paths
CSP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the CSP folder
BASE_DIR = CSP_DIR
DATASET_FILE = os.path.join(CSP_DIR, "Datasets", "sudoku_nikoli", "test.jsonl")
OUTPUT_DIR = os.path.join(BASE_DIR, LM_STUDIO_MODEL)
os.makedirs(OUTPUT_DIR, exist_ok=True)
LLM_LOG_FILE = os.path.join(OUTPUT_DIR, "llm_log_sudoku_domain_reduction.txt")
LLM_CSV_LOG_FILE = os.path.join(OUTPUT_DIR, "llm_log_sudoku_domain_reduction.csv")
JUDGE_LOG_FILE = os.path.join(OUTPUT_DIR, "judge_log_sudoku_domain_reduction.txt")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, "progress_sudoku_domain_reduction.json")

# Sampling seed for the model only (does not affect the puzzles or moves)
_model_seed_rng = random.SystemRandom()

# ============================================================================
# PROMPT
# ============================================================================

DOMAIN_REDUCTION_PROMPT = """DO NOT USE THE INTERNET.
You are given a {dimension} Sudoku puzzle.

SUDOKU RULES:
- The grid has {n} rows and {n} columns. Each cell holds exactly one digit from 1 to {n}.
- Every row, every column and every box must contain each digit from 1 to {n} exactly once.
- The grid is divided into {n} boxes. Each box is {box_rows} rows tall and {box_cols} columns wide:
{box_layout}

CELL NAMES:
- The cell in row r and column c is called RrCc. For example, R2C3 is the cell in row 2, column 3.
- Rows are numbered from top to bottom and columns from left to right, both starting at 1.

INITIAL GRID:
Each line below is one row, read from left to right (the first character is column 1).
A digit means the cell is already filled with that digit. A "." means the cell is empty.
{grid}

MOVE:
The digit {move_value} is now placed in the empty cell {move_cell} (row {move_row}, column {move_col}).

YOUR TASK:
After this move, write down the domain of every cell. The domain of a cell is the list of digits it can still hold:
- For a filled cell (the cells filled in the initial grid, plus {move_cell} after the move), the domain is only its own digit.
- For an empty cell, the domain is every digit from 1 to {n} that does NOT appear in any filled cell of the same row, the same column or the same box.
Do not make any other deductions and do not try to solve the puzzle. Only remove digits that already appear in the cell's row, column or box.

OUTPUT FORMAT:
{explain}The answer is exactly one line that starts with "UPDATED_DOMAINS: " followed by a JSON object:
- It has exactly {num_cells} keys, one per cell, in this order: R1C1, R1C2, ..., R1C{n}, R2C1, ..., R{n}C{n}.
- Each value is a JSON list of digits in ascending order.
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical grid. DO NOT copy these values. The "..." stands for the remaining cells, which you must write out in full:
UPDATED_DOMAINS: {{"R1C1": [2], "R1C2": [1, 3], "R1C3": [1, 3, 4], ...}}
Do not write anything after the answer.
{closing}"""


def build_prompt(sudoku: Sudoku, move_cell: str, move_value: int) -> str:
    """Prompt describing the initial grid and the move (never the solution)."""
    row, col = sudoku.cell_of(move_cell)
    return DOMAIN_REDUCTION_PROMPT.format(explain=af.explain(af.sudoku_sentences(sudoku.size)), closing=af.closing(af.sudoku_sentences(sudoku.size)),
        dimension=sudoku.dimension,
        n=sudoku.size,
        box_rows=sudoku.box_rows,
        box_cols=sudoku.box_cols,
        box_layout=sudoku.box_layout_description(),
        grid=sudoku.row_description(initial=True),
        move_value=move_value,
        move_cell=move_cell,
        move_row=row + 1,
        move_col=col + 1,
        num_cells=sudoku.num_variables,
    )


# ============================================================================
# MOVE GENERATION
# ============================================================================

def choose_moves(sudoku: Sudoku, count: int = MOVES_PER_PUZZLE):
    """Pick ``count`` valid moves on the initial grid, each in a different cell,
    deterministically from MOVE_SEED.

    Cells are drawn without replacement from the empty cells that have at least
    2 digits in their domain, so no move is forced; forced cells are used only
    if there are not enough others. The digit is the solution digit if
    MOVE_FROM_SOLUTION, else a random digit from the cell's domain. Either way
    it is legal: it does not repeat a digit in the cell's row, column or box.

    Returns a list of (cell, value).
    """
    initial = sudoku.copy()
    initial.reset()
    rng = random.Random(f"{MOVE_SEED}:{sudoku.puzzle_id}")
    empties = initial.unassigned_variables()
    open_cells = [v for v in empties if len(initial.domain(v)) >= 2]
    forced = [v for v in empties if len(initial.domain(v)) < 2]
    if count > len(empties):
        raise ValueError(f"puzzle {sudoku.puzzle_id} has only {len(empties)} empty cells")
    k = min(count, len(open_cells))
    cells = rng.sample(open_cells, k) + rng.sample(forced, count - k)

    moves = []
    for cell in cells:
        domain = initial.domain(cell)
        if MOVE_FROM_SOLUTION and initial.solution is not None:
            r, c = initial.cell_of(cell)
            value = initial.solution[r][c]
        else:
            value = rng.choice(domain)
        assert value in domain, "move is not legal"
        moves.append((cell, value))
    return moves


def expected_domains_after_move(sudoku: Sudoku, move_cell: str, move_value: int) -> dict:
    """Ground-truth domains {cell: [digits]} after the move. The puzzle is not modified."""
    after = sudoku.copy()
    after.reset()
    after.assign(move_cell, move_value)
    return json.loads(after.domains_json())


def cells_changed_by_move(sudoku: Sudoku, move_cell: str, move_value: int) -> list:
    """The move cell plus every empty peer that loses ``move_value``, row-major.
    These are the cells a correct forward-checking step must update."""
    initial = sudoku.copy()
    initial.reset()
    _, pruned = initial.forward_check(move_cell, move_value)
    return sorted([move_cell, *pruned], key=initial.variables.index)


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
    """Puzzles of the chosen sizes, in file order, at most N per size."""
    selected = []
    for size in SIZES:
        puzzles = Sudoku.load_jsonl(DATASET_FILE, size)
        if NUMBER_OF_PUZZLES_PER_SIZE is not None:
            puzzles = puzzles[:NUMBER_OF_PUZZLES_PER_SIZE]
        selected.extend(puzzles)
    return selected


def stratified_limit(combinations, limit, size_of):
    """Keep ``limit`` combinations, spread evenly over the grid sizes.

    Deterministic (seeded by MOVE_SEED). Within each size, combinations are
    shuffled inside each attempt number, so every distinct (puzzle, move) is
    used once before any is repeated, and the picks are not just the first
    puzzles in the file. Sizes are then taken round-robin in SIZES order, so
    counts differ by at most 1 between sizes; a size with too few combinations
    drops out and the others fill its share.

    Args:
        size_of: puzzle_id -> size label ("4x4", ...).
    """
    rng = random.Random(f"{MOVE_SEED}:stratified")
    queues = []
    for size in SIZES:
        group = [c for c in combinations if size_of[c["puzzle_id"]] == size]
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
    print("SUDOKU DOMAIN REDUCTION TESTER - SLM INFERENCE")
    print("=" * 80)

    puzzles = {p.puzzle_id: p for p in Sudoku.load_jsonl(DATASET_FILE)}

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
        save_to_log(f"RESUMING SUDOKU DOMAIN REDUCTION LOG (from index {start_idx + 1})")
        save_to_log("=" * 80 + "\n")
    else:
        clear_logs()
        save_to_log("=" * 80)
        save_to_log("SUDOKU DOMAIN REDUCTION LOG")
        save_to_log("=" * 80 + "\n")

        selected = select_puzzles()
        print(f"\n[STEP 1] Selected {len(selected)} puzzles x {MOVES_PER_PUZZLE} moves: "
              + ", ".join(f"{s}={sum(p.dimension == s for p in selected)}" for s in SIZES))
        moves = {p.puzzle_id: choose_moves(p) for p in selected}
        combinations = [{"puzzle_id": p.puzzle_id, "move_number": m + 1,
                         "move_cell": moves[p.puzzle_id][m][0],
                         "move_value": moves[p.puzzle_id][m][1],
                         "attempt": attempt}
                        for attempt in range(1, NUMBER_OF_PROMPTS_PER_PUZZLE + 1)
                        for p in selected
                        for m in range(MOVES_PER_PUZZLE)]
        if MAX_PROMPTS_COUNT:
            size_of = {p.puzzle_id: p.dimension for p in selected}
            combinations = stratified_limit(combinations, MAX_PROMPTS_COUNT, size_of)
            print(f"  Limited to {len(combinations)} prompts, stratified by size: "
                  + ", ".join(f"{s}={sum(size_of[c['puzzle_id']] == s for c in combinations)}"
                              for s in SIZES))
        print(f"  Total prompts to be sent: {len(combinations)}")
        start_idx = 0

    print("\n[STEP 2] Processing puzzles...\n")
    progress_bar = tqdm(enumerate(combinations[start_idx:], start_idx + 1),
                        total=len(combinations), initial=start_idx,
                        desc="Processing puzzles", dynamic_ncols=True)
    for idx, combo in progress_bar:
        sudoku = puzzles[combo["puzzle_id"]]
        attempt = combo["attempt"]
        move_number = combo["move_number"]
        move_cell, move_value = combo["move_cell"], combo["move_value"]
        af.set_token_limit(af.sudoku_token_limit(sudoku.size))
        prompt = build_prompt(sudoku, move_cell, move_value)
        expected = json.dumps(expected_domains_after_move(sudoku, move_cell, move_value))

        print(f"[{idx}/{len(combinations)}] {sudoku.puzzle_id} ({sudoku.dimension}) "
              f"move #{move_number} {move_cell}={move_value}")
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

        save_to_log(f"\n[{idx} - Attempt {attempt}] {sudoku.puzzle_id} ({sudoku.dimension}) "
                    f"move #{move_number} {move_cell}={move_value}")
        save_to_log(f"Prompt to the LLM: \n{prompt}")
        save_to_log(f"LLM's Complete, Unedited Response: \n{response}")

        log_to_csv(LLM_CSV_LOG_FILE, {
            "Attempt": attempt,
            "Puzzle ID": sudoku.puzzle_id,
            "Size": sudoku.dimension,
            "Givens": sudoku.pre_assigned_count,
            "Initial Board": sudoku.to_string(initial=True),
            "Move #": move_number,
            "Move Cell": move_cell,
            "Move Value": move_value,
            "Execution Time (s)": duration,
            "Prompt Length (chars)": len(prompt),
            "Response Length (chars)": len(response),
            "Expected Domains": expected,
            "Raw Response": response,
        })

        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump({"combinations": combinations, "next_idx": idx}, f, indent=4)

    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
    print("\n✅ SLM Inference completed.")


# ============================================================================
# RESPONSE PARSING
# ============================================================================

# The label is matched case-insensitively and may use a space or underscore
# ("UPDATED_DOMAINS", "updated domains", "**Updated_Domains:**" ...).
LABEL_RE = re.compile(r"UPDATED[_ ]DOMAINS", re.IGNORECASE)

# A cell key such as  "R1C1"  'r1c1'  R1C1  R1 C1  (quotes, backticks, asterisks and
# spaces tolerated), followed by a ':' '=' or arrow.
KEY_RE = re.compile(
    r"""[\"'`*]*\bR\s*(\d{1,2})\s*C\s*(\d{1,2})\b[\"'`*]*\s*(?::|=|->|→|-)+>?\s*""",
    re.IGNORECASE,
)
# The first bracketed group in a value: [..]  (..)  {..}; the closer is optional.
GROUP_RE = re.compile(r"[\[\(\{]([^\]\)\}]*)([\]\)\}]?)")


def _strip_reasoning(text: str) -> str:
    """The answer part of a reply: after the last </think> and after the last
    "FINAL ANSWER:" line (see answer_format.split_reply)."""
    return af.answer_part(text)


def _balanced_object(text: str, start: int):
    """The first {...} object at or after ``start``, matching braces outside strings."""
    i = text.find("{", start)
    if i < 0:
        return None
    depth, in_str, esc = 0, None, False
    for j in range(i, len(text)):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
        elif ch in "\"'":
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return None


def _parse_strict(text: str, label_pos: int, label_found: bool):
    """Strict pass: a well-formed JSON object or Python dict literal.

    Uses the object after the label, else the last object starting with an R1C1
    key. Returns the result dict, or None if that object cannot be loaded.
    """
    out = {"domains": None, "keys": [], "label_found": label_found,
           "clean_values": False, "method": "json"}
    obj_text = None
    if label_found:
        obj_text = _balanced_object(text, label_pos)
    if obj_text is None:
        starts = [m.start() for m in re.finditer(r"\{\s*[\"']?R1C1", text, re.IGNORECASE)]
        if starts:
            obj_text = _balanced_object(text, starts[-1])
    if obj_text is None:
        return None

    raw = None
    for method, loader in (("json", json.loads), ("python", ast.literal_eval)):
        try:
            raw = loader(obj_text)
            out["method"] = method
            break
        except Exception:
            continue
    if not isinstance(raw, dict):
        return None

    domains, keys, clean = {}, [], True
    for k, v in raw.items():
        key = str(k).strip().upper()
        keys.append(key)
        # Tuples, a bare number or digit strings ("1") are accepted as digit lists;
        # only the digits themselves (and their order) matter, not the syntax.
        values = v if isinstance(v, (list, tuple, set)) else [v]
        digits = []
        for x in values:
            if isinstance(x, bool):
                continue
            if isinstance(x, int):
                digits.append(x)
            else:
                try:
                    digits.append(int(str(x).strip()))
                except ValueError:
                    pass
        if isinstance(v, set):
            digits.sort()           # a set has no order to judge
        if digits != sorted(set(digits)):
            clean = False
        domains[key] = set(digits)
    out.update(domains=domains, keys=keys, clean_values=clean)
    return out


def _parse_lenient(text: str, label_pos: int, label_found: bool, num_cells):
    """Lenient pass for answers that are not valid JSON, so formatting slips do
    not hide a correct answer.

    Instead of loading an object, it scans for ``cell key -> bracketed digit
    list`` pairs, so these all work: trailing commas, single quotes, unquoted
    keys, missing opening/closing braces, a code fence or markdown around the
    answer, comments, ``...`` placeholders, (..) or {..} instead of [..],
    digits without brackets or with spaces instead of commas, and a response
    cut off mid-way (every cell written in full before the cut is kept).

    Scanning starts at the label. Without a label it starts at the last R1C1
    key, and the result is accepted only if at least half of the cells were
    found, so stray ``R2C2: 3`` remarks in prose are not mistaken for an answer.
    If a cell is written twice, the first one counts.
    """
    if label_found:
        start = label_pos
    else:
        r1c1 = [m.start() for m in KEY_RE.finditer(text)
                if (int(m.group(1)), int(m.group(2))) == (1, 1)]
        if not r1c1:
            return None
        start = r1c1[-1]
    region = text[start:]
    matches = list(KEY_RE.finditer(region))
    if not matches:
        return None

    domains, keys, clean = {}, [], True
    for i, m in enumerate(matches):
        key = f"R{int(m.group(1))}C{int(m.group(2))}"
        last = i == len(matches) - 1
        end = matches[i + 1].start() if not last else len(region)
        value_text = region[m.end():end]
        group = GROUP_RE.search(value_text)
        if group:
            if last and not group.group(2):
                continue            # last cell cut off before its closing bracket
            digit_text = group.group(1)
        else:
            if last:                # no bracket: read up to the end of the line / object
                digit_text = re.split(r"[}\n]", value_text, 1)[0]
            else:
                digit_text = value_text
        if "." in digit_text.replace("...", "").replace("…", ""):
            clean = False           # e.g. 1.5: not a digit list
        digits = [int(d) for d in re.findall(r"\d+", digit_text)]
        keys.append(key)
        if key in domains:
            clean = False           # duplicate cell: the first one is kept
            continue
        if digits != sorted(set(digits)):
            clean = False
        domains[key] = set(digits)

    if not domains:
        return None
    if not label_found and num_cells and len(domains) < num_cells / 2:
        return None
    return {"domains": domains, "keys": keys, "label_found": label_found,
            "clean_values": clean, "method": "lenient"}


def parse_response(response: str, num_cells=None) -> dict:
    """Extract the domains from a response, tolerating JSON formatting slips.

    Two passes: first a strict JSON / Python-dict load of the object after the
    last UPDATED_DOMAINS label (or the last object that starts with R1C1); if
    that fails, a lenient scan (see :func:`_parse_lenient`). Thinking-model
    reasoning before ``</think>`` is ignored.

    Args:
        num_cells: N*N for the puzzle; only used to sanity-check label-less
            lenient parses.

    Returns a dict with:
        domains      {cell: set of ints} or None if nothing could be parsed
        keys         cell keys in the order the model wrote them
        label_found  whether the UPDATED_DOMAINS label was present
        clean_values every cell's digits are in ascending order with no duplicates
                     (and no cell is written twice); syntax does not matter
        method       "json", "python", "lenient" (formatting repaired) or "none"
    """
    text = _strip_reasoning(str(response))
    labels = list(LABEL_RE.finditer(text))
    label_found = bool(labels)
    label_pos = labels[-1].start() if labels else -1

    result = _parse_strict(text, label_pos, label_found)
    if result is None:
        result = _parse_lenient(text, label_pos, label_found, num_cells)
    if result is None:
        return {"domains": None, "keys": [], "label_found": label_found,
                "clean_values": False, "method": "none"}
    return result


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  40 pts → cell accuracy       : fraction of all N*N cells whose domain is exactly right
#  30 pts → move-impact accuracy: fraction of the cells the move changes (the move cell
#                                 plus every empty peer that loses the digit) that are exactly right
#  30 pts → digit F1            : F1 over (cell, digit) pairs. A digit wrongly removed is a
#                                 false negative; a digit wrongly kept (or a digit for an unknown
#                                 cell) is a false positive. Gives partial credit for near misses.
#  not scored → format check              : 2.5 each for the UPDATED_DOMAINS label, the exact set of N*N
#                                 cell keys, the required key order, and clean ascending int lists.
#                                 None of these depends on JSON syntax: a response that needed
#                                 lenient repair (trailing comma, single quotes, missing brace,
#                                 truncation, ...) loses nothing for the repair itself.
# An unparseable response scores 0.

def score_response(response: str, sudoku: Sudoku, move_cell: str, move_value: int) -> dict:
    """Score one response against the ground truth recomputed from sudoku.py."""
    expected = {k: set(v) for k, v in
                expected_domains_after_move(sudoku, move_cell, move_value).items()}
    impact = cells_changed_by_move(sudoku, move_cell, move_value)
    variables = sudoku.variables
    parsed = parse_response(response, num_cells=len(variables))
    pred = parsed["domains"]

    result = {
        "parsed": pred is not None,
        "parse_method": parsed["method"],
        "cell_score": 0.0, "impact_score": 0.0, "f1_score": 0.0, "format_score": 0.0,
        "total_score": 0.0,
        "cells_correct": 0, "cells_total": len(variables),
        "impact_correct": 0, "impact_total": len(impact),
        "move_cell_correct": False,
        "missing_cells": list(variables), "extra_cells": [],
        "wrongly_removed": 0, "wrongly_kept": 0,
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "wrong_cells": [],
        "impact_cells": impact,
    }
    if pred is None:
        return result

    cells_correct = [v for v in variables if pred.get(v) == expected[v]]
    impact_correct = [v for v in impact if pred.get(v) == expected[v]]

    tp = sum(len(pred.get(v, set()) & expected[v]) for v in variables)
    fn = sum(len(expected[v] - pred.get(v, set())) for v in variables)
    fp_known = sum(len(pred.get(v, set()) - expected[v]) for v in variables)
    extra = [k for k in pred if k not in expected]
    fp = fp_known + sum(len(pred[k]) for k in extra)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    missing = [v for v in variables if v not in pred]
    exact_keys = not missing and not extra
    in_order = exact_keys and len(parsed["keys"]) == len(variables) and parsed["keys"] == variables
    format_checks = [parsed["label_found"], exact_keys, in_order, parsed["clean_values"]]

    result.update(
        cells_correct=len(cells_correct),
        impact_correct=len(impact_correct),
        move_cell_correct=pred.get(move_cell) == expected[move_cell],
        missing_cells=missing,
        extra_cells=extra,
        wrongly_removed=fn,
        wrongly_kept=fp,
        precision=precision, recall=recall, f1=f1,
        wrong_cells=[{"cell": v, "llm": sorted(pred[v]) if v in pred else None,
                      "expected": sorted(expected[v])}
                     for v in variables if pred.get(v) != expected[v]],
        cell_score=40 * len(cells_correct) / len(variables),
        impact_score=30 * len(impact_correct) / len(impact),
        f1_score=30 * f1,
        format_score=2.5 * sum(format_checks),
    )
    result["total_score"] = (result["cell_score"] + result["impact_score"]
                             + result["f1_score"])
    for key in ("cell_score", "impact_score", "f1_score", "format_score", "total_score",
                "precision", "recall", "f1"):
        result[key] = round(result[key], 2 if key.endswith("score") else 4)
    return result


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Cell Score (40)", "Move Impact Score (30)", "Digit F1 Score (30)",
    "Format Check (0-10, not scored)", "Parsed", "Parse Method", "Cells Correct", "Move Impact Correct",
    "Move Cell Correct", "Digits Wrongly Removed", "Digits Wrongly Kept",
    "Missing Cells", "Extra Cells", "Judge Note",
]


def _size_report(rows) -> str:
    """Average scores per grid size."""
    lines = ["", "=" * 92, "COMPARATIVE ANALYSIS BY GRID SIZE", "=" * 92,
             f"{'Size':<8} {'Judged':<8} {'Avg Total':<11} {'Perfect':<14} {'Cells':<9} "
             f"{'Impact':<9} {'F1':<8} {'Format*':<8} {'Parse Fail':<10}", "-" * 92]
    sizes = sorted({r["Size"] for r in rows}, key=lambda s: int(s.split("x")[0]))
    for size in sizes:
        group = [r for r in rows if r["Size"] == size]
        n = len(group)
        avg = lambda col: sum(float(r[col]) for r in group) / n
        perfect = sum(float(r["Total Score (100)"]) >= 100 for r in group)
        fails = sum(r["Parsed"] == "False" for r in group)
        lines.append(f"{size:<8} {n:<8} {avg('Total Score (100)'):<11.2f} "
                     f"{f'{perfect} ({100 * perfect / n:.0f}%)':<14} "
                     f"{avg('Cell Score (40)'):<9.2f} {avg('Move Impact Score (30)'):<9.2f} "
                     f"{avg('Digit F1 Score (30)'):<8.2f} {avg('Format Check (0-10, not scored)'):<8.2f} "
                     f"{fails:<10}")
    lines.append("* Format = format check (0-10), reported only, not part of the score")
    lines.append("=" * 92)
    return "\n".join(lines)


def run_domain_reduction_judge():
    """Score every row of the inference CSV and write the scores back to it.

    Every row is re-scored on each run (it is cheap and deterministic), so the
    scores always reflect the current judge. Rows whose inference failed are
    left unscored and counted separately.
    """
    print("=" * 80)
    print("SUDOKU DOMAIN REDUCTION JUDGE  (100-point rubric, deterministic)")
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

    log = ["=" * 80, "SUDOKU DOMAIN REDUCTION JUDGE — DETAILED LOG", "=" * 80]
    judged, unjudged = [], []
    for i, row in enumerate(tqdm(rows, desc="Judging responses", dynamic_ncols=True), 1):
        for col in SCORE_COLUMNS:
            row[col] = ""
        response = row.get("Raw Response", "") or ""
        if response.startswith("ERROR:") or not response.strip():
            row["Judge Note"] = "Inference error / empty response"
            unjudged.append(row)
            continue

        sudoku = Sudoku.from_string(row["Initial Board"], puzzle_id=row["Puzzle ID"])
        move_cell, move_value = row["Move Cell"], int(row["Move Value"])
        sc = score_response(response, sudoku, move_cell, move_value)

        expected = json.dumps(expected_domains_after_move(sudoku, move_cell, move_value))
        note = "ok" if sc["parsed"] else "could not parse response"
        if row.get("Expected Domains") and row["Expected Domains"] != expected:
            note += " | WARNING: logged Expected Domains differ from recomputed ground truth"

        row.update({
            "Total Score (100)": sc["total_score"],
            "Cell Score (40)": sc["cell_score"],
            "Move Impact Score (30)": sc["impact_score"],
            "Digit F1 Score (30)": sc["f1_score"],
            "Format Check (0-10, not scored)": sc["format_score"],
            "Parsed": sc["parsed"],
            "Parse Method": sc["parse_method"],
            "Cells Correct": f"{sc['cells_correct']}/{sc['cells_total']}",
            "Move Impact Correct": f"{sc['impact_correct']}/{sc['impact_total']}",
            "Move Cell Correct": sc["move_cell_correct"],
            "Digits Wrongly Removed": sc["wrongly_removed"],
            "Digits Wrongly Kept": sc["wrongly_kept"],
            "Missing Cells": len(sc["missing_cells"]),
            "Extra Cells": len(sc["extra_cells"]),
            "Judge Note": note,
        })
        judged.append(row)

        entry = [
            "", "=" * 80,
            f"[{i}] PUZZLE: {row['Puzzle ID']} ({row['Size']})   Move #{row.get('Move #', '?')}: "
            f"{move_cell}={move_value}   Attempt: {row.get('Attempt', '?')}",
            f"TOTAL SCORE: {sc['total_score']:.2f} / 100   ({note}; parsed via: {sc['parse_method']})",
            "=" * 80,
            f"  Cell accuracy        (40): {sc['cell_score']:.2f}  "
            f"[{sc['cells_correct']}/{sc['cells_total']} cells exact]",
            f"  Move impact accuracy (30): {sc['impact_score']:.2f}  "
            f"[{sc['impact_correct']}/{sc['impact_total']} changed cells exact: "
            f"{', '.join(sc['impact_cells'])}]",
            f"  Digit F1             (30): {sc['f1_score']:.2f}  "
            f"[P={sc['precision']:.3f} R={sc['recall']:.3f}; "
            f"wrongly removed={sc['wrongly_removed']}, wrongly kept={sc['wrongly_kept']}]",
            f"  Format check (0-10, not scored): {sc['format_score']:.2f}  "
            f"[missing cells={len(sc['missing_cells'])}, extra cells={sc['extra_cells'] or 0}]",
        ]
        if sc["wrong_cells"]:
            entry.append("  Wrong cells (LLM -> expected):")
            entry += [f"    {w['cell']}: {w['llm']} -> {w['expected']}" for w in sc["wrong_cells"]]
        log.append("\n".join(entry))

    with open(LLM_CSV_LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n = len(judged)
    scores = [float(r["Total Score (100)"]) for r in judged]
    final = "\n".join([
        "", "=" * 80, "FINAL STATISTICS", "=" * 80,
        f"Total rows        : {len(rows)}",
        f"Judged            : {n}",
        f"Unjudged (errors) : {len(unjudged)}",
        f"Unparseable       : {sum(not r['Parsed'] for r in judged)}",
        f"Repaired (lenient): {sum(r['Parse Method'] == 'lenient' for r in judged)}"
        f"  (not valid JSON, but cells were still read and scored)",
        f"Average score     : {sum(scores) / n if n else 0:.2f} / 100",
        f"Perfect (100/100) : {sum(s >= 100 for s in scores)}"
        f"  ({100 * sum(s >= 100 for s in scores) / n if n else 0:.1f}%)",
        f"≥ 80 / 100        : {sum(s >= 80 for s in scores)}"
        f"  ({100 * sum(s >= 80 for s in scores) / n if n else 0:.1f}%)",
    ])
    # _size_report compares the "Parsed" column as text, as it is read back from CSV.
    for r in judged:
        r["Parsed"] = str(r["Parsed"])
    report = final + ("\n" + _size_report(judged) if judged else "")
    if unjudged:
        report += "\n\nUNJUDGED ROWS (inference error / empty response):\n" + "\n".join(
            f"  {r['Puzzle ID']} move #{r.get('Move #', '?')} attempt {r.get('Attempt', '?')}: "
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
    run_domain_reduction_judge()
