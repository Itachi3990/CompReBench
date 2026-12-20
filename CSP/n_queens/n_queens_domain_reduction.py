"""CSP Task Type 3 (Domain Reduction / Forward Checking) on N-Queens.

CSP view: one variable per row (R1 .. Rn) whose value is the column of that
row's queen; constraints: no two queens share a column or a diagonal.

For every instance in the dataset (an n x n board with a few queens already
placed), MOVES_PER_INSTANCE moves are chosen. A move puts a queen in an empty
row. The SLM is shown the board and one move, and must write the domain of
every row after the move: a row with a queen keeps only its column; an empty
row keeps every column that no placed queen attacks (same column or diagonal).

Moves are chosen deterministically from MOVE_SEED. The judge
(run_domain_reduction_judge) is fully deterministic: it recomputes the domains
with n_queens.py and compares exactly, with no LLM involved.
"""
import ast
import sys
import os
import json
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
ENCODINGS = ["grid"]                    # "grid" ("ROW 2: . . Q .") and/or "coordinates" ("ROW 2: queen in column 3")
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by board size

# Move generation
MOVES_PER_INSTANCE = 2                  # each move is a separate prompt, in a different row
MOVE_FROM_SOLUTION = True               # True: the move column is the solution column; False: a random legal column
MOVE_SEED = 42                          # each instance uses random.Random(f"{MOVE_SEED}:{instance_id}")

files = common.TaskFiles(LM_STUDIO_MODEL, "nq_domain_reduction")

# ============================================================================
# PROMPT
# ============================================================================

DOMAIN_REDUCTION_PROMPT = """DO NOT USE THE INTERNET.
You are given an N-Queens puzzle on a {n}x{n} chessboard. Some queens are already placed.

N-QUEENS RULES:
- {n} queens must be placed on the board, exactly one queen in each row.
- No two queens may be in the same column.
- No two queens may be on the same diagonal. The squares in row r1, column c1 and in row r2, column c2 are on the same diagonal when the distance between the rows equals the distance between the columns, that is |r1 - r2| = |c1 - c2|.
- These rules apply to every pair of queens, even if another queen stands between them.

BOARD:
Rows are numbered 1 to {n} from top to bottom, and columns 1 to {n} from left to right.
{board_legend}
{board}

MOVE:
A queen is now placed in row {move_row}, column {move_col}. Row {move_row} had no queen before.

YOUR TASK:
After this move, write down the domain of every row. The domain of a row is the list of columns where the queen of that row can still go:
- For a row that has a queen (the rows with a queen on the board above, plus row {move_row} after the move), the domain is only the column of its queen.
- For a row without a queen, the domain is every column from 1 to {n} that is NOT attacked by any placed queen. Remove every column that already contains a queen, and every column whose square in this row is on the same diagonal as a placed queen.
Do not make any other deductions and do not try to solve the puzzle. Only remove columns that a placed queen attacks.

OUTPUT FORMAT:
{explain}The answer is exactly one line that starts with "UPDATED_DOMAINS: " followed by a JSON object:
- It has exactly {n} keys, one per row, in this order: {key_order}. The key Rr stands for row r.
- Each value is a JSON list of column numbers in ascending order. If a row has no possible column left, its value is [].
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical board. DO NOT copy these values. The "..." stands for the remaining rows, which you must write out in full:
UPDATED_DOMAINS: {{"R1": [3], "R2": [1, 4], "R3": [2, 4], ...}}
Do not write anything after the answer.
{closing}"""

BOARD_LEGEND = {
    "grid": 'Each line below is one row, read from left to right (the first symbol is column 1). '
            '"Q" is a queen and "." is an empty square.',
    "coordinates": "Each line below gives the column of the queen in that row, or says that the row has no queen yet.",
}


def build_prompt(q: NQueens, move_row: int, move_col: int, encoding: str = "grid") -> str:
    """Prompt describing the initial board and the move (never the solution)."""
    v = q.variables
    return DOMAIN_REDUCTION_PROMPT.format(explain=af.explain(af.queens_sentences(q.n)), closing=af.closing(af.queens_sentences(q.n)),
        n=q.n,
        board_legend=BOARD_LEGEND[encoding],
        board=q.describe(q.initial, encoding),
        move_row=move_row,
        move_col=move_col,
        key_order=", ".join(v) if q.n <= 4 else f"{v[0]}, {v[1]}, {v[2]}, ..., {v[-1]}",
    )


# ============================================================================
# MOVE GENERATION
# ============================================================================

def choose_moves(q: NQueens, count: int = MOVES_PER_INSTANCE) -> list:
    """Pick ``count`` legal moves on the initial board, each in a different
    empty row, deterministically from MOVE_SEED.

    Rows are drawn without replacement from the empty rows with at least 2
    columns in their domain, so no move is forced; forced rows are used only
    if there are not enough others. The column is the solution column if
    MOVE_FROM_SOLUTION, else a random column from the row's domain. Either way
    it is legal: no placed queen attacks it.

    Returns a list of (row, column).
    """
    rng = random.Random(f"{MOVE_SEED}:{q.instance_id}")
    empties = [r for r in q.rows if r not in q.initial]
    open_rows = [r for r in empties if len(q.domain(r)) >= 2]
    forced = [r for r in empties if len(q.domain(r)) < 2]
    if count > len(empties):
        raise ValueError(f"instance {q.instance_id} has only {len(empties)} empty rows")
    k = min(count, len(open_rows))
    rows = rng.sample(open_rows, k) + rng.sample(forced, count - k)
    moves = []
    for r in rows:
        domain = q.domain(r)
        col = q.solution[r] if MOVE_FROM_SOLUTION and q.solution else rng.choice(domain)
        assert col in domain, "move is not legal"
        moves.append((r, col))
    return moves


def expected_domains_after_move(q: NQueens, move_row: int, move_col: int) -> dict:
    """Ground-truth domains {"R1": [columns], ...} after the move."""
    domains, _ = q.forward_check(q.initial, move_row, move_col)
    return domains


def rows_changed_by_move(q: NQueens, move_row: int, move_col: int) -> list:
    """The move row plus every empty row that loses at least one column."""
    return q.changed_by_move(q.initial, move_row, move_col)


# ============================================================================
# INFERENCE
# ============================================================================

def call_model(prompt: str) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    return common.call_lm_studio(prompt, LM_STUDIO_URL, LM_STUDIO_MODEL, SLM_TEMPERATURE)


def make_combinations() -> list:
    items = []
    for q in common.select_instances(SIZES, NUMBER_OF_INSTANCES_PER_SIZE):
        for i, (r, c) in enumerate(choose_moves(q), 1):
            items.append({"instance_id": q.instance_id, "n": q.n, "tier": q.meta["tier"],
                          "item_number": i, "move_row": r, "move_col": c})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, q: NQueens) -> dict:
    r, c = combo["move_row"], combo["move_col"]
    return {
        "Initial Queens": len(q.initial),
        "Initial Placement": common.placement_to_json(q.initial),
        "Move Row": r,
        "Move Column": c,
        "Move Impact Rows": json.dumps(rows_changed_by_move(q, r, c)),
        "Expected Domains": json.dumps(expected_domains_after_move(q, r, c)),
    }


def run_slm_inference():
    common.run_inference(
        "N-QUEENS DOMAIN REDUCTION TESTER", files, make_combinations,
        lambda c, q: build_prompt(q, c["move_row"], c["move_col"], c["encoding"]),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['n']}x{c['n']}, move: queen in row {c['move_row']}, column {c['move_col']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=MOVE_SEED)


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

LABEL_RE = re.compile(r"UPDATED[_ ]DOMAINS?\W{0,4}?[:=]", re.IGNORECASE)
# A row key: R3, "R3", 'r3', **R3**, "Row 3", ROW_3 followed by ":" or "=".
KEY_RE = re.compile(r"[\"'`*]*\bR(?:OW)?[\s_]*(\d+)\b[\"'`*]*\s*[:=]", re.IGNORECASE)
# A bracketed value: [..], (..) or {..}; group 2 is empty if the closing bracket is missing.
GROUP_RE = re.compile(r"[\[({]([^\[\](){}]*)([\])}])?")


def _row_key(k) -> str:
    m = re.fullmatch(r"\s*(?:R(?:OW)?[\s_]*)?(\d+)\s*", str(k), re.IGNORECASE)
    return f"R{int(m.group(1))}" if m else str(k).strip()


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
    """Strict pass: a well-formed JSON object or Python dict literal after the
    label, else the last object starting with an R1 key. None if it fails."""
    obj_text = _balanced_object(text, label_pos) if label_found else None
    if obj_text is None:
        starts = [m.start() for m in re.finditer(r"\{\s*[\"']?R(?:OW)?[\s_]*1\b", text, re.IGNORECASE)]
        if starts:
            obj_text = _balanced_object(text, starts[-1])
    if obj_text is None:
        return None
    raw, method = None, "none"
    for method, loader in (("json", json.loads), ("python", ast.literal_eval)):
        try:
            raw = loader(obj_text)
            break
        except Exception:
            continue
    if not isinstance(raw, dict):
        return None
    domains, keys, clean = {}, [], True
    for k, v in raw.items():
        key = _row_key(k)
        keys.append(key)
        values = v if isinstance(v, (list, tuple, set)) else [v]
        cols = []
        for x in values:
            if isinstance(x, bool):
                continue
            try:
                cols.append(int(str(x).strip()))
            except ValueError:
                clean = False
        if isinstance(v, set):
            cols.sort()
        if cols != sorted(set(cols)):
            clean = False
        if key in domains:
            clean = False
            continue
        domains[key] = set(cols)
    return {"domains": domains, "keys": keys, "label_found": label_found,
            "clean_values": clean, "method": method}


def _parse_lenient(text: str, label_pos: int, label_found: bool, num_rows):
    """Lenient pass for answers that are not valid JSON: scans for ``row key ->
    bracketed column list`` pairs, so trailing commas, single or missing quotes,
    missing braces, code fences, (..) instead of [..], numbers without brackets
    and a response cut off mid-way (rows written in full before the cut are
    kept) all work. Without a label, scanning starts at the last R1 key and the
    result is accepted only if at least half of the rows were found. If a row is
    written twice, the first one counts."""
    if label_found:
        start = label_pos
    else:
        r1 = [m.start() for m in KEY_RE.finditer(text) if int(m.group(1)) == 1]
        if not r1:
            return None
        start = r1[-1]
    region = text[start:]
    matches = list(KEY_RE.finditer(region))
    if not matches:
        return None
    domains, keys, clean = {}, [], True
    for i, m in enumerate(matches):
        key = f"R{int(m.group(1))}"
        last = i == len(matches) - 1
        end = matches[i + 1].start() if not last else len(region)
        value_text = region[m.end():end]
        group = GROUP_RE.search(value_text)
        if group:
            if last and not group.group(2):
                continue                   # last row cut off before its closing bracket
            col_text = group.group(1)
        else:
            col_text = re.split(r"[}\n]", value_text, 1)[0] if last else value_text
        cols = [int(d) for d in re.findall(r"\d+", col_text)]
        keys.append(key)
        if key in domains:
            clean = False
            continue
        if cols != sorted(set(cols)):
            clean = False
        domains[key] = set(cols)
    if not domains:
        return None
    if not label_found and num_rows and len(domains) < num_rows / 2:
        return None
    return {"domains": domains, "keys": keys, "label_found": label_found,
            "clean_values": clean, "method": "lenient"}


def parse_response(response: str, num_rows=None) -> dict:
    """Extract the domains from a response, tolerating JSON formatting slips.

    First a strict JSON / Python-dict load of the object after the last
    UPDATED_DOMAINS label (or the last object that starts with R1); if that
    fails, a lenient scan (see :func:`_parse_lenient`). Thinking-model
    reasoning before ``</think>`` is ignored. Keys "R3", "Row 3" and "3" all
    mean row 3.

    Returns a dict with:
        domains      {"R1": set of columns, ...} or None if nothing could be parsed
        keys         row keys in the order the model wrote them
        label_found  whether the UPDATED_DOMAINS label was present
        clean_values every list ascending without duplicates, no row written twice
        method       "json", "python", "lenient" (formatting repaired) or "none"
    """
    text = common.strip_reasoning(str(response))
    labels = list(LABEL_RE.finditer(text))
    label_found = bool(labels)
    label_pos = labels[-1].start() if labels else -1
    result = _parse_strict(text, label_pos, label_found)
    if result is None:
        result = _parse_lenient(text, label_pos, label_found, num_rows)
    if result is None:
        return {"domains": None, "keys": [], "label_found": label_found,
                "clean_values": False, "method": "none"}
    return result


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  40 pts → row accuracy        : fraction of all n rows whose domain is exactly right
#  30 pts → move-impact accuracy: fraction of the rows the move changes (the move row plus
#                                 every empty row that loses a column) that are exactly right
#  30 pts → column F1           : F1 over (row, column) pairs. A column wrongly removed is a
#                                 false negative; a column wrongly kept (or one for an unknown
#                                 row) is a false positive. Gives partial credit for near misses.
#  not scored → format check              : 2.5 each for the UPDATED_DOMAINS label, the exact set of row
#                                 keys, the required key order (R1, R2, ...), and clean ascending
#                                 lists. JSON syntax itself is never penalised.
# An unparseable response scores 0.

def score_response(response: str, q: NQueens, move_row: int, move_col: int) -> dict:
    """Score one response against the ground truth recomputed from n_queens.py."""
    expected = {k: set(v) for k, v in expected_domains_after_move(q, move_row, move_col).items()}
    impact = rows_changed_by_move(q, move_row, move_col)
    variables = q.variables
    parsed = parse_response(response, num_rows=len(variables))
    pred = parsed["domains"]
    move_key = f"R{move_row}"

    result = {
        "parsed": pred is not None, "parse_method": parsed["method"],
        "row_score": 0.0, "impact_score": 0.0, "f1_score": 0.0, "format_score": 0.0,
        "total_score": 0.0,
        "rows_correct": 0, "rows_total": len(variables),
        "impact_correct": 0, "impact_total": len(impact),
        "move_row_correct": False,
        "missing_rows": list(variables), "extra_rows": [],
        "wrongly_removed": 0, "wrongly_kept": 0,
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "wrong_rows": [], "impact_rows": impact,
    }
    if pred is None:
        return result

    correct = [v for v in variables if pred.get(v) == expected[v]]
    impact_correct = [v for v in impact if pred.get(v) == expected[v]]
    tp = sum(len(pred.get(v, set()) & expected[v]) for v in variables)
    fn = sum(len(expected[v] - pred.get(v, set())) for v in variables)
    extra = [k for k in pred if k not in expected]
    fp = sum(len(pred.get(v, set()) - expected[v]) for v in variables) + sum(len(pred[k]) for k in extra)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    missing = [v for v in variables if v not in pred]
    exact_keys = not missing and not extra
    in_order = exact_keys and parsed["keys"] == variables
    format_checks = [parsed["label_found"], exact_keys, in_order, parsed["clean_values"]]

    result.update(
        rows_correct=len(correct), impact_correct=len(impact_correct),
        move_row_correct=pred.get(move_key) == expected[move_key],
        missing_rows=missing, extra_rows=extra,
        wrongly_removed=fn, wrongly_kept=fp,
        precision=precision, recall=recall, f1=f1,
        wrong_rows=[{"row": v, "llm": sorted(pred[v]) if v in pred else None,
                     "expected": sorted(expected[v])}
                    for v in variables if pred.get(v) != expected[v]],
        row_score=40 * len(correct) / len(variables),
        impact_score=30 * len(impact_correct) / len(impact),
        f1_score=30 * f1,
        format_score=2.5 * sum(format_checks),
    )
    result["total_score"] = (result["row_score"] + result["impact_score"]
                             + result["f1_score"])
    for key in ("row_score", "impact_score", "f1_score", "format_score", "total_score",
                "precision", "recall", "f1"):
        result[key] = round(result[key], 2 if key.endswith("score") else 4)
    return result


# ============================================================================
# JUDGE
# ============================================================================

SCORE_COLUMNS = [
    "Total Score (100)", "Row Score (40)", "Move Impact Score (30)", "Column F1 Score (30)",
    "Format Check (0-10, not scored)", "Parsed", "Parse Method", "Rows Correct", "Move Impact Correct",
    "Move Impact Perfect", "Move Row Correct", "Columns Wrongly Removed", "Columns Wrongly Kept",
    "Missing Rows", "Extra Rows", "Judge Note",
]
METRICS = [("Move Impact OK", "Move Impact Perfect", "bool"),
           ("Avg Row", "Row Score (40)", "mean"),
           ("Avg Impact", "Move Impact Score (30)", "mean")]


def score_row(row: dict, q: NQueens):
    r, c = int(row["Move Row"]), int(row["Move Column"])
    sc = score_response(row["Raw Response"], q, r, c)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected Domains") and json.loads(row["Expected Domains"]) != \
            expected_domains_after_move(q, r, c):
        note += " | WARNING: logged Expected Domains differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"],
        "Row Score (40)": sc["row_score"],
        "Move Impact Score (30)": sc["impact_score"],
        "Column F1 Score (30)": sc["f1_score"],
        "Format Check (0-10, not scored)": sc["format_score"],
        "Parsed": sc["parsed"],
        "Parse Method": sc["parse_method"],
        "Rows Correct": f"{sc['rows_correct']}/{sc['rows_total']}",
        "Move Impact Correct": f"{sc['impact_correct']}/{sc['impact_total']}",
        "Move Impact Perfect": sc["impact_correct"] == sc["impact_total"],
        "Move Row Correct": sc["move_row_correct"],
        "Columns Wrongly Removed": sc["wrongly_removed"],
        "Columns Wrongly Kept": sc["wrongly_kept"],
        "Missing Rows": json.dumps(sc["missing_rows"]),
        "Extra Rows": json.dumps(sc["extra_rows"]),
        "Judge Note": note,
    }
    detail = "\n".join([
        q.grid_description(),
        f"MOVE: queen in row {r}, column {c}   (rows the move changes: {sc['impact_rows']})",
        f"  Row accuracy (40): {sc['row_score']:.2f}  [{sc['rows_correct']}/{sc['rows_total']}]",
        f"  Move impact  (30): {sc['impact_score']:.2f}  [{sc['impact_correct']}/{sc['impact_total']}]",
        f"  Column F1    (30): {sc['f1_score']:.2f}  [P={sc['precision']:.3f} R={sc['recall']:.3f}  "
        f"wrongly removed={sc['wrongly_removed']} wrongly kept={sc['wrongly_kept']}]",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}  [parse method: {sc['parse_method']}]",
        "  Wrong rows: " + ("none" if not sc["wrong_rows"] else ""),
        *[f"      {w['row']}: LLM={w['llm']}  expected={w['expected']}" for w in sc["wrong_rows"]],
    ])
    return updates, detail


def _parse_stats(judged: list) -> str:
    methods = {}
    for r in judged:
        methods[r["Parse Method"]] = methods.get(r["Parse Method"], 0) + 1
    return ("Parse methods     : " + ", ".join(f"{k}={v}" for k, v in sorted(methods.items()))
            + f"\nRepaired (lenient): {methods.get('lenient', 0)}")


def run_domain_reduction_judge():
    common.run_judge("N-QUEENS DOMAIN REDUCTION", files, SCORE_COLUMNS, score_row, METRICS,
                     extra_report=_parse_stats)


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_domain_reduction_judge()
