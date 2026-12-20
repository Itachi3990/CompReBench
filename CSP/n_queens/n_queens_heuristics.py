"""N-Queens variable / value ordering heuristics (MRV and LCV).

CSP view: one variable per row (R1 .. Rn) whose value is the column of that
row's queen; no two queens share a column or a diagonal. The domain of an
empty row is the set of columns no placed queen attacks.

For every instance, STATES_PER_INSTANCE items are built. An item is a random
consistent partial placement (no two queens attack each other and no empty
row has lost all its columns). The SLM must:

  PART 1 (MRV) name the empty row that the Minimum Remaining Values heuristic
         fills next;
  PART 2 (LCV) order the remaining columns of a GIVEN empty row by the Least
         Constraining Value heuristic.

Why each part has exactly one correct answer: the prompt fixes every tie-break.
  MRV: fewest remaining columns -> then the smallest row number. (The usual
       "most constraints on other variables" tie-break is useless here: in
       N-Queens every row constrains every other row, so all rows would tie.)
  LCV: for each remaining column c of the row, count how many options (row,
       column pairs) the OTHER empty rows would lose if the queen went to c: a
       queen removes up to three columns from another row (its column and the
       two diagonals). Columns are ordered from the smallest total to the
       largest; equal totals in ascending column order.

The LCV row is never the MRV answer, so part 2 does not reveal part 1. MRV tie
situations (unique fewest / decided by row number) alternate over the items,
and the LCV totals are not all equal whenever possible.

VARIATIONS: board size n = 4 .. 12, number of queens (15-60% of the rows),
MRV tie situation, LCV informativeness, board encoding (see ENCODINGS).

BIAS CONTROLS
    LCV row      cycles over remaining-column counts (2 / 3 / 4+) and over the
                 top / middle / bottom third of the board.
    Part order   half the items ask LCV first, half MRV first (PART_ORDERS).
    Example      the format example's values are drawn per item and never
                 equal the true answers, so copying it can never score.
    The judge adds "LCV Row Columns" and "LCV Row Position" columns and
    breakdowns by them and by Part Order.
"""
import json
import sys
import os
import math
import random
import re

import n_queens_common as common
from n_queens import NQueens, attack_kind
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
ENCODINGS = ["grid"]                    # "grid" and/or "coordinates"
NUMBER_OF_PROMPTS_PER_ITEM = 1          # same prompt sent this many times (API calls are memoryless)
MAX_PROMPTS_COUNT = None                # None = all prompts; else this many, stratified by MRV tie (sizes interleaved)

# Item generation
STATES_PER_INSTANCE = 2
STATE_SEED = 42                         # item j uses random.Random(f"{STATE_SEED}:{instance_id}:{j}")
QUEEN_SHARE = (0.15, 0.60)              # share of rows holding a queen
MRV_TIE_CYCLE = ["none", "row_number"]
LCV_SIZE_CYCLE = ["2", "3", "4+"]       # wanted number of remaining columns of the LCV row
POSITIONS = ["top", "middle", "bottom"]  # wanted place of the LCV row on the board (thirds)
PART_ORDERS = ["mrv_first", "lcv_first"]  # the two items of an instance get different part orders
STATE_TRIES = 400

files = common.TaskFiles(LM_STUDIO_MODEL, "nq_heuristics")

# ============================================================================
# PROMPT
# ============================================================================

HEURISTICS_PROMPT = """DO NOT USE THE INTERNET.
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
- The remaining columns of an empty row are the columns whose square in that row is NOT attacked by any queen on the board (not in the same column as a queen, and not on the same diagonal as a queen).

YOUR TASK has two parts. The two parts are independent: answer each one on its own. Do not place any queen and do not try to solve the puzzle.

{parts}

OUTPUT FORMAT:
{explain}The answer is exactly two lines:
{format_lines}
Here is an example of the answer (the part after FINAL ANSWER:), for a different hypothetical board. DO NOT copy these values:
{example_lines}
Do not write anything after the answer.
{closing}"""

MRV_PART = """PART {k} (MRV, minimum remaining values): find the empty row that should get a queen next.
1. Choose the empty row with the fewest remaining columns.
2. If several empty rows are tied, choose the one with the smallest row number."""

LCV_PART = """PART {k} (LCV, least constraining value): order the remaining columns of row {lcv_row}.
1. For each remaining column c of row {lcv_row}, imagine a queen in row {lcv_row}, column c. For every OTHER empty row, count how many of its remaining columns this queen would attack. Add these numbers up over all other empty rows.
2. List the remaining columns of row {lcv_row} from the smallest total to the largest total.
3. If two or more columns have the same total (a tie), put the smaller column number first."""

DEFAULT_EXAMPLE = {"mrv": 3, "lcv": [4, 1]}

LEGEND = {
    "grid": 'Each line below is one row, read from left to right (the first symbol is column 1). '
            '"Q" is a queen and "." is an empty square.',
    "coordinates": "Each line below gives the column of the queen in that row, or says that the row has no queen yet.",
}


def build_prompt(n: int, placement: dict, lcv_row: int, encoding: str = "grid",
                 part_order: str = "mrv_first", example: dict = None) -> str:
    """``part_order`` is "mrv_first" or "lcv_first"; ``example`` holds the
    values of the format example ({"mrv": row, "lcv": [columns]})."""
    ex = example or DEFAULT_EXAMPLE
    mrv_k, lcv_k = (1, 2) if part_order == "mrv_first" else (2, 1)
    mrv = (MRV_PART.format(k=mrv_k), f"MRV_ROW: the row number you chose in part {mrv_k}", f"MRV_ROW: {ex['mrv']}")
    lcv = (LCV_PART.format(k=lcv_k, lcv_row=lcv_row),
           f"LCV_ORDER: a JSON list of the remaining columns of row {lcv_row}, in the order of part {lcv_k}",
           f"LCV_ORDER: {json.dumps(ex['lcv'])}")
    first, second = (mrv, lcv) if part_order == "mrv_first" else (lcv, mrv)
    return HEURISTICS_PROMPT.format(explain=af.explain(af.queens_sentences(n)), closing=af.closing(af.queens_sentences(n)), n=n, legend=LEGEND[encoding], board=NQueens(n).describe(placement, encoding),
                                    parts=first[0] + "\n\n" + second[0], format_lines=first[1] + "\n" + second[1],
                                    example_lines=first[2] + "\n" + second[2])


# ============================================================================
# GROUND TRUTH
# ============================================================================

def mrv_choice(n: int, placement: dict) -> dict:
    """{"row", "remaining", "tie_break"} with tie_break "none" or "row_number"."""
    b = NQueens(n)
    empty = [r for r in b.rows if r not in placement]
    size = {r: len(b.domain(r, placement)) for r in empty}
    fewest = min(size.values())
    tied = [r for r in empty if size[r] == fewest]
    return {"row": tied[0], "remaining": fewest, "tie_break": "none" if len(tied) == 1 else "row_number"}


def lcv_order(n: int, placement: dict, row: int) -> dict:
    """{"order", "counts", "informative"}: counts[c] = options the other empty rows lose."""
    b = NQueens(n)
    others = {r: b.domain(r, placement) for r in b.rows if r not in placement and r != row}
    counts = {c: sum(1 for r, dom in others.items() for x in dom if attack_kind(row, c, r, x))
              for c in b.domain(row, placement)}
    order = sorted(counts, key=lambda c: (counts[c], c))
    return {"order": order, "counts": counts, "informative": len(set(counts.values())) > 1}


def expected_answers(n: int, placement: dict, lcv_row: int) -> dict:
    return {"mrv": mrv_choice(n, placement), "lcv": lcv_order(n, placement, lcv_row)}


# ============================================================================
# ITEM GENERATION
# ============================================================================

def _random_open_placement(b: NQueens, k: int, rng: random.Random):
    p = {}
    for _ in range(k):
        rows = [r for r in b.rows if r not in p and b.domain(r, p)]
        if not rows:
            return None
        r = rng.choice(rows)
        p[r] = rng.choice(b.domain(r, p))
    if any(not b.domain(r, p) for r in b.rows if r not in p):
        return None                            # a wiped-out row: not a valid MRV state
    return dict(sorted(p.items()))


def make_items(q: NQueens, global_index: int) -> list:
    """STATES_PER_INSTANCE items: the first random open placement that matches
    the target MRV tie situation and has an informative LCV row (fallback: the
    best match). At least 3 rows stay empty."""
    b = NQueens(q.n)
    items = []
    for j in range(1, STATES_PER_INSTANCE + 1):
        slot = global_index * STATES_PER_INSTANCE + j - 1
        target = MRV_TIE_CYCLE[slot % len(MRV_TIE_CYCLE)]
        want_pos = POSITIONS[slot % len(POSITIONS)]
        want_size = LCV_SIZE_CYCLE[(slot // len(POSITIONS)) % len(LCV_SIZE_CYCLE)]
        rng = random.Random(f"{STATE_SEED}:{q.instance_id}:{j}")
        best, best_rank = None, None
        for _ in range(STATE_TRIES):
            lo = max(1, math.ceil(QUEEN_SHARE[0] * q.n))
            hi = max(lo, min(math.floor(QUEEN_SHARE[1] * q.n), q.n - 3))
            p = _random_open_placement(b, rng.randint(lo, hi), rng)
            if p is None:
                continue
            mrv = mrv_choice(q.n, p)
            options = [r for r in b.rows if r not in p and r != mrv["row"] and len(b.domain(r, p)) >= 2]
            if not options:
                continue
            lcv_row, key = _pick_lcv_row(q.n, p, options, want_size, want_pos, rng)
            rank = (mrv["tie_break"] == target,) + key
            if best_rank is None or rank > best_rank:
                best, best_rank = (p, lcv_row), rank
            if all(rank):
                break
        if best is None:
            raise RuntimeError(f"no heuristics item {j} for {q.instance_id}")
        p, lcv_row = best
        truth = expected_answers(q.n, p, lcv_row)
        ex_rng = random.Random(f"{STATE_SEED}:{q.instance_id}:{j}:example")
        items.append({"item_number": j, "placement": {str(r): c for r, c in p.items()},
                      "lcv_row": lcv_row, "target_tie": target,
                      "tie": truth["mrv"]["tie_break"],
                      "target_size": want_size, "target_position": want_pos,
                      "part_order": PART_ORDERS[(global_index + j) % 2],
                      "example": _example(q.n, {truth["mrv"]["row"], lcv_row}, truth["lcv"]["order"], ex_rng)})
    return items


def size_bucket(k: int) -> str:
    """Number of remaining columns of the LCV row as a difficulty bucket."""
    return "2" if k <= 2 else "3" if k == 3 else "4+"


def position_of(n: int, row: int) -> str:
    """Which third of the board the row is in."""
    return POSITIONS[min(2, 3 * (row - 1) // n)]


def _pick_lcv_row(n, p, options, want_size, want_pos, rng):
    """The LCV row among ``options``, preferring (in this order) an informative
    row, the wanted number of remaining columns, the wanted position."""
    b = NQueens(n)
    groups = {}
    for r in options:
        key = (size_bucket(len(b.domain(r, p))) == want_size, position_of(n, r) == want_pos)
        groups.setdefault(key, []).append(r)
    for key in sorted(groups, reverse=True):
        informative = [r for r in groups[key] if lcv_order(n, p, r)["informative"]]
        if informative:
            return rng.choice(informative), (True,) + key
    key = max(groups)
    return rng.choice(groups[key]), (False,) + key


def _example(n: int, exclude: set, true_order: list, rng: random.Random) -> dict:
    """Values for the format example that are NOT the true answers."""
    rows = [r for r in range(1, n + 1) if r not in exclude]
    while True:
        order = rng.sample(range(1, n + 1), rng.choice([2, 3]))
        if order != true_order:
            return {"mrv": rng.choice(rows), "lcv": order}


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
        for it in make_items(q, order.index(q.instance_id)):
            items.append({"instance_id": q.instance_id, "n": q.n, "tier": q.meta["tier"], **it})
    return common.expand_items(items, ENCODINGS, NUMBER_OF_PROMPTS_PER_ITEM)


def csv_fields(combo: dict, q: NQueens) -> dict:
    p = _placement(combo)
    exp = expected_answers(q.n, p, combo["lcv_row"])
    return {
        "Placement": common.placement_to_json(p),
        "Queens": len(p),
        "LCV Row": combo["lcv_row"],
        "Expected MRV Row": exp["mrv"]["row"],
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
        "N-QUEENS HEURISTICS (MRV / LCV) TESTER", files, make_combinations,
        lambda c, q: build_prompt(q.n, _placement(c), c["lcv_row"], c["encoding"],
                                  c.get("part_order", "mrv_first"), c.get("example")),
        csv_fields, lambda prompt: call_model(prompt),
        lambda c: f"({c['n']}x{c['n']}, {len(c['placement'])} queens, LCV row {c['lcv_row']})",
        max_prompts=MAX_PROMPTS_COUNT, seed=STATE_SEED,
        stratum_of=lambda c: c["tie"], substratum_of=lambda c: c["n"])


# ============================================================================
# RESPONSE PARSING (tolerant of formatting slips)
# ============================================================================

MRV_RE = re.compile(r"\bMRV(?:[_ ]?ROW)?\b\W{0,6}?[:=][^\n\w]{0,8}(?:ROW\s*|R\s*)?(\d+)", re.IGNORECASE)
LCV_LABEL_RE = re.compile(r"\bLCV(?:[_ ]?ORDER)?\b\W{0,6}?[:=]", re.IGNORECASE)


def parse_response(response: str) -> dict:
    """MRV: the last "MRV_ROW: r" ("row 3", "R3" accepted). LCV: the numbers
    after the last "LCV_ORDER:" label, up to the end of that line (or of the
    list if it spans lines). A repeated column counts once and makes the list
    unclean."""
    text = common.strip_reasoning(str(response))
    out = {"mrv": None, "lcv": None, "mrv_label": False, "lcv_label": False, "lcv_clean": False}
    m = list(MRV_RE.finditer(text))
    if m:
        out["mrv_label"] = True
        out["mrv"] = int(m[-1].group(1))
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
        cols = [int(x) for x in re.findall(r"\d+", region)]
        order = list(dict.fromkeys(cols))
        out["lcv"] = order
        out["lcv_clean"] = len(order) == len(cols)
    return out


# ============================================================================
# SCORING SCHEME  (100-point rubric, fully deterministic)
# ============================================================================
#  50 pts → MRV row    : exactly the row chosen by the MRV rules
#  50 pts → LCV order  : exactly right = 50; otherwise 20 x Jaccard similarity between the
#                        listed and the true remaining columns + 30 x the share of column
#                        pairs (from the true order) in the same relative order in the answer
#  not scored → format check     : 5 for an MRV_ROW line, 5 for an LCV_ORDER line without repeats

def score_response(response: str, n: int, placement: dict, lcv_row: int) -> dict:
    exp = expected_answers(n, placement, lcv_row)
    true_mrv, true_order = exp["mrv"]["row"], exp["lcv"]["order"]
    p = parse_response(response)
    pred = p["lcv"] or []
    pset, tset = set(pred), set(true_order)
    jaccard = len(pset & tset) / len(pset | tset) if pset | tset else 0.0
    pairs = [(a, b) for i, a in enumerate(true_order) for b in true_order[i + 1:]]
    pos = {c: i for i, c in enumerate(pred)}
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
    "LLM MRV Row", "MRV Correct", "LLM LCV Order", "LCV Exact", "LCV Pairs In Order",
    "LCV Row Columns", "LCV Row Position", "Parsed", "Judge Note",
]
METRICS = [("MRV Acc", "MRV Correct", "bool"), ("LCV Exact", "LCV Exact", "bool"),
           ("Avg LCV", "LCV Score (50)", "mean")]


def score_row(row: dict, q: NQueens):
    p = common.placement_from_json(row["Placement"])
    lcv_row = int(row["LCV Row"])
    sc = score_response(row["Raw Response"], q.n, p, lcv_row)
    note = "ok" if sc["parsed"] else "could not parse response"
    if row.get("Expected MRV Row") and (int(row["Expected MRV Row"]) != sc["expected_mrv"]
                                        or json.loads(row["Expected LCV Order"]) != sc["expected_lcv"]):
        note += " | WARNING: logged expected answers differ from recomputed ground truth"
    updates = {
        "Total Score (100)": sc["total_score"], "MRV Score (50)": sc["mrv_score"],
        "LCV Score (50)": sc["lcv_score"], "Format Check (0-10, not scored)": sc["format_score"],
        "LLM MRV Row": sc["mrv"] if sc["mrv"] is not None else "", "MRV Correct": sc["mrv_correct"],
        "LLM LCV Order": json.dumps(sc["lcv"]) if sc["lcv"] is not None else "",
        "LCV Exact": sc["lcv_exact"], "LCV Pairs In Order": sc["pairs_in_order"],
        "LCV Row Columns": size_bucket(len(NQueens(q.n).domain(lcv_row, p))),
        "LCV Row Position": position_of(q.n, lcv_row),
        "Parsed": sc["parsed"], "Judge Note": note,
    }
    b = NQueens(q.n)
    detail = "\n".join([
        b.grid_description(p),
        "  remaining columns: " + json.dumps({k: v for k, v in b.domains(p).items() if int(k[1:]) not in p}),
        f"  MRV (50): {sc['mrv_score']:.2f}  [LLM={sc['mrv']}  expected={sc['expected_mrv']}  "
        f"({sc['mrv_remaining']} remaining, tie decided by: {sc['mrv_tie_break']})]",
        f"  LCV (50): {sc['lcv_score']:.2f}  [row {lcv_row}, totals {sc['lcv_counts']}]",
        f"      expected : {sc['expected_lcv']}",
        f"      LLM      : {sc['lcv']}   (pairs in order {sc['pairs_in_order']})",
        f"  Format check (0-10, not scored): {sc['format_score']:.2f}",
    ])
    return updates, detail


def run_heuristics_judge():
    common.run_judge(
        "N-QUEENS HEURISTICS (MRV / LCV)", files, SCORE_COLUMNS, score_row, METRICS,
        extra_breakdowns=[
            ("MRV Tie Break", "BREAKDOWN BY MRV TIE SITUATION (none = unique fewest; row_number = decided by "
             "the smallest row)", MRV_TIE_CYCLE),
            ("LCV Informative", "BREAKDOWN BY LCV INFORMATIVENESS (False = all totals equal)", ["True", "False"]),
            ("LCV Row Columns", "BREAKDOWN BY TARGET DIFFICULTY (number of remaining columns of the LCV row)",
             LCV_SIZE_CYCLE),
            ("LCV Row Position", "BREAKDOWN BY TARGET POSITION (third of the board the LCV row is in)", POSITIONS),
            ("Part Order", "BREAKDOWN BY PART ORDER (which question came first in the prompt)", PART_ORDERS),
        ])


if __name__ == "__main__":
    # Comment out either function as needed
    run_slm_inference()
    run_heuristics_judge()
