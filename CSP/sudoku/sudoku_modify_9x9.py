"""Modify the 100 real Nikoli 9x9 puzzles of Datasets/sudoku_nikoli/test.jsonl so that the
starting grids are no longer the published ones (published puzzles may be in a model's
training data).

For every 9x9 puzzle, deterministically (random.Random(f"{SEED}:{original id}")):
    1. erase 1 or 2 of the given digits (the cells become empty);
    2. fill 1 or 2 other empty cells with their digit from the solution (new givens);
    3. keep the result only if it still has exactly ONE solution (checked with the
       solver in sudoku.py; filling never adds solutions, erasing might), else retry.
The solution is still the unique solution of the new grid.
    4. relabel the digits: apply one random permutation of 1-9 with NO fixed point (no digit
       keeps its value) to the board and the solution. Sudoku rules do not care which symbols
       are used, so the puzzle stays equally hard, but the grid no longer looks like the
       published one. Seed: random.Random(f"{SEED}:digits:{original id}").
    5. shuffle the layout: reorder the three row bands, the rows inside each band, the three
       column stacks and the columns inside each stack (the symmetries that keep a classic
       Sudoku valid and keep it with exactly one solution). The result is no longer the
       published grid even up to renaming digits. Seed: f"{SEED}:layout:{original id}".

The record gets:
    puzzle_id     "<original id>_modified"
    source_id     the original Nikoli id
    modification  {"erased": [cells], "added": [cells]} for traceability (cell positions,
                  they do not change under relabeling; "added" digits are in the ORIGINAL labels)
    digit_map     {"1": "7", ...} original digit -> digit now used in board and solution
    row_order     9 numbers: row_order[i] = the ORIGINAL row (1-9) that is now row i+1
    col_order     the same for columns
    The cells in "modification" are in the FINAL grid's coordinates (after step 5).
4x4 and 6x6 puzzles (synthetic) are not touched. Running the script again changes
nothing: puzzles that already have a digit_map are skipped (steps 1-3 are skipped for ids that already
end in "_modified"; steps 4 and 5 are each applied to any record that lacks digit_map / row_order).

    python CSP/sudoku/sudoku_modify_9x9.py
"""
import json
import os
import random

from sudoku import Sudoku

SEED = 2030
TRIES = 500
HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(os.path.dirname(HERE), "Datasets", "sudoku_nikoli", "test.jsonl")


def cell_name(i: int) -> str:
    return f"R{i // 9 + 1}C{i % 9 + 1}"


def modify(record: dict) -> dict:
    board, solution = record["initial_board"], record["solution"]
    rng = random.Random(f"{SEED}:{record['puzzle_id']}")
    givens = [i for i, ch in enumerate(board) if ch != "."]
    empties = [i for i, ch in enumerate(board) if ch == "."]
    for _ in range(TRIES):
        erased = sorted(rng.sample(givens, rng.randint(1, 2)))
        added = sorted(rng.sample(empties, rng.randint(1, 2)))
        cells = list(board)
        for i in erased:
            cells[i] = "."
        for i in added:
            cells[i] = solution[i]
        new_board = "".join(cells)
        if Sudoku.from_string(new_board, solution).has_unique_solution():
            break
    else:
        raise RuntimeError(f"{record['puzzle_id']}: no unique modification found")
    return {"puzzle_id": record["puzzle_id"] + "_modified", "size": record["size"],
            "initial_board": new_board, "solution": solution,
            "source_id": record["puzzle_id"],
            "modification": {"erased": [cell_name(i) for i in erased], "added": [cell_name(i) for i in added]}}


def relabel(record: dict) -> dict:
    """Step 4: apply a random fixed-point-free permutation of the digits 1-9."""
    rng = random.Random(f"{SEED}:digits:{record['source_id']}")
    digits = "123456789"
    while True:
        perm = rng.sample(digits, 9)
        if all(a != b for a, b in zip(digits, perm)):
            break
    table = str.maketrans(digits, "".join(perm))
    out = dict(record)
    out["initial_board"] = record["initial_board"].translate(table)
    out["solution"] = record["solution"].translate(table)
    out["digit_map"] = dict(zip(digits, perm))
    return out


def shuffled_order(rng: random.Random) -> list:
    """0-based order of 9 lines: bands shuffled, lines inside each band shuffled, never the identity."""
    while True:
        bands = rng.sample(range(3), 3)
        order = [b * 3 + k for b in bands for k in rng.sample(range(3), 3)]
        if order != list(range(9)):
            return order


def reshuffle(record: dict) -> dict:
    """Step 5: permute rows (within bands, and the bands) and columns (within stacks, and the stacks)."""
    rng = random.Random(f"{SEED}:layout:{record['source_id']}")
    rows, cols = shuffled_order(rng), shuffled_order(rng)
    def move(grid):
        return "".join(grid[r * 9 + c] for r in rows for c in cols)
    new_row = {old: new for new, old in enumerate(rows)}
    new_col = {old: new for new, old in enumerate(cols)}
    def move_cell(name):                      # "R3C5" -> its place in the new grid
        r, c = int(name[1]) - 1, int(name[3]) - 1
        return f"R{new_row[r] + 1}C{new_col[c] + 1}"
    out = dict(record)
    out["initial_board"], out["solution"] = move(record["initial_board"]), move(record["solution"])
    out["modification"] = {k: sorted(move_cell(x) for x in v) for k, v in record["modification"].items()}
    out["row_order"] = [r + 1 for r in rows]
    out["col_order"] = [c + 1 for c in cols]
    return out


def main():
    with open(DATASET, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    out, changed, relabeled, reshuffled = [], 0, 0, 0
    for r in records:
        if r["size"] == "9x9" and not r["puzzle_id"].endswith("_modified"):
            r = modify(r)
            changed += 1
        if r["size"] == "9x9" and "digit_map" not in r:
            r = relabel(r)
            relabeled += 1
        if r["size"] == "9x9" and "row_order" not in r:
            r = reshuffle(r)
            reshuffled += 1
        out.append(r)
    # checks before writing
    for r in out:
        s = Sudoku.from_string(r["initial_board"], r["solution"])
        assert all(b in (".", c) for b, c in zip(r["initial_board"], r["solution"])), r["puzzle_id"]
        assert s.has_unique_solution(), r["puzzle_id"]
    assert len({r["puzzle_id"] for r in out}) == len(out)
    with open(DATASET, "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"modified {changed} puzzles, relabeled {relabeled}, reshuffled {reshuffled}; {len(out)} records written to {DATASET}")


if __name__ == "__main__":
    main()
