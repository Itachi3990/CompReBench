"""Generate the N-Queens dataset: CSP/Datasets/n_queens/instances.jsonl.

72 instances: board sizes n = 4 .. 12, 8 instances per size.
    tier small : n = 4, 5, 6
    tier medium: n = 7, 8, 9
    tier large : n = 10, 11, 12

Each instance is an "N-Queens completion" puzzle, like a sudoku with givens:
    initial_placement : a few queens already on the board (about 20-40% of the
                        rows, at least 1, and at least 3 rows left empty),
                        written as a list of columns per row, 0 = empty row
    solution          : a full solution of n non-attacking queens that
                        extends the initial placement

The initial queens are a random subset of a random solution, so the puzzle
always has at least one completion. Also stored: num_completions (how many
full solutions extend the initial queens) and num_solutions_n (all solutions
of the empty n x n board, a well-known sequence: 2, 10, 4, 40, 92, 352, 724,
2680, 14200 for n = 4 .. 12). No two instances of the same size share an
initial placement.

Deterministic: random.Random(f"{SEED}:{n}") per board size. Rerunning
rewrites the same file. Every record is re-checked before writing.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n_queens import NQueens, placement_to_list  # noqa: E402

SEED = 2029
OUT = Path(__file__).resolve().parent.parent / "Datasets" / "n_queens" / "instances.jsonl"
SIZES = list(range(4, 13))
INSTANCES_PER_SIZE = 8
INITIAL_SHARE = (0.20, 0.40)       # share of rows with a queen in the initial placement
MIN_EMPTY_ROWS = 3
MIN_OPEN_ROWS = 2                  # empty rows that still have >= 2 possible columns
KNOWN_COUNTS = {4: 2, 5: 10, 6: 4, 7: 40, 8: 92, 9: 352, 10: 724, 11: 2680, 12: 14200}


def tier_of(n: int) -> str:
    return "small" if n <= 6 else "medium" if n <= 9 else "large"


def main():
    records = []
    for n in SIZES:
        board = NQueens(n)
        all_solutions = board.solutions()
        assert len(all_solutions) == KNOWN_COUNTS[n], (n, len(all_solutions))
        rng = random.Random(f"{SEED}:{n}")
        lo = max(1, round(INITIAL_SHARE[0] * n))
        hi = max(lo, min(round(INITIAL_SHARE[1] * n), n - MIN_EMPTY_ROWS))
        seen = set()
        for _ in range(100000):
            if len(seen) == INSTANCES_PER_SIZE:
                break
            solution = rng.choice(all_solutions)
            k = rng.randint(lo, hi)
            rows = sorted(rng.sample(range(1, n + 1), k))
            initial = {r: solution[r] for r in rows}
            key = tuple(placement_to_list(initial, n))
            if key in seen:
                continue
            open_rows = [r for r in board.rows if r not in initial and len(board.domain(r, initial)) >= 2]
            if len(open_rows) < MIN_OPEN_ROWS:
                continue                       # too constrained: the moves would be forced
            seen.add(key)
            rec = {
                "instance_id": f"nq_{n:02d}_{len(seen)}",
                "n": n,
                "tier": tier_of(n),
                "num_initial_queens": k,
                "initial_placement": list(key),
                "solution": placement_to_list(solution, n),
                "num_completions": board.count_solutions(initial),
                "num_solutions_n": len(all_solutions),
            }
            verify(rec)
            records.append(rec)
        assert len(seen) == INSTANCES_PER_SIZE, f"not enough distinct instances for n={n}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(records)} instances to {OUT}")
    print(f"{'instance_id':<12} {'n':>3} {'queens':>7} {'completions':>12}  initial_placement")
    for r in records:
        print(f"{r['instance_id']:<12} {r['n']:>3} {r['num_initial_queens']:>7} "
              f"{r['num_completions']:>12}  {r['initial_placement']}")


def verify(rec: dict) -> NQueens:
    """Independent re-check of a record (NQueens also validates the solution)."""
    q = NQueens.from_record(rec)
    n, sol = rec["n"], rec["solution"]
    assert sorted(sol) == list(range(1, n + 1)), "solution must use every column once"
    for i in range(n):
        for j in range(i + 1, n):
            assert abs(sol[i] - sol[j]) != j - i, "two solution queens share a diagonal"
    assert all(c in (0, s) for c, s in zip(rec["initial_placement"], sol))
    k = sum(1 for c in rec["initial_placement"] if c)
    assert k == rec["num_initial_queens"] >= 1 and n - k >= MIN_EMPTY_ROWS
    assert rec["num_completions"] >= 1
    init = q.initial
    assert sum(1 for r in q.rows if r not in init and len(q.domain(r, init)) >= 2) >= MIN_OPEN_ROWS
    return q


if __name__ == "__main__":
    main()
