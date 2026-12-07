"""Append generated small sudoku puzzles (20 x 4x4, 30 x 6x6) to
sudoku_nikoli/test.jsonl and tag every record with its size.

Deterministic: each size has its own fixed seed, so adding a size never
changes another size's puzzles. Idempotent: previously generated records
(ids starting "4x4_" / "6x6_") are removed before regenerating, so rerunning
yields the same file.

Box shapes: 4x4 uses 2x2 boxes; 6x6 uses boxes of 2 rows x 3 columns.

Every puzzle is checked to have exactly one solution, and that solution is
checked against the sudoku rules and the given clues before writing.
"""
import json
import random
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "Datasets" / "sudoku_nikoli" / "test.jsonl"
# (size label, N, box rows, box cols, count, seed)
SPECS = [
    ("4x4", 4, 2, 2, 20, 2026),
    ("6x6", 6, 2, 3, 30, 2027),
]
SIZE_BY_LEN = {81: "9x9", 36: "6x6", 16: "4x4"}


class Generator:
    def __init__(self, n, box_rows, box_cols):
        self.n, self.br, self.bc = n, box_rows, box_cols
        self.groups = [[r * n + c for c in range(n)] for r in range(n)]
        self.groups += [[r * n + c for r in range(n)] for c in range(n)]
        self.groups += [[(r0 + a) * n + c0 + b
                         for a in range(box_rows) for b in range(box_cols)]
                        for r0 in range(0, n, box_rows)
                        for c0 in range(0, n, box_cols)]
        self.peers = [sorted({j for g in self.groups if i in g for j in g if j != i})
                      for i in range(n * n)]

    def candidates(self, grid, i):
        used = {grid[j] for j in self.peers[i]}
        return [d for d in range(1, self.n + 1) if d not in used]

    def fill(self, grid, rng):
        """Fill a grid by randomized backtracking."""
        try:
            i = grid.index(0)
        except ValueError:
            return True
        opts = self.candidates(grid, i)
        rng.shuffle(opts)
        for d in opts:
            grid[i] = d
            if self.fill(grid, rng):
                return True
        grid[i] = 0
        return False

    def count_solutions(self, grid, limit=2):
        try:
            i = grid.index(0)
        except ValueError:
            return 1
        total = 0
        for d in self.candidates(grid, i):
            grid[i] = d
            total += self.count_solutions(grid, limit)
            grid[i] = 0
            if total >= limit:
                break
        return total

    def is_valid_solution(self, sol, puzzle):
        full = list(range(1, self.n + 1))
        if any(sorted(sol[i] for i in g) != full for g in self.groups):
            return False
        return all(p == 0 or p == s for p, s in zip(puzzle, sol))

    def make_puzzle(self, rng):
        sol = [0] * (self.n * self.n)
        self.fill(sol, rng)
        puzzle = sol[:]
        order = list(range(self.n * self.n))
        rng.shuffle(order)
        for i in order:  # remove clues while the solution stays unique
            keep = puzzle[i]
            puzzle[i] = 0
            if self.count_solutions(puzzle[:]) != 1:
                puzzle[i] = keep
        return puzzle, sol


def to_str(grid):
    return "".join(str(d) if d else "." for d in grid)


def main():
    with PATH.open(encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]
    prefixes = tuple(f"{label}_" for label, *_ in SPECS)
    records = [r for r in records if not r["puzzle_id"].startswith(prefixes)]

    for label, n, br, bc, count, seed in SPECS:
        gen = Generator(n, br, bc)
        rng = random.Random(seed)
        seen = set()
        while len(seen) < count:
            puzzle, sol = gen.make_puzzle(rng)
            assert gen.count_solutions(puzzle[:]) == 1, "puzzle not unique"
            assert gen.is_valid_solution(sol, puzzle), "invalid solution"
            key = to_str(puzzle)
            if key in seen:
                continue
            seen.add(key)
            records.append({"puzzle_id": f"{label}_{len(seen)}",
                            "initial_board": key, "solution": to_str(sol)})

    out = [{"puzzle_id": r["puzzle_id"],
            "size": SIZE_BY_LEN[len(r["initial_board"])],
            "initial_board": r["initial_board"],
            "solution": r["solution"]} for r in records]

    with PATH.open("w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {s: sum(r["size"] == s for r in out) for s in SIZE_BY_LEN.values()}
    print(f"Wrote {len(out)} records {counts} to {PATH}")


if __name__ == "__main__":
    main()
