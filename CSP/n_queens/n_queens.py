"""N-Queens modelled as a Constraint Satisfaction Problem (CSP).

CSP view (the standard row-based formulation)
---------------------------------------------
* Variables  : one per row, named R1 .. Rn. The value of Rr is the column of
               the queen in row r, so "one queen per row" is built in.
* Domains    : the columns 1 .. n.
* Constraints: for every pair of rows (i, j), binary constraints
               - column  : Ri != Rj
               - diagonal: |Ri - Rj| != |i - j|
               Every pair of queens is constrained, even if another queen
               stands between them on the line.

A placement is a dict {row: column} with 1-based ints; rows without a queen
are simply absent. Everything here is deterministic: rows are visited in order
1..n and columns in ascending order.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

Placement = Dict[int, int]


def attack_kind(r1: int, c1: int, r2: int, c2: int) -> Optional[str]:
    """"row", "column" or "diagonal" if queens at (r1, c1) and (r2, c2) clash, else None."""
    if r1 == r2:
        return "row"
    if c1 == c2:
        return "column"
    if abs(r1 - r2) == abs(c1 - c2):
        return "diagonal"
    return None


def placement_from_list(values: Sequence[int]) -> Placement:
    """[0, 3, 0, 1] -> {2: 3, 4: 1} (0 = empty row)."""
    return {r: int(c) for r, c in enumerate(values, 1) if c}


def placement_to_list(placement: Placement, n: int) -> List[int]:
    return [placement.get(r, 0) for r in range(1, n + 1)]


class NQueens:
    """An N-Queens instance: board size n, an initial placement and (optionally)
    a full solution that extends it."""

    def __init__(self, n: int, initial: Optional[Placement] = None,
                 instance_id: Optional[str] = None, solution: Optional[Placement] = None,
                 meta: Optional[dict] = None):
        if n < 1:
            raise ValueError("n must be positive")
        self.n = n
        self.instance_id = instance_id
        self.meta = dict(meta or {})
        self.initial: Placement = self.check_placement(initial or {})
        self.solution: Optional[Placement] = None
        if solution is not None:
            sol = self.check_placement(solution)
            if len(sol) != n or self.conflicts(sol):
                raise ValueError("solution must place n non-attacking queens")
            if any(sol[r] != c for r, c in self.initial.items()):
                raise ValueError("solution does not extend the initial placement")
            self.solution = sol

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @classmethod
    def from_record(cls, record: dict) -> "NQueens":
        core = ("instance_id", "n", "initial_placement", "solution")
        meta = {k: v for k, v in record.items() if k not in core}
        sol = record.get("solution")
        return cls(record["n"], placement_from_list(record["initial_placement"]),
                   record.get("instance_id"), placement_from_list(sol) if sol else None, meta)

    @classmethod
    def load_jsonl(cls, path: Union[str, Path], n: Optional[int] = None) -> List["NQueens"]:
        """All instances of the file (only those of board size ``n`` if given), in file order."""
        with Path(path).open(encoding="utf-8") as f:
            out = [cls.from_record(json.loads(line)) for line in f if line.strip()]
        return [q for q in out if n is None or q.n == n]

    def to_record(self) -> dict:
        return {"instance_id": self.instance_id, "n": self.n, **self.meta,
                "initial_placement": placement_to_list(self.initial, self.n),
                "solution": placement_to_list(self.solution, self.n) if self.solution else None}

    def __repr__(self) -> str:
        return f"NQueens(id={self.instance_id!r}, n={self.n}, queens={len(self.initial)})"

    # ------------------------------------------------------------------ #
    # Structure
    # ------------------------------------------------------------------ #
    @property
    def variables(self) -> List[str]:
        return [f"R{r}" for r in range(1, self.n + 1)]

    @property
    def rows(self) -> List[int]:
        return list(range(1, self.n + 1))

    @property
    def dimension(self) -> str:
        return f"{self.n}x{self.n}"

    def check_placement(self, placement: dict) -> Placement:
        """Validate and normalise: keys rows 1..n (ints or "3" / "R3"), values columns 1..n.
        0 / None mean an empty row. Returned in row order."""
        out = {}
        for r, c in (placement or {}).items():
            if c in (None, 0, "", "0"):
                continue
            row = int(str(r).upper().lstrip("R"))
            col = int(c)
            if not (1 <= row <= self.n and 1 <= col <= self.n):
                raise ValueError(f"queen ({r}, {c}) is off a {self.n}x{self.n} board")
            out[row] = col
        return {r: out[r] for r in sorted(out)}

    def constraints(self) -> List[tuple]:
        """(row i, row j) pairs with i < j; each pair carries a column and a diagonal constraint."""
        return [(i, j) for i in self.rows for j in self.rows if i < j]

    # ------------------------------------------------------------------ #
    # Conflicts
    # ------------------------------------------------------------------ #
    def conflicts(self, placement: dict) -> List[list]:
        """Every attacking pair as [row i, row j, "column" | "diagonal"], i < j, in row order."""
        p = self.check_placement(placement)
        rows = list(p)
        return [[i, j, attack_kind(i, p[i], j, p[j])]
                for a, i in enumerate(rows) for j in rows[a + 1:]
                if attack_kind(i, p[i], j, p[j])]

    def is_consistent(self, placement: dict) -> bool:
        return not self.conflicts(placement)

    # ------------------------------------------------------------------ #
    # Domains (forward checking)
    # ------------------------------------------------------------------ #
    def _domain(self, row: int, p: Placement) -> List[int]:
        if row in p:
            return [p[row]]
        return [c for c in range(1, self.n + 1)
                if all(attack_kind(row, c, r, pc) is None for r, pc in p.items())]

    def domain(self, row: int, placement: Optional[dict] = None) -> List[int]:
        """Columns row ``row`` can still take: its own column if it has a queen,
        else every column not attacked (same column or diagonal) by a placed queen."""
        p = self.initial if placement is None else self.check_placement(placement)
        return self._domain(row, p)

    def domains(self, placement: Optional[dict] = None) -> Dict[str, List[int]]:
        p = self.initial if placement is None else self.check_placement(placement)
        return {f"R{r}": self._domain(r, p) for r in self.rows}

    def domains_json(self, domains: Dict[str, List[int]]) -> str:
        return json.dumps({v: sorted(domains[v]) for v in self.variables})

    def forward_check(self, placement: dict, row: int, col: int):
        """Place a queen at (row, col) and return (domains after, pruned), where
        ``pruned`` maps each empty row that loses columns to the lost columns."""
        p = self.check_placement(placement)
        if row in p:
            raise ValueError(f"row {row} already has a queen")
        before = {r: self._domain(r, p) for r in self.rows}
        after_p = dict(p)
        after_p[row] = col
        after = {r: self._domain(r, after_p) for r in self.rows}
        pruned = {f"R{r}": [c for c in before[r] if c not in after[r]]
                  for r in self.rows if r not in after_p and before[r] != after[r]}
        return {f"R{r}": after[r] for r in self.rows}, pruned

    def changed_by_move(self, placement: dict, row: int, col: int) -> List[str]:
        """The move row plus every empty row whose domain shrinks, in row order."""
        _, pruned = self.forward_check(placement, row, col)
        return sorted([f"R{row}", *pruned], key=lambda v: int(v[1:]))

    # ------------------------------------------------------------------ #
    # Solving (for building / checking data only; the SLM never solves)
    # ------------------------------------------------------------------ #
    def solutions(self, placement: Optional[dict] = None, limit: Optional[int] = None) -> List[Placement]:
        """All full solutions extending ``placement`` (default: the initial one),
        in lexicographic order of the column lists; stops after ``limit``."""
        p = self.initial if placement is None else self.check_placement(placement)
        if self.conflicts(p):
            return []
        n, out = self.n, []
        cols = {c for c in p.values()}
        d1 = {r - c for r, c in p.items()}
        d2 = {r + c for r, c in p.items()}
        cur = dict(p)

        def bt(r):
            if limit is not None and len(out) >= limit:
                return
            if r > n:
                out.append({k: cur[k] for k in sorted(cur)})
                return
            if r in p:
                bt(r + 1)
                return
            for c in range(1, n + 1):
                if c not in cols and r - c not in d1 and r + c not in d2:
                    cols.add(c); d1.add(r - c); d2.add(r + c); cur[r] = c
                    bt(r + 1)
                    cols.discard(c); d1.discard(r - c); d2.discard(r + c); del cur[r]

        bt(1)
        return out

    def count_solutions(self, placement: Optional[dict] = None) -> int:
        return len(self.solutions(placement))

    # ------------------------------------------------------------------ #
    # Text encodings for prompts
    # ------------------------------------------------------------------ #
    def grid_description(self, placement: Optional[dict] = None) -> str:
        """One line per row: "ROW 2: . . Q ." (Q = queen, . = empty square)."""
        p = self.initial if placement is None else self.check_placement(placement)
        return "\n".join(f"ROW {r}: " + " ".join("Q" if p.get(r) == c else "." for c in range(1, self.n + 1))
                         for r in self.rows)

    def coordinates_description(self, placement: Optional[dict] = None) -> str:
        """One line per row: "ROW 2: queen in column 3" or "ROW 4: no queen"."""
        p = self.initial if placement is None else self.check_placement(placement)
        return "\n".join(f"ROW {r}: queen in column {p[r]}" if r in p else f"ROW {r}: no queen"
                         for r in self.rows)

    def describe(self, placement: Optional[dict], encoding: str) -> str:
        if encoding == "grid":
            return self.grid_description(placement)
        if encoding == "coordinates":
            return self.coordinates_description(placement)
        raise ValueError(f"unknown encoding {encoding!r}")

    def __str__(self) -> str:
        return self.grid_description()


# ---------------------------------------------------------------------- #
# Free boards: any set of queen squares (several per row allowed)
# ---------------------------------------------------------------------- #
# A square is a (row, column) tuple, 1-based. Two attack rules are supported:
#   "csp"   : a queen attacks every square on its row, column and diagonals,
#             even if another queen stands in between (the N-Queens CSP view)
#   "chess" : the attack stops at the first queen in the way (that queen is
#             attacked, the squares behind it are not)
ATTACK_RULES = ("csp", "chess")
_DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _step(a: int, b: int) -> int:
    return (b > a) - (b < a)


def is_blocked(a: tuple, b: tuple, queens) -> bool:
    """True if a queen stands strictly between squares a and b (which must share a line)."""
    dr, dc = _step(a[0], b[0]), _step(a[1], b[1])
    r, c = a[0] + dr, a[1] + dc
    while (r, c) != tuple(b):
        if (r, c) in queens:
            return True
        r, c = r + dr, c + dc
    return False


def attacks(a: tuple, b: tuple, queens, rule: str = "csp") -> bool:
    """Does a queen on square a attack square b under ``rule``?"""
    if tuple(a) == tuple(b) or attack_kind(a[0], a[1], b[0], b[1]) is None:
        return False
    return rule == "csp" or not is_blocked(a, b, queens)


def attackers_of(square: tuple, queens, rule: str = "csp") -> list:
    """Queens (other than one on ``square`` itself) that attack ``square``, sorted."""
    qs = set(map(tuple, queens))
    return sorted(q for q in qs if q != tuple(square) and attacks(q, square, qs, rule))


def attacked_empty_squares(queen: tuple, queens, n: int, rule: str = "csp") -> list:
    """Empty squares the queen on ``queen`` attacks, sorted."""
    qs = set(map(tuple, queens))
    out = []
    for dr, dc in _DIRECTIONS:
        r, c = queen[0] + dr, queen[1] + dc
        while 1 <= r <= n and 1 <= c <= n:
            if (r, c) in qs:
                if rule == "chess":
                    break
            else:
                out.append((r, c))
            r, c = r + dr, c + dc
    return sorted(out)


def safe_empty_squares(queens, n: int, rule: str = "csp") -> list:
    """Empty squares attacked by no queen, sorted."""
    qs = set(map(tuple, queens))
    return [(r, c) for r in range(1, n + 1) for c in range(1, n + 1)
            if (r, c) not in qs and not attackers_of((r, c), qs, rule)]


def attacking_pairs(queens, rule: str = "csp") -> list:
    """Every unordered pair of queens that attack each other, as sorted (a, b) tuples."""
    qs = sorted(set(map(tuple, queens)))
    return [(a, b) for i, a in enumerate(qs) for b in qs[i + 1:] if attacks(a, b, set(qs), rule)]


def conflict_profile(queens, n: int, row: int, rule: str = "csp") -> list:
    """With every queen of ``row`` lifted off, how many queens attack (row, c) for c = 1..n
    (the min-conflicts heuristic)."""
    rest = {q for q in map(tuple, queens) if q[0] != row}
    return [len(attackers_of((row, c), rest, rule)) for c in range(1, n + 1)]


def squares_grid(n: int, queens) -> str:
    """One line per row: "ROW 2: . Q . Q" (Q = queen, . = empty square)."""
    qs = set(map(tuple, queens))
    return "\n".join(f"ROW {r}: " + " ".join("Q" if (r, c) in qs else "." for c in range(1, n + 1))
                     for r in range(1, n + 1))


def squares_coordinates(n: int, queens) -> str:
    """One line per row: "ROW 2: queens in columns 2, 4", "ROW 3: queen in column 1" or "ROW 4: no queen"."""
    qs = set(map(tuple, queens))
    lines = []
    for r in range(1, n + 1):
        cols = [c for c in range(1, n + 1) if (r, c) in qs]
        if not cols:
            lines.append(f"ROW {r}: no queen")
        elif len(cols) == 1:
            lines.append(f"ROW {r}: queen in column {cols[0]}")
        else:
            lines.append(f"ROW {r}: queens in columns {', '.join(map(str, cols))}")
    return "\n".join(lines)


def describe_squares(n: int, queens, encoding: str) -> str:
    if encoding == "grid":
        return squares_grid(n, queens)
    if encoding == "coordinates":
        return squares_coordinates(n, queens)
    raise ValueError(f"unknown encoding {encoding!r}")
