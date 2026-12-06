"""Sudoku modelled as a Constraint Satisfaction Problem (CSP).

CSP view
--------
* Variables  : one per cell, named ``R{row}C{col}`` (1-indexed), e.g. ``R1C1``.
               Every cell is a variable, including the givens; the givens are
               simply pre-assigned (an N x N grid always has N*N variables).
* Domains    : ``{1..N}`` for every variable. A given's domain is the single
               value it is fixed to.
* Constraints: one ``AllDifferent`` global constraint per row, per column and
               per box (3N in total). Each one can be broken into pairwise
               ``!=`` binary constraints between cells that share a unit
               ("peers").

Everything in this module is deterministic: cells are visited in row-major
order, values in ascending order, and constraints in the order
rows -> columns -> boxes. Nothing is random, so the same puzzle always gives
the same domains, constraint lists, encodings and solver statistics.

Supports any N x N grid whose boxes are rectangular: 4x4 (2x2 boxes),
6x6 (2x3), 9x9 (3x3), ... Text boards (``"7..6....8..."``) are limited to
N <= 9, with one character per cell.
"""
from __future__ import annotations

import json
import math
from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

Cell = Tuple[int, int]                    # 0-indexed (row, col)
CellRef = Union[Cell, str]                # (row, col) or "R1C1"
Domains = Dict[str, List[int]]            # variable name -> sorted values
Grid = List[List[int]]                    # 0 means empty

EMPTY_CHARS = ".0"


class Sudoku:
    """An N x N Sudoku puzzle with CSP-oriented helpers."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self, grid: Sequence[Sequence[int]],
                 solution: Optional[Sequence[Sequence[int]]] = None,
                 puzzle_id: Optional[str] = None,
                 box_shape: Optional[Tuple[int, int]] = None):
        """
        Args:
            grid: N x N grid of ints, where 0 means an empty cell.
            solution: optional N x N reference solution.
            puzzle_id: optional identifier.
            box_shape: (box_rows, box_cols). If omitted, it is inferred from N:
                box_rows is the largest divisor of N that is <= sqrt(N).
        """
        n = len(grid)
        if n == 0 or any(len(row) != n for row in grid):
            raise ValueError("grid must be a non-empty N x N square")

        if box_shape is None:
            box_rows = max(d for d in range(1, math.isqrt(n) + 1) if n % d == 0)
            box_shape = (box_rows, n // box_rows)
        if box_shape[0] * box_shape[1] != n:
            raise ValueError(f"box shape {box_shape} does not tile a {n}x{n} grid")

        self.size: int = n
        self.box_rows, self.box_cols = box_shape
        self.puzzle_id = puzzle_id

        self._initial: Grid = [[self._check_value(v, allow_empty=True) for v in row]
                               for row in grid]
        self._grid: Grid = [row[:] for row in self._initial]
        self._solution: Optional[Grid] = None
        if solution is not None:
            if len(solution) != n or any(len(r) != n for r in solution):
                raise ValueError("solution must have the same shape as grid")
            self._solution = [[self._check_value(v, allow_empty=False) for v in row]
                              for row in solution]

        # Precomputed structure (row-major, deterministic).
        self._cells: List[Cell] = [(r, c) for r in range(n) for c in range(n)]
        self._units: List[Tuple[str, int, List[Cell]]] = self._build_units()
        self._units_of: Dict[Cell, List[int]] = {cell: [] for cell in self._cells}
        for i, (_, _, unit_cells) in enumerate(self._units):
            for cell in unit_cells:
                self._units_of[cell].append(i)
        self._peers: Dict[Cell, List[Cell]] = {
            cell: sorted({p for i in self._units_of[cell]
                          for p in self._units[i][2] if p != cell})
            for cell in self._cells
        }

    @classmethod
    def from_string(cls, board: str, solution: Optional[str] = None,
                    puzzle_id: Optional[str] = None,
                    box_shape: Optional[Tuple[int, int]] = None) -> "Sudoku":
        """Build from a row-major string such as ``"7..6....8..."``.

        Empty cells may be ``.`` or ``0``. Whitespace is ignored.
        """
        grid = cls._parse_board(board)
        sol = cls._parse_board(solution) if solution is not None else None
        return cls(grid, sol, puzzle_id, box_shape)

    @classmethod
    def from_record(cls, record: dict) -> "Sudoku":
        """Build from a JSONL record with keys ``initial_board``, optional
        ``solution`` and optional ``puzzle_id``."""
        return cls.from_string(record["initial_board"], record.get("solution"),
                               record.get("puzzle_id"))

    @classmethod
    def load_jsonl(cls, path: Union[str, Path],
                   size: Optional[str] = None) -> List["Sudoku"]:
        """Load every puzzle from a JSONL file, in file order.

        Args:
            size: if given (e.g. ``"4x4"``), keep only records with that ``size``.
        """
        puzzles = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if size is None or record.get("size") == size:
                    puzzles.append(cls.from_record(record))
        return puzzles

    @staticmethod
    def _parse_board(board: str) -> Grid:
        chars = [ch for ch in board if not ch.isspace()]
        n = math.isqrt(len(chars))
        if n * n != len(chars) or n == 0:
            raise ValueError(f"board length {len(chars)} is not a perfect square")
        if n > 9:
            raise ValueError("string boards support at most 9x9; pass a grid instead")
        values = []
        for ch in chars:
            if ch in EMPTY_CHARS:
                values.append(0)
            elif ch.isdigit():
                values.append(int(ch))
            else:
                raise ValueError(f"invalid board character {ch!r}")
        return [values[r * n:(r + 1) * n] for r in range(n)]

    def _check_value(self, v, allow_empty: bool) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"cell values must be ints, got {v!r}")
        lo = 0 if allow_empty else 1
        if not lo <= v <= self.size:
            raise ValueError(f"cell value {v} outside {lo}..{self.size}")
        return v

    def _build_units(self) -> List[Tuple[str, int, List[Cell]]]:
        n, br, bc = self.size, self.box_rows, self.box_cols
        units = []
        for r in range(n):
            units.append(("row", r + 1, [(r, c) for c in range(n)]))
        for c in range(n):
            units.append(("column", c + 1, [(r, c) for r in range(n)]))
        for b in range(n):
            r0, c0 = (b // (n // bc)) * br, (b % (n // bc)) * bc
            units.append(("box", b + 1, [(r0 + i, c0 + j)
                                         for i in range(br) for j in range(bc)]))
        return units

    # ------------------------------------------------------------------ #
    # Serialization / dunder methods
    # ------------------------------------------------------------------ #
    def to_string(self, initial: bool = False) -> str:
        """Row-major board string with ``.`` for empty cells."""
        grid = self._initial if initial else self._grid
        return "".join(str(v) if v else "." for row in grid for v in row)

    def solution_string(self) -> Optional[str]:
        if self._solution is None:
            return None
        return "".join(str(v) for row in self._solution for v in row)

    def to_record(self) -> dict:
        """Record in the dataset's JSONL format (uses the initial board)."""
        return {"puzzle_id": self.puzzle_id, "size": self.dimension,
                "initial_board": self.to_string(initial=True),
                "solution": self.solution_string()}

    def copy(self) -> "Sudoku":
        clone = Sudoku(self._initial, self._solution, self.puzzle_id,
                       (self.box_rows, self.box_cols))
        clone._grid = [row[:] for row in self._grid]
        return clone

    def __repr__(self) -> str:
        return (f"Sudoku(id={self.puzzle_id!r}, size={self.dimension}, "
                f"givens={self.pre_assigned_count}, filled={self.filled_count})")

    def __str__(self) -> str:
        return self.pretty()

    def __eq__(self, other) -> bool:
        return (isinstance(other, Sudoku) and self._grid == other._grid
                and self._initial == other._initial
                and (self.box_rows, self.box_cols) == (other.box_rows, other.box_cols))

    def pretty(self, grid: Optional[Grid] = None) -> str:
        """Human-readable grid with box separators."""
        grid = self._grid if grid is None else grid
        n, br, bc = self.size, self.box_rows, self.box_cols
        width = len(str(n))
        sep = "+".join("-" * (bc * (width + 1) + 1) for _ in range(n // bc))
        lines = []
        for r in range(n):
            if r and r % br == 0:
                lines.append(sep)
            chunks = []
            for b in range(n // bc):
                cells = grid[r][b * bc:(b + 1) * bc]
                text = [(str(v) if v else ".").rjust(width) for v in cells]
                chunks.append(" " + " ".join(text) + " ")
            lines.append("|".join(chunks))
        return "\n".join(lines)

    def row_description(self, initial: bool = False, empty: str = ".") -> str:
        """One line per row, e.g. for a 4x4 grid::

            ROW 1: .4..
            ROW 2: ...4

        Args:
            initial: describe the initial board, not the current one.
            empty: character used for empty cells.
        """
        grid = self._initial if initial else self._grid
        return "\n".join(f"ROW {r + 1}: " + "".join(str(v) if v else empty for v in row)
                         for r, row in enumerate(grid))

    def box_layout_description(self) -> str:
        """One line per box giving its row and column ranges (1-indexed), e.g.
        ``BOX 1: rows 1-2, columns 1-3``."""
        lines = []
        for kind, idx, unit in self._units:
            if kind != "box":
                continue
            r0, c0 = unit[0]
            r1, c1 = unit[-1]
            lines.append(f"BOX {idx}: rows {r0 + 1}-{r1 + 1}, columns {c0 + 1}-{c1 + 1}")
        return "\n".join(lines)

    def box_map_description(self, label: str = "") -> str:
        """The box number (1-based) of every cell, in the same layout as
        :meth:`row_description`, e.g. for a 4x4 grid::

            ROW 1: 1122
            ROW 2: 1122
            ROW 3: 3344
            ROW 4: 3344

        Two cells with the same number are in the same box. Boxes are numbered
        row-major, matching :meth:`box_index` and the "box" entries of
        :meth:`violations`. Digits are joined with spaces when N > 9.

        Args:
            label: text inserted before the colon of each line, e.g.
                ``" BOX NUMBERS"`` gives ``ROW 1 BOX NUMBERS: 1122`` so the map
                cannot be mistaken for the grid itself.
        """
        joiner = "" if self.size <= 9 else " "
        return "\n".join(
            f"ROW {r + 1}{label}: " + joiner.join(str(self.box_index((r, c)) + 1)
                                           for c in range(self.size))
            for r in range(self.size))

    def domains_json(self, domains: Optional[Domains] = None) -> str:
        """Domains as one-line JSON, keys row-major (R1C1, R1C2, ...) and
        values ascending. Defaults to :meth:`domains`."""
        doms = domains if domains is not None else self.domains()
        return json.dumps({var: sorted(doms[var]) for var in self.variables})

    # ------------------------------------------------------------------ #
    # Basic properties
    # ------------------------------------------------------------------ #
    @property
    def dimension(self) -> str:
        """``"9x9"``, ``"4x4"``, ..."""
        return f"{self.size}x{self.size}"

    @property
    def grid(self) -> Grid:
        """A copy of the current grid (0 = empty)."""
        return [row[:] for row in self._grid]

    @property
    def initial_grid(self) -> Grid:
        return [row[:] for row in self._initial]

    @property
    def solution(self) -> Optional[Grid]:
        return None if self._solution is None else [row[:] for row in self._solution]

    @property
    def values(self) -> List[int]:
        """The full domain ``[1..N]``."""
        return list(range(1, self.size + 1))

    @property
    def cells(self) -> List[Cell]:
        return list(self._cells)

    # ------------------------------------------------------------------ #
    # Variables
    # ------------------------------------------------------------------ #
    @staticmethod
    def var_name(cell: Cell) -> str:
        """(0, 0) -> ``"R1C1"``."""
        return f"R{cell[0] + 1}C{cell[1] + 1}"

    def cell_of(self, ref: CellRef) -> Cell:
        """Accept ``(row, col)`` (0-indexed) or ``"R1C1"`` and return a cell."""
        if isinstance(ref, str):
            s = ref.strip().upper()
            if not s.startswith("R") or "C" not in s:
                raise ValueError(f"bad variable name {ref!r}")
            r_part, c_part = s[1:].split("C", 1)
            cell = (int(r_part) - 1, int(c_part) - 1)
        else:
            cell = (int(ref[0]), int(ref[1]))
        if not (0 <= cell[0] < self.size and 0 <= cell[1] < self.size):
            raise ValueError(f"cell {ref!r} outside the {self.dimension} grid")
        return cell

    @property
    def variables(self) -> List[str]:
        """All N*N variable names in row-major order."""
        return [self.var_name(cell) for cell in self._cells]

    def get(self, ref: CellRef) -> int:
        r, c = self.cell_of(ref)
        return self._grid[r][c]

    def is_given(self, ref: CellRef) -> bool:
        r, c = self.cell_of(ref)
        return self._initial[r][c] != 0

    def is_empty(self, ref: CellRef) -> bool:
        return self.get(ref) == 0

    def assign(self, ref: CellRef, value: int) -> None:
        """Assign a value to a non-given cell. This does not check consistency;
        use :meth:`is_consistent` or :meth:`violations` for that."""
        r, c = self.cell_of(ref)
        if self._initial[r][c]:
            raise ValueError(f"{self.var_name((r, c))} is a given and cannot change")
        self._grid[r][c] = self._check_value(value, allow_empty=False)

    def unassign(self, ref: CellRef) -> None:
        r, c = self.cell_of(ref)
        if self._initial[r][c]:
            raise ValueError(f"{self.var_name((r, c))} is a given and cannot change")
        self._grid[r][c] = 0

    def reset(self) -> None:
        """Restore the initial board."""
        self._grid = [row[:] for row in self._initial]

    def givens(self) -> Dict[str, int]:
        """Pre-assigned variables -> value, row-major."""
        return {self.var_name((r, c)): v for r, c in self._cells
                if (v := self._initial[r][c])}

    def assignment(self) -> Dict[str, int]:
        """Currently assigned variables (givens included) -> value."""
        return {self.var_name((r, c)): v for r, c in self._cells
                if (v := self._grid[r][c])}

    def unassigned_variables(self) -> List[str]:
        return [self.var_name((r, c)) for r, c in self._cells if not self._grid[r][c]]

    @property
    def num_variables(self) -> int:
        return self.size * self.size

    @property
    def pre_assigned_count(self) -> int:
        return sum(1 for r, c in self._cells if self._initial[r][c])

    @property
    def free_variable_count(self) -> int:
        """Variables that are not givens."""
        return self.num_variables - self.pre_assigned_count

    @property
    def filled_count(self) -> int:
        return sum(1 for r, c in self._cells if self._grid[r][c])

    # ------------------------------------------------------------------ #
    # Units, peers, constraint graph
    # ------------------------------------------------------------------ #
    def box_index(self, ref: CellRef) -> int:
        """0-indexed box number, numbered row-major over boxes."""
        r, c = self.cell_of(ref)
        return (r // self.box_rows) * (self.size // self.box_cols) + c // self.box_cols

    def rows(self) -> List[List[str]]:
        return [[self.var_name(x) for x in u] for k, _, u in self._units if k == "row"]

    def columns(self) -> List[List[str]]:
        return [[self.var_name(x) for x in u] for k, _, u in self._units if k == "column"]

    def boxes(self) -> List[List[str]]:
        return [[self.var_name(x) for x in u] for k, _, u in self._units if k == "box"]

    def units_of(self, ref: CellRef) -> List[Tuple[str, int, List[str]]]:
        """The (kind, 1-based index, scope) of the row, column and box holding a cell."""
        cell = self.cell_of(ref)
        return [(self._units[i][0], self._units[i][1],
                 [self.var_name(x) for x in self._units[i][2]])
                for i in self._units_of[cell]]

    def peers(self, ref: CellRef) -> List[str]:
        """Cells sharing a row, column or box with ``ref``, row-major.
        A 9x9 cell has 20 peers and a 4x4 cell has 7."""
        return [self.var_name(p) for p in self._peers[self.cell_of(ref)]]

    @property
    def neighbors(self) -> Dict[str, List[str]]:
        """Constraint-graph adjacency: variable -> peers."""
        return {self.var_name(cell): [self.var_name(p) for p in self._peers[cell]]
                for cell in self._cells}

    # ------------------------------------------------------------------ #
    # Domains
    # ------------------------------------------------------------------ #
    def initial_domain(self, ref: CellRef) -> List[int]:
        """Domain before any propagation: ``[given]`` for a given, else ``[1..N]``."""
        r, c = self.cell_of(ref)
        v = self._initial[r][c]
        return [v] if v else self.values

    def initial_domains(self) -> Domains:
        return {self.var_name(cell): self.initial_domain(cell) for cell in self._cells}

    def domain(self, ref: CellRef) -> List[int]:
        """Current domain from the current grid (forward checking).

        For an assigned cell this is ``[value]``. For an empty cell it is every
        value in ``1..N`` that no peer holds, in ascending order. These are
        sometimes called the cell's "candidates" or "pencil marks".
        """
        r, c = self.cell_of(ref)
        if self._grid[r][c]:
            return [self._grid[r][c]]
        used = {self._grid[pr][pc] for pr, pc in self._peers[(r, c)]}
        return [v for v in range(1, self.size + 1) if v not in used]

    def domains(self) -> Domains:
        """Current (forward-checked) domain of every variable, row-major."""
        return {self.var_name(cell): self.domain(cell) for cell in self._cells}

    @property
    def current_domain(self) -> Domains:
        """Alias of :meth:`domains`, matching the heuristic-harness interface
        (``csp.variables``, ``csp.current_domain``, ``csp.neighbors``)."""
        return self.domains()

    def domain_sizes(self) -> Dict[str, int]:
        return {var: len(vals) for var, vals in self.domains().items()}

    def forward_check(self, ref: CellRef, value: int,
                      domains: Optional[Domains] = None
                      ) -> Tuple[Domains, Dict[str, List[int]]]:
        """Run one forward-checking step for the assignment ``ref = value``.

        The board is not modified.

        Args:
            domains: starting domains; defaults to :meth:`domains`.

        Returns:
            (new_domains, pruned). ``pruned`` maps each *unassigned* peer that
            lost ``value`` to the values removed (always ``[value]``), row-major.
            Assigned peers are left out, even though their domains already
            exclude ``value`` if they are consistent.
        """
        cell = self.cell_of(ref)
        value = self._check_value(value, allow_empty=False)
        start = domains if domains is not None else self.domains()
        doms = {k: list(v) for k, v in start.items()}
        doms[self.var_name(cell)] = [value]
        pruned: Dict[str, List[int]] = {}
        for p in self._peers[cell]:
            if self._grid[p[0]][p[1]]:
                continue
            name = self.var_name(p)
            if value in doms[name]:
                doms[name] = [v for v in doms[name] if v != value]
                pruned[name] = [value]
        return doms, pruned

    def ac3(self, domains: Optional[Domains] = None) -> Tuple[bool, Domains]:
        """Make the domains arc-consistent with AC-3 over the binary ``!=`` arcs.

        Arcs start in row-major order (cell, then peer) and are processed in
        FIFO order, so the result is deterministic.

        Args:
            domains: starting domains; defaults to :meth:`domains`.

        Returns:
            (consistent, domains). ``consistent`` is False if some domain becomes
            empty, meaning the board as given has no solution.
        """
        start = domains if domains is not None else self.domains()
        doms = {cell: list(start[self.var_name(cell)]) for cell in self._cells}
        queue = deque((xi, xj) for xi in self._cells for xj in self._peers[xi])
        queued = set(queue)
        while queue:
            xi, xj = queue.popleft()
            queued.discard((xi, xj))
            # For an != constraint, a value in Di loses its support only when
            # Dj holds just that one value.
            if len(doms[xj]) == 1 and doms[xj][0] in doms[xi]:
                doms[xi] = [v for v in doms[xi] if v != doms[xj][0]]
                if not doms[xi]:
                    return False, {self.var_name(c): d for c, d in doms.items()}
                for xk in self._peers[xi]:
                    if xk != xj and (xk, xi) not in queued:
                        queue.append((xk, xi))
                        queued.add((xk, xi))
        return True, {self.var_name(c): d for c, d in doms.items()}

    def naked_singles(self) -> Dict[str, int]:
        """Empty cells whose current domain has exactly one value."""
        out = {}
        for cell in self._cells:
            if not self._grid[cell[0]][cell[1]]:
                d = self.domain(cell)
                if len(d) == 1:
                    out[self.var_name(cell)] = d[0]
        return out

    def hidden_singles(self) -> Dict[str, int]:
        """Empty cells that are the only place in some unit a missing value can
        go. Units are scanned rows -> columns -> boxes, values ascending; if a
        cell qualifies more than once, the first match is kept."""
        doms = {cell: self.domain(cell) for cell in self._cells}
        out: Dict[str, int] = {}
        for _, _, unit in self._units:
            present = {self._grid[r][c] for r, c in unit}
            for v in range(1, self.size + 1):
                if v in present:
                    continue
                spots = [x for x in unit if not self._grid[x[0]][x[1]] and v in doms[x]]
                if len(spots) == 1:
                    out.setdefault(self.var_name(spots[0]), v)
        return out

    # ------------------------------------------------------------------ #
    # Constraints and structure
    # ------------------------------------------------------------------ #
    def constraints(self) -> List[dict]:
        """The 3N ``AllDifferent`` constraints, rows -> columns -> boxes.

        Each entry: ``{"id": "C01", "type": "AllDifferent", "unit": "row",
        "index": 1, "scope": ["R1C1", ...]}``.
        """
        width = len(str(len(self._units)))
        return [{"id": f"C{i + 1:0{max(2, width)}d}", "type": "AllDifferent",
                 "unit": kind, "index": idx,
                 "scope": [self.var_name(x) for x in unit]}
                for i, (kind, idx, unit) in enumerate(self._units)]

    def binary_constraints(self) -> List[Tuple[str, str]]:
        """The ``!=`` pairs you get by breaking up every AllDifferent, without
        duplicates. A pair sharing both a row and a box counts once. Each pair
        is (lower, higher) in row-major order and the list is sorted.
        A 9x9 grid has 810 pairs and a 4x4 grid has 56."""
        pairs = {(a, b) for a in self._cells for b in self._peers[a] if a < b}
        return [(self.var_name(a), self.var_name(b)) for a, b in sorted(pairs)]

    def pairwise_constraint_count(self, deduplicate: bool = False) -> int:
        """``!=`` constraints from breaking up every AllDifferent.

        Without ``deduplicate``, each unit adds C(N, 2) pairs (3 * 36 * 9 = 972
        for 9x9). With it, pairs shared by two units count once (810 for 9x9).
        """
        if deduplicate:
            return len(self.binary_constraints())
        return len(self._units) * math.comb(self.size, 2)

    def structure_summary(self) -> Dict[str, object]:
        """Ground truth for the structure-extraction task (Task A)."""
        return {
            "NUMBER_OF_VARIABLES": self.num_variables,
            "DOMAIN_SIZE": self.size,
            "PRE_ASSIGNED_COUNT": self.pre_assigned_count,
            "FREE_VARIABLES": self.free_variable_count,
            "TOTAL_CONSTRAINTS": len(self._units),
            "CONSTRAINT_TYPE_BREAKDOWN": {"AllDifferent": len(self._units)},
            "HAS_UNARY_CONSTRAINTS": False,
            "HAS_BINARY_CONSTRAINTS": False,
            "HAS_GLOBAL_CONSTRAINTS": True,
            "HAS_PRE_ASSIGNMENT": self.pre_assigned_count > 0,
            "CSP_TYPE": "Finite Domain",
        }

    def difficulty_metrics(self) -> Dict[str, float]:
        """Structural parameters for the binary (pairwise ``!=``) version, plus
        propagation statistics from the current board."""
        n_vars = self.num_variables
        pairs = self.pairwise_constraint_count(deduplicate=True)
        sizes = [len(d) for var, d in self.domains().items()
                 if not self.get(var)]
        ok, ac_doms = self.ac3()
        ac_free = [len(ac_doms[self.var_name(c)]) for c in self._cells
                   if not self._grid[c[0]][c[1]]]
        return {
            "num_variables": n_vars,
            "num_binary_constraints": pairs,
            "constraint_density": pairs / math.comb(n_vars, 2),
            # An != constraint over domain {1..N} rules out N of the N^2 value pairs.
            "constraint_tightness": 1 / self.size,
            "clue_ratio": self.pre_assigned_count / n_vars,
            "mean_domain_size_free": (sum(sizes) / len(sizes)) if sizes else 0.0,
            "search_space_log10": sum(math.log10(s) for s in sizes if s > 0),
            "mean_domain_size_after_ac3": (sum(ac_free) / len(ac_free)) if ac_free else 0.0,
            "ac3_consistent": ok,
        }

    def to_cspcode(self, name: Optional[str] = None) -> str:
        """Encode the current board in the CSPCODE text format from the CSP plan."""
        n = self.size
        lines = ["PROBLEM TYPE: CSP",
                 f"CSP NAME: {name or f'Sudoku ({self.dimension})'}", "",
                 "VARIABLES:"]
        for r in range(n):
            lines.append("  VAR: " + ", ".join(self.var_name((r, c)) for c in range(n)))
        lines += ["", "DOMAINS:", f"  DOMAIN(all): [{', '.join(map(str, self.values))}]",
                  "", "CONSTRAINTS:"]
        headings = {"row": "ROW UNIQUENESS:", "column": "COLUMN UNIQUENESS:",
                    "box": "BOX UNIQUENESS:"}
        last_kind = None
        for con in self.constraints():
            if con["unit"] != last_kind:
                lines.append("  " + headings[con["unit"]])
                last_kind = con["unit"]
            lines.append(f"    {con['id']}: AllDiff({', '.join(con['scope'])})")
        lines += ["", "PRE_ASSIGNED:"]
        assigned = self.assignment()
        lines += [f"  {var} = {v}" for var, v in assigned.items()] or ["  (none)"]
        lines += ["", "CONSTRAINT_TYPES: [AllDifferent]"]
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Validation (violation detection / solution verification)
    # ------------------------------------------------------------------ #
    def _coerce_assignment(self, assignment) -> Dict[Cell, int]:
        """Turn a dict / board string / grid / Sudoku into {cell: value}.
        Out-of-range values are kept so :meth:`violations` can report them."""
        if assignment is None:
            assignment = self._grid
        if isinstance(assignment, Sudoku):
            assignment = assignment._grid
        if isinstance(assignment, str):
            assignment = self._parse_board(assignment)
        if isinstance(assignment, dict):
            return {self.cell_of(k): int(v) for k, v in assignment.items()
                    if v not in (None, 0, ".", "0")}
        if len(assignment) != self.size or any(len(r) != self.size for r in assignment):
            raise ValueError("assignment grid has the wrong shape")
        return {(r, c): int(assignment[r][c]) for r in range(self.size)
                for c in range(self.size) if assignment[r][c]}

    def violations(self, assignment=None) -> List[dict]:
        """Every violated constraint for an assignment (default: current grid).

        ``assignment`` can be a ``{"R1C1": 5, ...}`` dict, a board string, a
        grid or another Sudoku. Unassigned cells never cause a violation.

        Returns a deterministic list. Kinds, in reporting order:

        * ``domain``: value outside ``1..N``
        * ``given``: a given cell holds a different value
        * ``AllDifferent``: a value repeats in a row, column or box, reported
          with the constraint id, the value and the clashing variables.
        """
        vals = self._coerce_assignment(assignment)
        out: List[dict] = []
        for cell in self._cells:
            if cell in vals and not 1 <= vals[cell] <= self.size:
                out.append({"kind": "domain", "variable": self.var_name(cell),
                            "value": vals[cell]})
        for cell in self._cells:
            g = self._initial[cell[0]][cell[1]]
            if g and cell in vals and vals[cell] != g:
                out.append({"kind": "given", "variable": self.var_name(cell),
                            "value": vals[cell], "expected": g})
        for con, (_, _, unit) in zip(self.constraints(), self._units):
            by_value: Dict[int, List[str]] = {}
            for cell in unit:
                if cell in vals:
                    by_value.setdefault(vals[cell], []).append(self.var_name(cell))
            for v in sorted(by_value):
                if len(by_value[v]) > 1:
                    out.append({"kind": "AllDifferent", "constraint": con["id"],
                                "unit": con["unit"], "index": con["index"],
                                "value": v, "variables": by_value[v]})
        return out

    def violated_pairs(self, assignment=None) -> List[Tuple[str, str, int]]:
        """Clashing ``!=`` pairs as (var_a, var_b, value), without duplicates,
        sorted row-major."""
        vals = self._coerce_assignment(assignment)
        pairs = set()
        for _, _, unit in self._units:
            present = [x for x in unit if x in vals]
            for a, b in combinations(present, 2):
                if vals[a] == vals[b]:
                    pairs.add((min(a, b), max(a, b), vals[a]))
        return [(self.var_name(a), self.var_name(b), v) for a, b, v in sorted(pairs)]

    def is_consistent(self, assignment=None) -> bool:
        """No constraint is violated (empty cells are fine)."""
        return not self.violations(assignment)

    def is_complete(self, assignment=None) -> bool:
        """Every cell has a value."""
        return len(self._coerce_assignment(assignment)) == self.num_variables

    def is_solved(self, assignment=None) -> bool:
        """Complete and consistent. This checks the rules, not the stored solution."""
        return self.is_complete(assignment) and self.is_consistent(assignment)

    def matches_solution(self, assignment=None) -> Optional[bool]:
        """Compare with the stored reference solution, or return None if there is none."""
        if self._solution is None:
            return None
        vals = self._coerce_assignment(assignment)
        return all(vals.get(cell) == self._solution[cell[0]][cell[1]]
                   for cell in self._cells)

    def verify(self, assignment=None) -> Dict[str, object]:
        """One-call report for the solution-verification task."""
        v = self.violations(assignment)
        complete = self.is_complete(assignment)
        return {"ASSIGNMENT_VALID": not v, "SOLUTION_COMPLETE": complete,
                "IS_SOLUTION": complete and not v, "VIOLATIONS": v}

    # ------------------------------------------------------------------ #
    # Solving (reference solver for checking data and for heuristic baselines)
    # ------------------------------------------------------------------ #
    def solve(self, heuristic: str = "mrv", in_place: bool = False
              ) -> Tuple[Optional[Grid], Dict[str, int]]:
        """Solve from the current grid with deterministic backtracking.

        Args:
            heuristic: ``"mrv"`` (fewest remaining values first, ties broken
                row-major) or ``"static"`` (first empty cell, row-major).
                Values are always tried in ascending order.
            in_place: if True and a solution is found, write it to the board.

        Returns:
            (solution grid or None, {"nodes": assignments tried,
            "backtracks": dead ends}).
        """
        sols, stats = self._search(limit=1, heuristic=heuristic)
        if sols and in_place:
            self._grid = [row[:] for row in sols[0]]
        return (sols[0] if sols else None), stats

    def count_solutions(self, limit: int = 2) -> int:
        """Count solutions from the current grid, stopping at ``limit``."""
        return len(self._search(limit=limit, heuristic="mrv")[0])

    def has_unique_solution(self) -> bool:
        return self.count_solutions(limit=2) == 1

    def _search(self, limit: int, heuristic: str) -> Tuple[List[Grid], Dict[str, int]]:
        if heuristic not in ("mrv", "static"):
            raise ValueError("heuristic must be 'mrv' or 'static'")
        n = self.size
        grid = [row[:] for row in self._grid]
        stats = {"nodes": 0, "backtracks": 0}
        if self.violations(grid):
            return [], stats

        row_used = [set() for _ in range(n)]
        col_used = [set() for _ in range(n)]
        box_used = [set() for _ in range(n)]
        box_of = {cell: self.box_index(cell) for cell in self._cells}
        for r, c in self._cells:
            if grid[r][c]:
                row_used[r].add(grid[r][c])
                col_used[c].add(grid[r][c])
                box_used[box_of[(r, c)]].add(grid[r][c])
        empties = [cell for cell in self._cells if not grid[cell[0]][cell[1]]]
        solutions: List[Grid] = []

        def options(cell: Cell) -> List[int]:
            r, c = cell
            used = row_used[r] | col_used[c] | box_used[box_of[cell]]
            return [v for v in range(1, n + 1) if v not in used]

        def pick() -> Tuple[Optional[Cell], List[int]]:
            best, best_opts = None, []
            for cell in empties:
                if grid[cell[0]][cell[1]]:
                    continue
                opts = options(cell)
                if heuristic == "static":
                    return cell, opts
                if best is None or len(opts) < len(best_opts):
                    best, best_opts = cell, opts
                    if len(opts) <= 1:
                        break
            return best, best_opts

        def backtrack() -> None:
            cell, opts = pick()
            if cell is None:
                solutions.append([row[:] for row in grid])
                return
            if not opts:
                stats["backtracks"] += 1
                return
            r, c = cell
            b = box_of[cell]
            for v in opts:
                stats["nodes"] += 1
                grid[r][c] = v
                row_used[r].add(v); col_used[c].add(v); box_used[b].add(v)
                backtrack()
                grid[r][c] = 0
                row_used[r].discard(v); col_used[c].discard(v); box_used[b].discard(v)
                if len(solutions) >= limit:
                    return
            stats["backtracks"] += 1

        backtrack()
        return solutions, stats


if __name__ == "__main__":
    data = Path(__file__).resolve().parent.parent / "Datasets" / "sudoku_nikoli" / "test.jsonl"
    for s in (Sudoku.load_jsonl(data, "4x4")[0], Sudoku.load_jsonl(data, "9x9")[0]):
        print(repr(s))
        print(s, end="\n\n")
        print("Domains:", {k: v for k, v in s.domains().items() if not s.get(k)})
        print("Summary:", s.structure_summary())
        sol, stats = s.solve()
        print("Solved matches reference:", s.matches_solution(sol), stats, end="\n\n")
