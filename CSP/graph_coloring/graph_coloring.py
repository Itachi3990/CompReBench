"""Graph coloring modelled as a Constraint Satisfaction Problem (CSP).

CSP view
--------
* Variables  : one per vertex, named V1, V2, ... (the number gives the order).
* Domains    : the color list of the instance, e.g. [Red, Green, Blue].
* Constraints: one binary "!=" constraint per edge: the two endpoints of an
               edge must get different colors. Edge weights play no role.

A coloring is a dict {vertex: color}; uncolored vertices are simply absent.

Everything here is deterministic: vertices are visited in number order
(V2 before V10), colors in the order of the instance's color list, edges in
(vertex, vertex) order. The same graph and coloring always give the same
domains, violations, MRV choice, LCV order and text encodings.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

COLOR_PALETTE = ["Red", "Green", "Blue", "Yellow", "Purple", "Orange"]
Coloring = Dict[str, str]

# A vertex token such as V7, v7, "V7", V 7 inside free text.
VERTEX_RE = re.compile(r"\bV\s*(\d+)\b", re.IGNORECASE)
COLOR_RE = re.compile(r"\b(" + "|".join(COLOR_PALETTE) + r")\b", re.IGNORECASE)


def vertex_key(vertex) -> tuple:
    """Sort key: V2 before V10; anything else after, alphabetically."""
    m = re.fullmatch(r"V(\d+)", str(vertex))
    return (0, int(m.group(1)), "") if m else (1, 0, str(vertex))


def normalize_vertex(token) -> Optional[str]:
    """'v 7', '"V7"' -> 'V7'; None if the token is not a vertex name."""
    m = re.fullmatch(r"\s*[\"'`*]*\s*V\s*(\d+)\s*[\"'`*]*\s*", str(token), re.IGNORECASE)
    return f"V{int(m.group(1))}" if m else None


def normalize_color(token) -> Optional[str]:
    """'red', ' RED ' -> 'Red'; None if the token is not a palette color."""
    t = str(token).strip().strip("\"'`*").strip().lower()
    for c in COLOR_PALETTE:
        if c.lower() == t:
            return c
    return None


def colors_in_text(text: str) -> List[str]:
    """Every palette color mentioned in ``text``, in order of appearance."""
    return [normalize_color(m.group(1)) for m in COLOR_RE.finditer(text)]


class GraphColoring:
    """An undirected graph plus a color list, with CSP-oriented helpers."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self, vertices: Sequence[str], edges: Sequence[Sequence],
                 colors: Sequence[str], graph_id: Optional[str] = None,
                 reference_coloring: Optional[Coloring] = None,
                 meta: Optional[dict] = None):
        """
        Args:
            vertices: vertex names.
            edges: (u, v) or (u, v, weight). Duplicates collapse to one edge
                (the last weight wins). Self-loops are rejected, because a
                vertex cannot differ from itself, so such a graph has no coloring.
            colors: the color list (the domain of every vertex), in order.
            graph_id: optional identifier.
            reference_coloring: optional complete, proper coloring.
            meta: extra dataset fields (tier, density label, ...).
        """
        self.graph_id = graph_id
        self.meta = dict(meta or {})
        self.vertices: List[str] = sorted(dict.fromkeys(str(v) for v in vertices), key=vertex_key)
        vset = set(self.vertices)
        if not colors or len(set(colors)) != len(colors):
            raise ValueError("colors must be a non-empty list without duplicates")
        self.colors: List[str] = list(colors)

        weights: Dict[Tuple[str, str], object] = {}
        for e in edges:
            u, v = str(e[0]), str(e[1])
            if u == v:
                raise ValueError(f"self-loop at {u}: a graph with a self-loop cannot be colored")
            if u not in vset or v not in vset:
                raise ValueError(f"edge {u}-{v} uses an unknown vertex")
            a, b = sorted((u, v), key=vertex_key)
            weights[(a, b)] = e[2] if len(e) > 2 else 1
        self.edges: List[Tuple[str, str, object]] = sorted(
            ((a, b, w) for (a, b), w in weights.items()),
            key=lambda e: (vertex_key(e[0]), vertex_key(e[1])))

        self._nbrs: Dict[str, List[str]] = {v: [] for v in self.vertices}
        for a, b, _ in self.edges:
            self._nbrs[a].append(b)
            self._nbrs[b].append(a)
        for v in self._nbrs:
            self._nbrs[v].sort(key=vertex_key)

        self.reference_coloring: Optional[Coloring] = None
        if reference_coloring is not None:
            ref = self.check_coloring(reference_coloring)
            if not self.is_complete(ref) or self.violations(ref):
                raise ValueError("reference coloring must be complete and proper")
            self.reference_coloring = ref

    @classmethod
    def from_record(cls, record: dict) -> "GraphColoring":
        core = ("graph_id", "vertices", "edges", "colors", "reference_coloring")
        meta = {k: v for k, v in record.items() if k not in core}
        return cls(record["vertices"], record["edges"], record["colors"],
                   record.get("graph_id"), record.get("reference_coloring"), meta)

    @classmethod
    def load_jsonl(cls, path: Union[str, Path]) -> List["GraphColoring"]:
        """Load every graph from a JSONL file, in file order."""
        with Path(path).open(encoding="utf-8") as f:
            return [cls.from_record(json.loads(line)) for line in f if line.strip()]

    def to_record(self) -> dict:
        return {"graph_id": self.graph_id, **self.meta,
                "vertices": list(self.vertices),
                "edges": [list(e) for e in self.edges],
                "colors": list(self.colors),
                "reference_coloring": dict(self.reference_coloring) if self.reference_coloring else None}

    def __repr__(self) -> str:
        return (f"GraphColoring(id={self.graph_id!r}, vertices={self.num_vertices}, "
                f"edges={self.num_edges}, colors={len(self.colors)})")

    # ------------------------------------------------------------------ #
    # Structure
    # ------------------------------------------------------------------ #
    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def density(self) -> float:
        n = self.num_vertices
        return self.num_edges / (n * (n - 1) / 2) if n > 1 else 0.0

    @property
    def is_dense(self) -> bool:
        """Same rule as Graph.is_dense in the Graph module: density >= 50%."""
        return self.num_vertices >= 2 and self.density >= 0.5

    def neighbors(self, vertex: str) -> List[str]:
        return list(self._nbrs[vertex])

    def degree(self, vertex: str) -> int:
        return len(self._nbrs[vertex])

    def constraints(self) -> List[Tuple[str, str]]:
        """The "!=" constraints, one per edge, as (lower, higher) vertex pairs."""
        return [(a, b) for a, b, _ in self.edges]

    # ------------------------------------------------------------------ #
    # Colorings
    # ------------------------------------------------------------------ #
    def check_coloring(self, coloring: Optional[dict]) -> Coloring:
        """Validate and normalise a coloring: vertex names and colors must be
        known; None / "" values mean uncolored. Returned in vertex order."""
        out: Coloring = {}
        for v, c in (coloring or {}).items():
            if c in (None, ""):
                continue
            name = normalize_vertex(v) or str(v)
            if name not in self._nbrs:
                raise ValueError(f"unknown vertex {v!r}")
            if c not in self.colors:
                raise ValueError(f"color {c!r} is not in the color list {self.colors}")
            out[name] = c
        return {v: out[v] for v in self.vertices if v in out}

    def is_complete(self, coloring: dict) -> bool:
        return len(self.check_coloring(coloring)) == self.num_vertices

    def violations(self, coloring: dict) -> List[list]:
        """Every edge whose two endpoints have the same color, as
        [lower vertex, higher vertex, color], in edge order."""
        col = self.check_coloring(coloring)
        return [[a, b, col[a]] for a, b, _ in self.edges
                if a in col and b in col and col[a] == col[b]]

    def is_proper(self, coloring: dict) -> bool:
        """No edge has two endpoints of the same color (uncolored vertices are fine)."""
        return not self.violations(coloring)

    # ------------------------------------------------------------------ #
    # Domains (forward checking)
    # ------------------------------------------------------------------ #
    def _domain(self, vertex: str, col: Coloring) -> List[str]:
        if vertex in col:
            return [col[vertex]]
        used = {col[u] for u in self._nbrs[vertex] if u in col}
        return [c for c in self.colors if c not in used]

    def domain(self, vertex: str, coloring: dict) -> List[str]:
        """Remaining colors of a vertex: its own color if it is colored, else
        every color from the list that no colored neighbor has (list order)."""
        return self._domain(vertex, self.check_coloring(coloring))

    def domains(self, coloring: dict) -> Dict[str, List[str]]:
        col = self.check_coloring(coloring)
        return {v: self._domain(v, col) for v in self.vertices}

    def domains_json(self, domains: Dict[str, List[str]]) -> str:
        """One-line JSON, vertices in order, colors in color-list order."""
        return json.dumps({v: sorted(domains[v], key=self.colors.index) for v in self.vertices})

    def forward_check(self, coloring: dict, vertex: str, color: str):
        """One forward-checking step for coloring ``vertex`` with ``color``.

        Returns (domains after the move, pruned), where ``pruned`` maps each
        uncolored neighbor that loses ``color`` to [color], in vertex order.
        The coloring passed in is not modified.
        """
        col = self.check_coloring(coloring)
        if vertex in col:
            raise ValueError(f"{vertex} is already colored")
        if color not in self.colors:
            raise ValueError(f"unknown color {color!r}")
        pruned = {u: [color] for u in self._nbrs[vertex]
                  if u not in col and color in self._domain(u, col)}
        after = dict(col)
        after[vertex] = color
        return self.domains(after), pruned

    def changed_by_move(self, coloring: dict, vertex: str, color: str) -> List[str]:
        """The move vertex plus every uncolored neighbor that loses the color."""
        _, pruned = self.forward_check(coloring, vertex, color)
        return sorted([vertex, *pruned], key=vertex_key)

    # ------------------------------------------------------------------ #
    # Heuristics (each has exactly one answer thanks to fixed tie-breaks)
    # ------------------------------------------------------------------ #
    def uncolored_neighbor_count(self, vertex: str, coloring: dict) -> int:
        col = self.check_coloring(coloring)
        return sum(1 for u in self._nbrs[vertex] if u not in col)

    def mrv_choice(self, coloring: dict) -> Optional[dict]:
        """The vertex the MRV heuristic colors next.

        1. fewest remaining colors;
        2. tie -> most uncolored neighbors (the degree heuristic);
        3. still tied -> smallest vertex number.

        Returns {"vertex", "remaining", "tie_break"} where tie_break is
        "none", "degree" or "name" (which rule decided), or None if every
        vertex is colored.
        """
        col = self.check_coloring(coloring)
        unc = [v for v in self.vertices if v not in col]
        if not unc:
            return None
        size = {v: len(self._domain(v, col)) for v in unc}
        fewest = min(size.values())
        tier1 = [v for v in unc if size[v] == fewest]
        if len(tier1) == 1:
            return {"vertex": tier1[0], "remaining": fewest, "tie_break": "none"}
        free = {v: sum(1 for u in self._nbrs[v] if u not in col) for v in tier1}
        most = max(free.values())
        tier2 = [v for v in tier1 if free[v] == most]
        return {"vertex": tier2[0], "remaining": fewest,
                "tie_break": "degree" if len(tier2) == 1 else "name"}

    def lcv_order(self, coloring: dict, vertex: str) -> dict:
        """The order in which the LCV heuristic tries ``vertex``'s remaining colors.

        For each remaining color, count the uncolored neighbors of ``vertex``
        that still have that color among their remaining colors (they would
        lose it). Colors go from the smallest count to the largest; ties keep
        the color-list order.

        Returns {"order", "counts", "tie_used", "informative"}: tie_used is True
        if some colors had equal counts; informative is True if the counts are
        not all equal (so the order differs from plain list order for a reason).
        """
        col = self.check_coloring(coloring)
        if vertex in col:
            raise ValueError(f"{vertex} is already colored")
        remaining = self._domain(vertex, col)
        free_nbrs = [u for u in self._nbrs[vertex] if u not in col]
        counts = {c: sum(1 for u in free_nbrs if c in self._domain(u, col)) for c in remaining}
        order = sorted(remaining, key=lambda c: (counts[c], self.colors.index(c)))
        distinct = len(set(counts.values()))
        return {"order": order, "counts": counts,
                "tie_used": distinct < len(counts), "informative": distinct > 1}

    # ------------------------------------------------------------------ #
    # Reference solver (for checking data only; the SLM never solves)
    # ------------------------------------------------------------------ #
    def find_coloring(self, colors: Optional[Sequence[str]] = None,
                      partial: Optional[dict] = None) -> Optional[Coloring]:
        """A proper coloring with the given colors (default: the instance's),
        extending ``partial``, by deterministic DSATUR backtracking; None if
        there is none."""
        palette = list(colors) if colors is not None else self.colors
        col = dict(self.check_coloring(partial)) if partial else {}
        if any(col[a] == col[b] for a, b, _ in self.edges if a in col and b in col):
            return None

        def pick():
            best, best_key = None, None
            for v in self.vertices:
                if v in col:
                    continue
                sat = len({col[u] for u in self._nbrs[v] if u in col})
                free = sum(1 for u in self._nbrs[v] if u not in col)
                key = (-sat, -free)
                if best_key is None or key < best_key:
                    best, best_key = v, key
            return best

        def backtrack() -> bool:
            v = pick()
            if v is None:
                return True
            used = {col[u] for u in self._nbrs[v] if u in col}
            for c in palette:
                if c not in used:
                    col[v] = c
                    if backtrack():
                        return True
                    del col[v]
            return False

        return {v: col[v] for v in self.vertices} if backtrack() else None

    def is_k_colorable(self, k: int) -> bool:
        return self.find_coloring(colors=[f"c{i}" for i in range(k)]) is not None

    # ------------------------------------------------------------------ #
    # Text encodings for prompts
    # ------------------------------------------------------------------ #
    def graph_description(self, weighted: bool = True) -> str:
        """The graph as a vertex list plus one line per edge.

        ``weighted=True`` writes "V1 - V2 (weight 7)"; ``weighted=False`` writes
        "V1 - V2". Weights do not matter for coloring; the weighted version
        tests whether the model ignores them.
        """
        lines = [f"The graph is undirected. It has {self.num_vertices} vertices: "
                 f"{', '.join(self.vertices)}."]
        if weighted:
            lines.append(f'It has {self.num_edges} edges. Each line below is one edge: '
                         f'"V1 - V2 (weight 7)" means vertices V1 and V2 are joined by an edge with weight 7.')
            lines += [f"{a} - {b} (weight {w})" for a, b, w in self.edges]
        else:
            lines.append(f'It has {self.num_edges} edges. Each line below is one edge: '
                         f'"V1 - V2" means vertices V1 and V2 are joined by an edge.')
            lines += [f"{a} - {b}" for a, b, _ in self.edges]
        return "\n".join(lines)

    def coloring_description(self, coloring: dict) -> str:
        """One line per vertex: "V3: Red" or "V3: uncolored"."""
        col = self.check_coloring(coloring)
        return "\n".join(f"{v}: {col.get(v, 'uncolored')}" for v in self.vertices)
