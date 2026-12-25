"""
Dots-and-boxes heuristic for BhumiDosshu.

Uses iterative-deepening alpha-beta search with a per-iteration node budget.
It prioritizes wins over draws over losses when a position is searched to
completion. In larger positions, its evaluation and quiescence search are
heuristics, so it cannot guarantee avoiding a loss.
"""

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 26

# Number fence slots and precompute their adjacent lands.
_SLOTS = [
    (r, c)
    for r in range(7)
    for c in range(13)
    if (r + c) % 2 == 1
]
_SLOT_INDEX = {slot: i for i, slot in enumerate(_SLOTS)}
_ALL_EDGES = (1 << len(_SLOTS)) - 1

_BOX_EDGES = []
_EDGE_BOXES = [[] for _ in _SLOTS]
for r in (1, 3, 5):
    for c in (1, 3, 5, 7, 9, 11):
        edges = (
            _SLOT_INDEX[(r - 1, c)],
            _SLOT_INDEX[(r + 1, c)],
            _SLOT_INDEX[(r, c - 1)],
            _SLOT_INDEX[(r, c + 1)],
        )
        box_index = len(_BOX_EDGES)
        _BOX_EDGES.append(sum(1 << e for e in edges))
        for e in edges:
            _EDGE_BOXES[e].append(box_index)

_EDGE_BOXES = tuple(tuple(x) for x in _EDGE_BOXES)
_BOX_EDGES = tuple(_BOX_EDGES)


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Return an unplanted fence slot for player X."""
    mask = 0
    for i, (r, c) in enumerate(_SLOTS):
        if board[r][c] != "":
            mask |= 1 << i

    score = sum(
        (board[r][c] == "X") - (board[r][c] == "Y")
        for r in (1, 3, 5)
        for c in (1, 3, 5, 7, 9, 11)
    )

    def candidates(state):
        """List (edge, completed boxes, new three-sided boxes)."""
        remaining = _ALL_EDGES ^ state
        result = []
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            edge = bit.bit_length() - 1
            completed = 0
            threats = 0
            for box in _EDGE_BOXES[edge]:
                count = (state & _BOX_EDGES[box]).bit_count()
                if count == 3:
                    completed += 1
                elif count == 2:
                    threats += 1
            result.append((edge, completed, threats))
        # Enclosures first, then safe moves, then smaller concessions.
        result.sort(key=lambda x: (-x[1], x[2], x[0]))
        return result

    initial_moves = candidates(mask)
    if len(initial_moves) == 1:
        return _SLOTS[initial_moves[0][0]]

    def estimate(state, difference, turn):
        """Approximate value from X's perspective; positive favors X."""
        threes = 0
        safe = 0
        for box_mask in _BOX_EDGES:
            if (state & box_mask).bit_count() == 3:
                threes += 1

        remaining = _ALL_EDGES ^ state
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            edge = bit.bit_length() - 1
            if all(
                (state & _BOX_EDGES[b]).bit_count() != 2
                for b in _EDGE_BOXES[edge]
            ):
                safe += 1

        # A player with an available enclosure can often claim it, although
        # chain control can make sacrificing an enclosure preferable.
        return difference * 100 + turn * min(threes, 4) * 55 + turn * (safe % 2) * 3

    best_edge = initial_moves[0][0]
    max_depth = (
        len(initial_moves)
        if len(initial_moves) <= ENDGAME_EXACT_FENCES
        else MAX_SEARCH_DEPTH
    )

    for depth_limit in range(1, max_depth + 1):
        nodes = [0]
        # Exact values only: cutoff bounds are not cached as exact results.
        cache = {}

        def search(state, difference, turn, depth, alpha, beta):
            nodes[0] += 1
            if nodes[0] > NODE_BUDGET:
                raise _BudgetExceeded

            if state == _ALL_EDGES:
                if difference > 0:
                    return 100_000 + difference
                if difference < 0:
                    return -100_000 + difference
                return 0

            key = (state, difference, turn, depth)
            if key in cache:
                return cache[key]

            moves = candidates(state)
            has_capture = moves[0][1] > 0

            if depth <= 0 and not has_capture:
                return estimate(state, difference, turn)

            if depth <= 0:
                # Quiescence: include captures and possible handouts adjacent
                # to a three-sided box, without expanding every quiet move.
                threatened = {
                    b
                    for b, box_mask in enumerate(_BOX_EDGES)
                    if (state & box_mask).bit_count() == 3
                }
                active_boxes = set(threatened)
                for b in threatened:
                    missing = _BOX_EDGES[b] & ~state
                    if missing:
                        edge = missing.bit_length() - 1
                        active_boxes.update(_EDGE_BOXES[edge])
                moves = [
                    m for m in moves
                    if m[1] or any(b in active_boxes for b in _EDGE_BOXES[m[0]])
                ]

            value = -1_000_000 if turn == 1 else 1_000_000
            cutoff = False
            for edge, gained, threats in moves:
                # A capture that creates no new three-sided box is explored
                # at no depth cost; the finite number of fences bounds it.
                cost = 0 if gained and threats == 0 else 1
                child = search(
                    state | (1 << edge),
                    difference + turn * gained,
                    turn if gained else -turn,
                    depth - cost,
                    alpha,
                    beta,
                )
                if turn == 1:
                    value = max(value, child)
                    alpha = max(alpha, value)
                else:
                    value = min(value, child)
                    beta = min(beta, value)
                if alpha >= beta:
                    cutoff = True
                    break

            if not cutoff:
                cache[key] = value
            return value

        try:
            iteration_best = None
            iteration_value = -1_000_000
            alpha = -1_000_000

            # Try the previous iteration's best move first.
            ordered = sorted(initial_moves, key=lambda m: m[0] != best_edge)
            for edge, gained, threats in ordered:
                cost = 0 if gained and threats == 0 else 1
                value = search(
                    mask | (1 << edge),
                    score + gained,
                    1 if gained else -1,
                    depth_limit - cost,
                    alpha,
                    1_000_000,
                )
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = edge
                alpha = max(alpha, iteration_value)

            # Only accept a fully completed iteration.
            if iteration_best is not None:
                best_edge = iteration_best
        except _BudgetExceeded:
            break

    return _SLOTS[best_edge]
