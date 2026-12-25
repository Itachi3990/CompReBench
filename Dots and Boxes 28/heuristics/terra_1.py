"""
Dots-and-boxes heuristic for the specified 7x13 board.

Uses iterative-deepening alpha-beta search with a separate 50,000-node
budget per iteration. If an iteration exceeds its budget, its result is
discarded. Search extends through available captures and does not charge
depth for captures that create no new three-sided box.

This is a bounded heuristic: it cannot guarantee a win or draw against
every opponent. The requested endgame depth is attempted, but the node
budget can prevent an exact solution.
"""

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 26

# Static geometry: 45 fence slots and 18 boxes.
_SLOTS = [
    (r, c)
    for r in range(7)
    for c in range(13)
    if (r + c) % 2 == 1
]
_SLOT_INDEX = {pos: i for i, pos in enumerate(_SLOTS)}
_BOX_EDGES = []
_EDGE_BOXES = [[] for _ in _SLOTS]

for _r in range(1, 7, 2):
    for _c in range(1, 13, 2):
        _edges = tuple(
            _SLOT_INDEX[p]
            for p in ((_r - 1, _c), (_r + 1, _c),
                      (_r, _c - 1), (_r, _c + 1))
        )
        _box = len(_BOX_EDGES)
        _BOX_EDGES.append(_edges)
        for _edge in _edges:
            _EDGE_BOXES[_edge].append(_box)

_BOX_MASKS = [sum(1 << e for e in edges) for edges in _BOX_EDGES]
_ALL_EDGES = (1 << len(_SLOTS)) - 1


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    occupied = 0
    for i, (r, c) in enumerate(_SLOTS):
        if board[r][c] != "":
            occupied |= 1 << i

    score = sum(
        1 if board[r][c] == "X" else -1 if board[r][c] == "Y" else 0
        for r in range(1, 7, 2)
        for c in range(1, 13, 2)
    )
    remaining = len(_SLOTS) - occupied.bit_count()

    def ordered_moves(mask, preferred=None):
        counts = [(mask & bm).bit_count() for bm in _BOX_MASKS]
        moves = []
        empty = _ALL_EDGES ^ mask
        while empty:
            bit = empty & -empty
            empty ^= bit
            edge = bit.bit_length() - 1
            captures = sum(counts[b] == 3 for b in _EDGE_BOXES[edge])
            creates = sum(counts[b] == 2 for b in _EDGE_BOXES[edge])
            # Captures first; otherwise favor moves that do not give away boxes.
            priority = (edge == preferred, captures > 0, captures, -creates)
            moves.append((priority, edge, captures, creates))
        moves.sort(reverse=True)
        return moves, counts

    def evaluate(mask, difference, player):
        # Scores dominate positional estimates; terminal results have an even
        # larger scale so a proven win always beats a proven draw or loss.
        counts = [(mask & bm).bit_count() for bm in _BOX_MASKS]
        threatened = sum(n == 3 for n in counts)
        twos = sum(n == 2 for n in counts)
        return difference * 100 + player * min(threatened, 3) * 30 - player * twos

    root_moves, _ = ordered_moves(occupied)
    best_edge = root_moves[0][1]

    for depth_limit in range(
        1,
        (remaining if remaining <= ENDGAME_EXACT_FENCES
         else MAX_SEARCH_DEPTH) + 1
    ):
        nodes = [0]
        # Exact values only; alpha-beta cutoffs are not cached as exact.
        cache = {}

        def search(mask, difference, player, depth, alpha, beta):
            nodes[0] += 1
            if nodes[0] > NODE_BUDGET:
                raise _BudgetExceeded

            if mask == _ALL_EDGES:
                if difference > 0:
                    return 100_000 + difference
                if difference < 0:
                    return -100_000 + difference
                return 0

            key = (mask, difference, player, depth)
            if key in cache:
                return cache[key]

            moves, counts = ordered_moves(mask)
            has_capture = any(item[2] for item in moves)
            if depth <= 0 and not has_capture:
                return evaluate(mask, difference, player)

            value = -1_000_000 if player == 1 else 1_000_000
            complete = True
            for _, edge, captures, creates in moves:
                next_mask = mask | (1 << edge)
                next_difference = difference + player * captures
                next_player = player if captures else -player
                # An enclosure that creates no new three-sided neighboring
                # box is extended without consuming search depth.
                cost = 0 if captures and creates == 0 else 1
                child = search(
                    next_mask, next_difference, next_player,
                    depth - cost, alpha, beta
                )
                if player == 1:
                    value = max(value, child)
                    alpha = max(alpha, value)
                else:
                    value = min(value, child)
                    beta = min(beta, value)
                if alpha >= beta:
                    complete = False
                    break

            if complete:
                cache[key] = value
            return value

        try:
            moves, _ = ordered_moves(occupied, best_edge)
            iteration_best = None
            iteration_value = -1_000_000
            alpha = -1_000_000
            for _, edge, captures, creates in moves:
                cost = 0 if captures and creates == 0 else 1
                value = search(
                    occupied | (1 << edge),
                    score + captures,
                    1 if captures else -1,
                    depth_limit - cost,
                    alpha,
                    1_000_000,
                )
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = edge
                alpha = max(alpha, iteration_value)
            best_edge = iteration_best
        except _BudgetExceeded:
            break

    return _SLOTS[best_edge]
