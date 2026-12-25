from functools import lru_cache

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20

# Number the fence slots and precompute the squares adjacent to each fence.
FENCES = [
    (r, c)
    for r in range(9)
    for c in range(11)
    if (r + c) % 2 == 1
]
FENCE_INDEX = {position: i for i, position in enumerate(FENCES)}
SQUARES = [(r, c) for r in range(1, 9, 2) for c in range(1, 11, 2)]
SQUARE_EDGES = []
EDGE_SQUARES = [[] for _ in FENCES]

for square, (r, c) in enumerate(SQUARES):
    edges = (
        FENCE_INDEX[(r - 1, c)],
        FENCE_INDEX[(r + 1, c)],
        FENCE_INDEX[(r, c - 1)],
        FENCE_INDEX[(r, c + 1)],
    )
    mask = sum(1 << edge for edge in edges)
    SQUARE_EDGES.append(mask)
    for edge in edges:
        EDGE_SQUARES[edge].append(square)

FULL_MASK = (1 << len(FENCES)) - 1
INF = 10**9


class SearchLimit(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose a fence for X using budgeted iterative-deepening alpha-beta search.

    The search models extra turns and considers both capturing and declining
    captures. It is heuristic when an iteration exceeds the node budget, so
    it cannot guarantee a win or draw against every opponent.
    """
    occupied = 0
    for edge, (r, c) in enumerate(FENCES):
        if board[r][c] != "":
            occupied |= 1 << edge

    score = sum(
        1 if board[r][c] == "X" else -1 if board[r][c] == "Y" else 0
        for r, c in SQUARES
    )
    remaining = len(FENCES) - occupied.bit_count()
    if remaining == 0:
        raise ValueError("No legal fence remains")

    @lru_cache(maxsize=100_000)
    def position_info(mask):
        counts = tuple((mask & edges).bit_count() for edges in SQUARE_EDGES)
        moves = []
        empty = FULL_MASK ^ mask

        while empty:
            bit = empty & -empty
            empty -= bit
            edge = bit.bit_length() - 1
            captured = 0
            exposed = 0
            for square in EDGE_SQUARES[edge]:
                if counts[square] == 3:
                    captured += 1
                elif counts[square] == 2:
                    exposed += 1
            moves.append((edge, captured, exposed))

        return counts, tuple(moves)

    def static_value(mask, difference, turn):
        counts, _ = position_info(mask)
        unclaimed = sum(count < 4 for count in counts)

        # A lead larger than all remaining land is already decisive.
        if difference > unclaimed:
            return 10_000 + difference * 100
        if -difference > unclaimed:
            return -10_000 + difference * 100

        # Current score dominates the small positional adjustments.
        threes = sum(count == 3 for count in counts)
        twos = sum(count == 2 for count in counts)
        positional = min(threes, 4) * 12 - (twos % 2) * 3
        return difference * 100 + turn * positional

    def terminal_value(difference):
        if difference > 0:
            return 100_000 + difference * 100
        if difference < 0:
            return -100_000 + difference * 100
        return 0

    def ordered_moves(mask, preferred=None):
        _, moves = position_info(mask)
        # Captures first, then safe fences, then fences exposing fewer squares.
        return sorted(
            moves,
            key=lambda item: (
                item[0] == preferred,
                item[1] > 0,
                item[1],
                item[2] == 0,
                -item[2],
                -item[0],
            ),
            reverse=True,
        )

    # Always retain a legal fallback, even if the first iteration is cut off.
    fallback = ordered_moves(occupied)[0][0]
    best_edge = fallback
    depth_limit = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH

    for iteration_depth in range(1, depth_limit + 1):
        nodes = [0]
        table = {}

        def search(mask, difference, turn, depth, alpha, beta):
            nodes[0] += 1
            if nodes[0] > NODE_BUDGET:
                raise SearchLimit

            if mask == FULL_MASK:
                return terminal_value(difference)

            counts, moves = position_info(mask)
            unclaimed = sum(count < 4 for count in counts)
            if difference > unclaimed or -difference > unclaimed:
                return static_value(mask, difference, turn)

            has_capture = any(captured for _, captured, _ in moves)
            if depth <= 0 and not has_capture:
                return static_value(mask, difference, turn)

            key = (mask, difference, turn, depth)
            original_alpha, original_beta = alpha, beta
            entry = table.get(key)
            preferred = None
            if entry is not None:
                value, flag, preferred = entry
                if flag == 0:
                    return value
                if flag == 1:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value

            best = -INF if turn == 1 else INF
            best_move = None

            for edge, captured, exposed in ordered_moves(mask, preferred):
                # A sole available capture that does not expose another square
                # is a non-branching enclosure for depth-counting purposes.
                forced = (
                    captured > 0
                    and exposed == 0
                    and sum(1 for _, n, _ in moves if n) == 1
                    and len(moves) == 1
                )
                next_depth = depth if forced else depth - 1
                next_turn = turn if captured else -turn
                value = search(
                    mask | (1 << edge),
                    difference + turn * captured,
                    next_turn,
                    next_depth,
                    alpha,
                    beta,
                )

                if turn == 1:
                    if value > best:
                        best, best_move = value, edge
                    alpha = max(alpha, best)
                else:
                    if value < best:
                        best, best_move = value, edge
                    beta = min(beta, best)
                if alpha >= beta:
                    break

            flag = -1 if best <= original_alpha else 1 if best >= original_beta else 0
            table[key] = (best, flag, best_move)
            return best

        try:
            iteration_best = None
            iteration_value = -INF
            alpha = -INF
            for edge, captured, _ in ordered_moves(occupied, best_edge):
                value = search(
                    occupied | (1 << edge),
                    score + captured,
                    1 if captured else -1,
                    iteration_depth - 1,
                    alpha,
                    INF,
                )
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = edge
                alpha = max(alpha, iteration_value)

            if iteration_best is not None:
                best_edge = iteration_best
        except SearchLimit:
            # Discard the incomplete iteration.
            break

    return FENCES[best_edge]
