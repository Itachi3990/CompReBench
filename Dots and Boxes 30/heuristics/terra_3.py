from functools import lru_cache

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20

# Index every fence and record the boxes adjacent to it.
_FENCES = [
    (r, c)
    for r in range(9)
    for c in range(11)
    if (r + c) % 2 == 1
]
_FENCE_INDEX = {pos: i for i, pos in enumerate(_FENCES)}
_BOX_MASKS = []
_EDGE_BOXES = [[] for _ in _FENCES]

for r in range(1, 9, 2):
    for c in range(1, 11, 2):
        edges = (
            _FENCE_INDEX[(r - 1, c)],
            _FENCE_INDEX[(r + 1, c)],
            _FENCE_INDEX[(r, c - 1)],
            _FENCE_INDEX[(r, c + 1)],
        )
        box_index = len(_BOX_MASKS)
        _BOX_MASKS.append(sum(1 << edge for edge in edges))
        for edge in edges:
            _EDGE_BOXES[edge].append(box_index)

_FULL_MASK = (1 << len(_FENCES)) - 1
_BOX_MASKS = tuple(_BOX_MASKS)
_EDGE_BOXES = tuple(tuple(boxes) for boxes in _EDGE_BOXES)


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose a legal fence for X using bounded iterative-deepening minimax.

    Search is approximate if the node budget prevents completing an iteration;
    consequently, a win or draw cannot be guaranteed against every opponent.
    """
    mask = 0
    for i, (r, c) in enumerate(_FENCES):
        if board[r][c] != "":
            mask |= 1 << i

    score = sum(
        (board[r][c] == "X") - (board[r][c] == "Y")
        for r in range(1, 9, 2)
        for c in range(1, 11, 2)
    )
    remaining = len(_FENCES) - mask.bit_count()
    depth_limit = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH

    @lru_cache(maxsize=100_000)
    def position_info(position):
        counts = tuple((position & box).bit_count() for box in _BOX_MASKS)
        moves = []
        empty = _FULL_MASK ^ position

        while empty:
            bit = empty & -empty
            empty -= bit
            edge = bit.bit_length() - 1
            adjacent = _EDGE_BOXES[edge]
            captures = sum(counts[b] == 3 for b in adjacent)
            gifts = sum(counts[b] == 2 for b in adjacent)
            # Prefer captures, then moves that do not offer a box, and
            # prefer boundary moves when other features are equal.
            ordering = (captures * 100 - gifts * 20 - len(adjacent))
            moves.append((ordering, edge, captures, gifts))

        moves.sort(reverse=True)
        return counts, tuple(moves)

    def static_value(position, difference, turn):
        counts, moves = position_info(position)
        if not moves:
            # Terminal outcomes are separated decisively from estimates:
            # win > draw > loss.
            if difference > 0:
                return 100_000 + difference
            if difference < 0:
                return -100_000 + difference
            return 0

        # Claimed boxes dominate the estimate. Available captures are useful
        # to the player to move, but may involve strategic concessions.
        threatened = sum(count == 3 for count in counts)
        safe = sum(captures == 0 and gifts == 0
                   for _, _, captures, gifts in moves)
        estimate = difference * 100 + turn * min(threatened, 4) * 35
        if not threatened and not safe:
            estimate -= turn * 15
        return estimate

    # A legal fallback is available even if an iteration exceeds its budget.
    _, initial_moves = position_info(mask)
    best_edge = initial_moves[0][1]

    for depth in range(1, depth_limit + 1):
        nodes = 0
        table = {}

        def search(position, difference, turn, depth_left, alpha, beta):
            nonlocal nodes
            nodes += 1
            if nodes > NODE_BUDGET:
                raise _BudgetExceeded

            counts, moves = position_info(position)
            if not moves:
                return static_value(position, difference, turn)

            captures_available = any(move[2] for move in moves)
            if depth_left <= 0 and not captures_available:
                return static_value(position, difference, turn)

            key = (position, difference, turn, depth_left)
            cached = table.get(key)
            if cached is not None:
                return cached

            original_alpha, original_beta = alpha, beta
            best = -1_000_000 if turn == 1 else 1_000_000
            capture_count = sum(move[2] > 0 for move in moves)

            for _, edge, captured, gifts in moves:
                # A unique capture that creates no new three-sided box is
                # searched without consuming ordinary depth.
                forced_capture = (
                    captured > 0 and gifts == 0 and capture_count == 1
                )
                next_depth = depth_left if forced_capture else depth_left - 1
                next_turn = turn if captured else -turn
                value = search(
                    position | (1 << edge),
                    difference + turn * captured,
                    next_turn,
                    next_depth,
                    alpha,
                    beta,
                )

                if turn == 1:
                    best = max(best, value)
                    alpha = max(alpha, best)
                else:
                    best = min(best, value)
                    beta = min(beta, best)
                if alpha >= beta:
                    break

            # Store only exact values, not alpha-beta bounds.
            if original_alpha < best < original_beta:
                table[key] = best
            return best

        try:
            iteration_edge = best_edge
            iteration_value = -1_000_000
            alpha = -1_000_000
            beta = 1_000_000

            # Search the previous iteration's best move first.
            root_moves = sorted(
                initial_moves, key=lambda move: move[1] == best_edge, reverse=True
            )
            root_capture_count = sum(move[2] > 0 for move in root_moves)

            for _, edge, captured, gifts in root_moves:
                forced_capture = (
                    captured > 0 and gifts == 0 and root_capture_count == 1
                )
                value = search(
                    mask | (1 << edge),
                    score + captured,
                    1 if captured else -1,
                    depth if forced_capture else depth - 1,
                    alpha,
                    beta,
                )
                if value > iteration_value:
                    iteration_value = value
                    iteration_edge = edge
                alpha = max(alpha, iteration_value)

            best_edge = iteration_edge
        except _BudgetExceeded:
            break

    return _FENCES[best_edge]
