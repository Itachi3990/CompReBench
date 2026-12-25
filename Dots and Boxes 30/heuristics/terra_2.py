# Bounded, iterative-deepening alpha-beta search for BhumiDosshu.
#
# myHeuristic(board) always returns a legal fence for X. The search models
# extra turns and both players' scores. It cannot guarantee a win or draw:
# some positions are already lost, and the node budget limits lookahead.

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20

# Index every fence and record the boxes adjacent to it.
_FENCES = [(r, c) for r in range(9) for c in range(11) if (r + c) % 2]
_FENCE_INDEX = {p: i for i, p in enumerate(_FENCES)}
_BOX_EDGES = []
_EDGE_BOXES = [[] for _ in _FENCES]

for r in range(1, 9, 2):
    for c in range(1, 11, 2):
        edges = tuple(
            _FENCE_INDEX[p]
            for p in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        )
        box = len(_BOX_EDGES)
        _BOX_EDGES.append(edges)
        for edge in edges:
            _EDGE_BOXES[edge].append(box)

_BOX_MASKS = [sum(1 << e for e in edges) for edges in _BOX_EDGES]
_ALL_EDGES = (1 << len(_FENCES)) - 1
_WIN_VALUE = 10_000


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    planted = 0
    for i, (r, c) in enumerate(_FENCES):
        if board[r][c] != "":
            planted |= 1 << i

    score = sum(
        (board[r][c] == "X") - (board[r][c] == "Y")
        for r in range(1, 9, 2)
        for c in range(1, 11, 2)
    )
    remaining = len(_FENCES) - planted.bit_count()

    # The harness guarantees that at least one legal move exists.
    legal = [i for i in range(len(_FENCES)) if not (planted >> i) & 1]

    def move_features(mask, edge):
        """Return (boxes completed, new three-sided boxes)."""
        completed = 0
        exposed = 0
        for box in _EDGE_BOXES[edge]:
            count = (mask & _BOX_MASKS[box]).bit_count()
            if count == 3:
                completed += 1
            elif count == 2:
                exposed += 1
        return completed, exposed

    def ordered_moves(mask, preferred=None):
        moves = []
        empty = _ALL_EDGES ^ mask
        while empty:
            bit = empty & -empty
            edge = bit.bit_length() - 1
            empty ^= bit
            gain, exposed = move_features(mask, edge)
            # Captures first, then safe moves. Preferred transposition-table
            # moves are searched first to improve alpha-beta pruning.
            priority = (edge == preferred, gain > 0, gain, -exposed)
            moves.append((priority, edge, gain, exposed))
        moves.sort(reverse=True)
        return moves

    def evaluate(mask, diff, turn):
        """Estimate score difference; turn is +1 for X and -1 for Y."""
        if mask == _ALL_EDGES:
            if diff > 0:
                return _WIN_VALUE + diff
            if diff < 0:
                return -_WIN_VALUE + diff
            return 0

        # Three-sided boxes are threats available to the player to move.
        threats = sum(
            (mask & box_mask).bit_count() == 3 for box_mask in _BOX_MASKS
        )
        return diff * 100 + turn * threats * 15

    # A legal fallback is available even if the first iteration runs out.
    fallback = ordered_moves(planted)[0][1]
    best_edge = fallback
    depth_limit = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH

    for iteration_depth in range(1, depth_limit + 1):
        nodes = [0]
        # Entries: (depth, value, bound type, best move).
        table = {}

        def search(mask, diff, turn, depth, alpha, beta):
            nodes[0] += 1
            if nodes[0] > NODE_BUDGET:
                raise _BudgetExceeded

            if mask == _ALL_EDGES:
                return evaluate(mask, diff, turn)

            original_alpha, original_beta = alpha, beta
            key = (mask, diff, turn)
            entry = table.get(key)
            preferred = None
            if entry is not None:
                old_depth, value, bound, preferred = entry
                if old_depth >= depth:
                    if bound == "exact":
                        return value
                    if bound == "lower":
                        alpha = max(alpha, value)
                    else:
                        beta = min(beta, value)
                    if alpha >= beta:
                        return value

            moves = ordered_moves(mask, preferred)
            captures = sum(gain > 0 for _, _, gain, _ in moves)

            # Do not stop in the middle of an enclosure sequence. At depth
            # zero, search all legal continuations if a capture is available,
            # including moves that concede boxes. The node budget bounds this
            # potentially expensive quiescence search.
            if depth <= 0 and captures == 0:
                return evaluate(mask, diff, turn)

            best = -float("inf") if turn == 1 else float("inf")
            best_move = None

            for _, edge, gain, exposed in moves:
                next_mask = mask | (1 << edge)
                next_turn = turn if gain else -turn

                # A unique available enclosure that creates no new
                # three-sided box costs no depth.
                free_capture = gain > 0 and captures == 1 and exposed == 0
                next_depth = depth if free_capture else depth - 1

                value = search(
                    next_mask, diff + turn * gain, next_turn,
                    next_depth, alpha, beta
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

            if best <= original_alpha:
                bound = "upper"
            elif best >= original_beta:
                bound = "lower"
            else:
                bound = "exact"
            table[key] = (depth, best, bound, best_move)
            return best

        try:
            root_moves = ordered_moves(planted, best_edge)
            root_captures = sum(gain > 0 for _, _, gain, _ in root_moves)
            iteration_best = None
            iteration_value = -float("inf")
            alpha = -float("inf")
            beta = float("inf")

            for _, edge, gain, exposed in root_moves:
                free_capture = gain > 0 and root_captures == 1 and exposed == 0
                value = search(
                    planted | (1 << edge),
                    score + gain,
                    1 if gain else -1,
                    iteration_depth if free_capture else iteration_depth - 1,
                    alpha,
                    beta,
                )
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = edge
                alpha = max(alpha, iteration_value)

            # Only retain a fully completed iteration.
            best_edge = iteration_best
        except _BudgetExceeded:
            break

    return _FENCES[best_edge]
