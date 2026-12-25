from functools import lru_cache

ROWS = 7
COLS = 13
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 26

# Each square is represented by the indices of its top, bottom, left,
# and right fence slots. Fence slots are indexed by their board coordinates.
SQUARES = []
FENCE_COORDS = []
FENCE_INDEX = {}

for r in range(ROWS):
    for c in range(COLS):
        if (r + c) % 2 == 1:
            FENCE_INDEX[(r, c)] = len(FENCE_COORDS)
            FENCE_COORDS.append((r, c))

for r in range(1, ROWS, 2):
    for c in range(1, COLS, 2):
        SQUARES.append((
            FENCE_INDEX[(r - 1, c)],
            FENCE_INDEX[(r + 1, c)],
            FENCE_INDEX[(r, c - 1)],
            FENCE_INDEX[(r, c + 1)],
        ))

FENCE_COUNT = len(FENCE_COORDS)
SQUARE_COUNT = len(SQUARES)
SQUARE_FENCES = [set(s) for s in SQUARES]
FENCE_SQUARES = [[] for _ in range(FENCE_COUNT)]

for si, square in enumerate(SQUARES):
    for fi in square:
        FENCE_SQUARES[fi].append(si)


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using bounded alpha-beta search and endgame search."""
    planted = 0
    mask = 0
    owners_x = owners_y = 0

    for i, (r, c) in enumerate(FENCE_COORDS):
        if board[r][c] != "":
            mask |= 1 << i
            planted += 1

    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            if board[r][c] == "X":
                owners_x += 1
            elif board[r][c] == "Y":
                owners_y += 1

    remaining = FENCE_COUNT - planted
    root_player = 0  # X
    node_count = 0
    aborted = False

    # A position is described by its fence mask and player to move.
    # Captures are inferred from the mask; the board's existing ownership
    # is included in the score offset.
    def square_count(mask_value, si):
        return sum((mask_value >> fi) & 1 for fi in SQUARES[si])

    def immediate_moves(mask_value):
        result = []
        for fi in range(FENCE_COUNT):
            if (mask_value >> fi) & 1:
                continue
            captures = 0
            for si in FENCE_SQUARES[fi]:
                if square_count(mask_value, si) == 3:
                    captures += 1
            if captures:
                result.append((fi, captures))
        return result

    def safe_moves(mask_value):
        result = []
        for fi in range(FENCE_COUNT):
            if (mask_value >> fi) & 1:
                continue
            makes_three = False
            for si in FENCE_SQUARES[fi]:
                if square_count(mask_value, si) == 2:
                    makes_three = True
                    break
            if not makes_three:
                result.append(fi)
        return result

    def evaluate(mask_value, player):
        # Static estimate: current score plus a modest preference for
        # untouched/safely playable squares over handing out captures.
        x, y = owners_x, owners_y
        for si, square in enumerate(SQUARES):
            if any(board[(si // 6) * 2 + 1][(si % 6) * 2 + 1] in ("X", "Y")
                   for _ in (0,)):
                continue
            n = square_count(mask_value, si)
            if n == 3:
                # The player to move can claim this square immediately.
                if player == 0:
                    x += 0.85
                else:
                    y += 0.85
            elif n == 2:
                # Two-sided squares are often part of a future chain.
                if player == 0:
                    x += 0.10
                else:
                    y += 0.10
        return x - y

    def terminal(mask_value):
        return mask_value.bit_count() == FENCE_COUNT

    def search(mask_value, player, depth, alpha, beta, ply):
        nonlocal node_count, aborted
        node_count += 1
        if node_count > NODE_BUDGET:
            aborted = True
            return evaluate(mask_value, player)

        if terminal(mask_value):
            return owners_x - owners_y

        captures = immediate_moves(mask_value)

        # Quiescence: do not stop while an enclosure is available.
        if depth <= 0 and not captures:
            return evaluate(mask_value, player)

        if depth <= 0:
            depth = 1

        moves = captures if captures else [(fi, 0) for fi in safe_moves(mask_value)]
        if not moves:
            moves = [(fi, 0) for fi in range(FENCE_COUNT)
                     if not (mask_value >> fi) & 1]

        maximizing = player == 0
        best = float("-inf") if maximizing else float("inf")

        # Prefer immediate captures, then moves that do not create a
        # three-sided square for the opponent.
        def ordering(item):
            fi, cap = item
            new_mask = mask_value | (1 << fi)
            danger = sum(
                1 for si in FENCE_SQUARES[fi]
                if square_count(mask_value, si) == 2
            )
            return (cap, -danger)

        moves.sort(key=ordering, reverse=maximizing)

        for fi, cap in moves:
            new_mask = mask_value | (1 << fi)
            if cap:
                value = search(new_mask, player, depth, alpha, beta, ply + 1)
            else:
                value = search(new_mask, 1 - player, depth - 1,
                               alpha, beta, ply + 1)

            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if beta <= alpha or aborted:
                break

        return best

    legal = [i for i in range(FENCE_COUNT) if not (mask >> i) & 1]
    if not legal:
        return (0, 1)

    depth_limit = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH
    best_move = legal[0]
    previous_scores = {}

    for depth in range(1, depth_limit + 1):
        node_count = 0
        aborted = False
        alpha, beta = float("-inf"), float("inf")
        candidates = []

        ordered = sorted(
            legal,
            key=lambda fi: (
                sum(1 for si in FENCE_SQUARES[fi]
                    if square_count(mask, si) == 3),
                -sum(1 for si in FENCE_SQUARES[fi]
                     if square_count(mask, si) == 2),
            ),
            reverse=True,
        )

        for fi in ordered:
            new_mask = mask | (1 << fi)
            captures = sum(
                1 for si in FENCE_SQUARES[fi] if square_count(mask, si) == 3
            )
            value = search(new_mask, 0 if captures else 1, depth, alpha, beta, 1)
            candidates.append((value, fi))
            if aborted:
                break
            alpha = max(alpha, value)

        if aborted or not candidates:
            break

        # Optimize final result first: win, then draw, then loss.
        def outcome_key(item):
            value, fi = item
            if value > 0.001:
                tier = 2
            elif value < -0.001:
                tier = 0
            else:
                tier = 1
            return (tier, value if tier != 0 else -value)

        candidates.sort(key=outcome_key, reverse=True)
        best_move = candidates[0][1]
        previous_scores = dict((fi, value) for value, fi in candidates)

    return FENCE_COORDS[best_move]
