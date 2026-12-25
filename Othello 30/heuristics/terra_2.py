from functools import lru_cache

ROWS, COLS = 5, 6
SIZE = ROWS * COLS
FULL = (1 << SIZE) - 1
DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
CORNERS = (0, COLS - 1, (ROWS - 1) * COLS, SIZE - 1)
CORNER_MASK = sum(1 << i for i in CORNERS)
EDGE_MASK = sum(
    1 << (r * COLS + c)
    for r in range(ROWS)
    for c in range(COLS)
    if (r in (0, ROWS - 1) or c in (0, COLS - 1))
    and r * COLS + c not in CORNERS
)

RAYS = []
for square in range(SIZE):
    r, c = divmod(square, COLS)
    rays = []
    for dr, dc in DIRECTIONS:
        ray = []
        rr, cc = r + dr, c + dc
        while 0 <= rr < ROWS and 0 <= cc < COLS:
            ray.append(1 << (rr * COLS + cc))
            rr += dr
            cc += dc
        rays.append(tuple(ray))
    RAYS.append(tuple(rays))


def _moves(own, opponent):
    empty = FULL & ~(own | opponent)
    result = []
    while empty:
        bit = empty & -empty
        empty ^= bit
        square = bit.bit_length() - 1
        flips = 0
        for ray in RAYS[square]:
            captured = 0
            for target in ray:
                if target & opponent:
                    captured |= target
                else:
                    if target & own:
                        flips |= captured
                    break
        if flips:
            result.append((square, flips))
    return result


def _evaluate(x, y):
    """Position estimate from X's perspective; terminal scores dominate it."""
    occupied = (x | y).bit_count()
    mx = len(_moves(x, y))
    my = len(_moves(y, x))
    score = 14 * (mx - my)
    score += 120 * ((x & CORNER_MASK).bit_count() -
                    (y & CORNER_MASK).bit_count())
    score += 8 * ((x & EDGE_MASK).bit_count() -
                  (y & EDGE_MASK).bit_count())

    # Squares adjacent to an unoccupied corner can give that corner away.
    for corner in CORNERS:
        corner_bit = 1 << corner
        if not ((x | y) & corner_bit):
            r, c = divmod(corner, COLS)
            for dr, dc in DIRECTIONS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    bit = 1 << (rr * COLS + cc)
                    if x & bit:
                        score -= 28
                    elif y & bit:
                        score += 28

    # Frontier discs border an empty square and are easier to attack.
    empty = FULL & ~(x | y)
    frontier_x = frontier_y = 0
    for square in range(SIZE):
        bit = 1 << square
        if not ((x | y) & bit):
            continue
        if any(ray and (ray[0] & empty) for ray in RAYS[square]):
            frontier_x += bool(x & bit)
            frontier_y += bool(y & bit)
    score += 5 * (frontier_y - frontier_x)
    score += (1 if occupied < 20 else 4) * (x.bit_count() - y.bit_count())
    return score


def _terminal(x, y):
    difference = x.bit_count() - y.bit_count()
    if difference > 0:
        return 100000 + difference
    if difference < 0:
        return -100000 + difference
    return 0


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Select an X move using budgeted iterative-deepening alpha-beta search.
    The budget is 8,000 visited nodes per iteration. A completed iteration
    replaces the previous result; an interrupted iteration is discarded.
    Like any bounded heuristic, this cannot guarantee avoiding a loss.
    """
    x = y = 0
    for r in range(ROWS):
        for c in range(COLS):
            bit = 1 << (r * COLS + c)
            if board[r][c] == "X":
                x |= bit
            elif board[r][c] == "Y":
                y |= bit

    root_moves = _moves(x, y)
    if not root_moves:
        raise ValueError("myHeuristic requires at least one legal X move")

    def order(moves, preferred=None):
        return sorted(
            moves,
            key=lambda move: (
                move[0] == preferred,
                bool((1 << move[0]) & CORNER_MASK),
                bool((1 << move[0]) & EDGE_MASK),
                move[1].bit_count(),
            ),
            reverse=True,
        )

    best_square = order(root_moves)[0][0]
    empty_count = SIZE - (x | y).bit_count()
    max_depth = empty_count + 2 if empty_count <= 5 else 5

    for depth in range(1, max_depth + 1):
        nodes = [0]
        # Cache exact values only, avoiding incorrect reuse of alpha-beta bounds.
        cache = {}

        def search(px, py, side, remaining, alpha, beta, passed):
            nodes[0] += 1
            if nodes[0] > 8000:
                raise _BudgetExceeded

            if (px | py) == FULL:
                return _terminal(px, py)

            key = (px, py, side, remaining, passed)
            if key in cache:
                return cache[key]

            own, other = (px, py) if side == "X" else (py, px)
            moves = _moves(own, other)
            if not moves:
                if passed:
                    return _terminal(px, py)
                if remaining == 0:
                    return _evaluate(px, py)
                return search(px, py, "Y" if side == "X" else "X",
                              remaining - 1, alpha, beta, True)

            if remaining == 0:
                return _evaluate(px, py)

            original_alpha, original_beta = alpha, beta
            if side == "X":
                value = -float("inf")
                for square, flips in order(moves):
                    bit = 1 << square
                    value = max(value, search(
                        px | bit | flips, py & ~flips, "Y",
                        remaining - 1, alpha, beta, False))
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        break
            else:
                value = float("inf")
                for square, flips in order(moves):
                    bit = 1 << square
                    value = min(value, search(
                        px & ~flips, py | bit | flips, "X",
                        remaining - 1, alpha, beta, False))
                    beta = min(beta, value)
                    if alpha >= beta:
                        break

            if original_alpha < value < original_beta:
                cache[key] = value
            return value

        try:
            # Count the root as a visited node.
            nodes[0] = 1
            iteration_best = None
            iteration_value = -float("inf")
            alpha = -float("inf")
            for square, flips in order(root_moves, best_square):
                bit = 1 << square
                value = search(x | bit | flips, y & ~flips, "Y",
                               depth - 1, alpha, float("inf"), False)
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = square
                alpha = max(alpha, iteration_value)
            best_square = iteration_best
        except _BudgetExceeded:
            break

    return divmod(best_square, COLS)
