from functools import lru_cache

ROWS, COLS = 5, 6
ALL = (1 << (ROWS * COLS)) - 1
CORNERS = (0, COLS - 1, (ROWS - 1) * COLS, ROWS * COLS - 1)
CORNER_MASK = sum(1 << i for i in CORNERS)

# Squares adjacent to corners are dangerous while that corner is empty.
CORNER_NEIGHBORS = {
    0: (1, 6, 7),
    5: (4, 10, 11),
    24: (18, 19, 25),
    29: (22, 23, 28),
}

DIRECTIONS = [
    (dr, dc)
    for dr in (-1, 0, 1)
    for dc in (-1, 0, 1)
    if dr or dc
]

RAYS = []
NEIGHBORS = []
for square in range(ROWS * COLS):
    r, c = divmod(square, COLS)
    rays = []
    neighbors = 0
    for dr, dc in DIRECTIONS:
        rr, cc = r + dr, c + dc
        ray = []
        while 0 <= rr < ROWS and 0 <= cc < COLS:
            index = rr * COLS + cc
            ray.append(1 << index)
            rr += dr
            cc += dc
        rays.append(tuple(ray))
        if ray:
            neighbors |= ray[0]
    RAYS.append(tuple(rays))
    NEIGHBORS.append(neighbors)


@lru_cache(maxsize=100000)
def legal_moves(me, opponent):
    """Return (square, flipped_mask) pairs for the side to move."""
    empty = ALL & ~(me | opponent)
    result = []
    while empty:
        bit = empty & -empty
        empty ^= bit
        square = bit.bit_length() - 1
        flips = 0
        for ray in RAYS[square]:
            captured = 0
            for target in ray:
                if opponent & target:
                    captured |= target
                else:
                    if captured and me & target:
                        flips |= captured
                    break
        if flips:
            result.append((square, flips))
    return tuple(result)


def evaluate(x, y, x_moves=None, y_moves=None):
    """Nonterminal evaluation, always from X's perspective."""
    if x_moves is None:
        x_moves = legal_moves(x, y)
    if y_moves is None:
        y_moves = legal_moves(y, x)

    occupied = x | y
    empties = 30 - occupied.bit_count()
    score = 85 * ((x & CORNER_MASK).bit_count() -
                  (y & CORNER_MASK).bit_count())
    score += 9 * (len(x_moves) - len(y_moves))

    # Occupying squares next to an empty corner often gives it away.
    for corner, adjacent in CORNER_NEIGHBORS.items():
        if not (occupied & (1 << corner)):
            for square in adjacent:
                bit = 1 << square
                if x & bit:
                    score -= 18
                elif y & bit:
                    score += 18

    # Frontier discs are exposed to conversion.
    empty_mask = ALL & ~occupied
    x_frontier = y_frontier = 0
    pieces = occupied
    while pieces:
        bit = pieces & -pieces
        pieces ^= bit
        square = bit.bit_length() - 1
        if NEIGHBORS[square] & empty_mask:
            if x & bit:
                x_frontier += 1
            else:
                y_frontier += 1
    score += 4 * (y_frontier - x_frontier)

    # Disc counts matter more as the board fills.
    score += (2 if empties > 12 else 5) * (x.bit_count() - y.bit_count())
    return score


def terminal_score(x, y):
    difference = x.bit_count() - y.bit_count()
    if difference > 0:
        return 100000 + difference
    if difference < 0:
        return -100000 + difference
    return 0


class BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose a legal X move using budgeted iterative-deepening alpha-beta.

    Search is heuristic under the node budget, so it cannot guarantee a
    win or draw. Each completed iteration replaces the previous result.
    """
    x = y = 0
    for r in range(ROWS):
        for c in range(COLS):
            bit = 1 << (r * COLS + c)
            if board[r][c] == "X":
                x |= bit
            elif board[r][c] == "Y":
                y |= bit

    root_moves = legal_moves(x, y)
    if not root_moves:
        raise ValueError("myHeuristic requires at least one legal X move")

    empties = 30 - (x | y).bit_count()
    max_depth = empties + 2 if empties <= 5 else 5
    best_move = root_moves[0][0]
    preferred = best_move

    def order_moves(moves, occupied, first=None):
        def key(move):
            square, flips = move
            priority = 10000 if square == first else 0
            if square in CORNERS:
                priority += 1000
            for corner, adjacent in CORNER_NEIGHBORS.items():
                if not occupied & (1 << corner) and square in adjacent:
                    priority -= 150
            return priority + flips.bit_count()
        return sorted(moves, key=key, reverse=True)

    for depth in range(1, max_depth + 1):
        nodes = [0]
        # Exact values only: cut-off bounds are not stored.
        cache = {}

        def search(xmask, ymask, turn_x, remaining, alpha, beta):
            nodes[0] += 1
            if nodes[0] > 8000:
                raise BudgetExceeded

            key = (xmask, ymask, turn_x, remaining)
            if key in cache:
                return cache[key]

            me, opponent = (xmask, ymask) if turn_x else (ymask, xmask)
            moves = legal_moves(me, opponent)
            if not moves:
                other_moves = legal_moves(opponent, me)
                if not other_moves:
                    return terminal_score(xmask, ymask)
                if remaining == 0:
                    return evaluate(xmask, ymask)
                return search(xmask, ymask, not turn_x, remaining - 1,
                              alpha, beta)

            if remaining == 0:
                return evaluate(xmask, ymask)

            original_alpha, original_beta = alpha, beta
            value = -10**9 if turn_x else 10**9
            for square, flips in order_moves(moves, xmask | ymask):
                bit = 1 << square
                if turn_x:
                    child = search(xmask | bit | flips, ymask & ~flips,
                                   False, remaining - 1, alpha, beta)
                    value = max(value, child)
                    alpha = max(alpha, value)
                else:
                    child = search(xmask & ~flips, ymask | bit | flips,
                                   True, remaining - 1, alpha, beta)
                    value = min(value, child)
                    beta = min(beta, value)
                if alpha >= beta:
                    break

            if original_alpha < value < original_beta:
                cache[key] = value
            return value

        try:
            # Count the root as a visited node.
            nodes[0] = 1
            iteration_move = preferred
            iteration_value = -10**9
            alpha, beta = -10**9, 10**9
            for square, flips in order_moves(root_moves, x | y, preferred):
                value = search(x | (1 << square) | flips, y & ~flips,
                               False, depth - 1, alpha, beta)
                if value > iteration_value:
                    iteration_value = value
                    iteration_move = square
                alpha = max(alpha, iteration_value)
            best_move = preferred = iteration_move
        except BudgetExceeded:
            break

    return divmod(best_move, COLS)
