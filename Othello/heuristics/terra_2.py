# EktaJossGame player: X is always the maximizing side.
#
# The search uses alpha-beta pruning, iterative deepening, a per-search
# transposition table, and a limit of 25,000 visited nodes. It attempts
# an exact search when at most 11 cells are empty, falling back to
# depth-limited search if the node limit is reached.

ROWS, COLS = 7, 6
N = ROWS * COLS
FULL = (1 << N) - 1
DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),             (0, 1),
    (1, -1),  (1, 0),   (1, 1),
)
CORNERS = (0, COLS - 1, (ROWS - 1) * COLS, N - 1)
CORNER_MASK = sum(1 << i for i in CORNERS)
WIN_SCORE = 1_000_000
INF = 2_000_000
NODE_LIMIT = 25_000

# Rays are ordered from the placement square outward.
RAYS = []
for square in range(N):
    row, col = divmod(square, COLS)
    square_rays = []
    for dr, dc in DIRECTIONS:
        ray = []
        r, c = row + dr, col + dc
        while 0 <= r < ROWS and 0 <= c < COLS:
            ray.append(1 << (r * COLS + c))
            r += dr
            c += dc
        square_rays.append(tuple(ray))
    RAYS.append(tuple(square_rays))


def _moves(own, opp):
    """Return (square, flipped_bits) for each legal move."""
    empty = FULL ^ (own | opp)
    result = []
    while empty:
        bit = empty & -empty
        empty ^= bit
        square = bit.bit_length() - 1
        flips = 0
        for ray in RAYS[square]:
            captured = 0
            for cell in ray:
                if cell & opp:
                    captured |= cell
                else:
                    if cell & own:
                        flips |= captured
                    break
        if flips:
            result.append((square, flips))
    return result


def _evaluate(x, y, x_moves=None, y_moves=None):
    """Nonterminal evaluation, kept well below any terminal win/loss."""
    occupied = (x | y).bit_count()
    if x_moves is None:
        x_moves = _moves(x, y)
    if y_moves is None:
        y_moves = _moves(y, x)

    score = 35 * (len(x_moves) - len(y_moves))
    score += 300 * ((x & CORNER_MASK).bit_count() -
                    (y & CORNER_MASK).bit_count())

    # Squares adjacent to an unoccupied corner are often dangerous.
    for corner in CORNERS:
        corner_bit = 1 << corner
        if not (corner_bit & (x | y)):
            r, c = divmod(corner, COLS)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < ROWS and 0 <= cc < COLS:
                        bit = 1 << (rr * COLS + cc)
                        if x & bit:
                            score -= 75
                        elif y & bit:
                            score += 75

    # Disc count matters more as the board fills.
    score += (x.bit_count() - y.bit_count()) * (2 + occupied // 8)
    return score


def _terminal_score(x, y):
    difference = x.bit_count() - y.bit_count()
    if difference > 0:
        return WIN_SCORE + difference
    if difference < 0:
        return -WIN_SCORE + difference
    return 0


class _BudgetExceeded(Exception):
    pass


class _Search:
    def __init__(self):
        self.nodes = 0
        self.table = {}

    def search(self, x, y, turn, depth, alpha, beta, exact=False):
        self.nodes += 1
        if self.nodes > NODE_LIMIT:
            raise _BudgetExceeded

        key = (x, y, turn, depth, exact)
        original_alpha, original_beta = alpha, beta
        entry = self.table.get(key)
        preferred = None
        if entry is not None:
            value, flag, preferred = entry
            if flag == 0:
                return value, preferred
            if flag == 1:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value, preferred

        own, opp = (x, y) if turn == 0 else (y, x)
        moves = _moves(own, opp)
        if not moves:
            other_moves = _moves(opp, own)
            if not other_moves:
                return _terminal_score(x, y), None
            if not exact and depth <= 0:
                if turn == 0:
                    return _evaluate(x, y, [], other_moves), None
                return _evaluate(x, y, other_moves, []), None
            next_depth = depth if exact else depth - 1
            value, _ = self.search(
                x, y, 1 - turn, next_depth, alpha, beta, exact
            )
            return value, None

        if not exact and depth <= 0:
            if turn == 0:
                return _evaluate(x, y, moves, None), None
            return _evaluate(x, y, None, moves), None

        def ordering(move):
            square, flips = move
            bit = 1 << square
            corner_bonus = 10000 if bit & CORNER_MASK else 0
            preferred_bonus = 20000 if square == preferred else 0
            r, c = divmod(square, COLS)
            edge_bonus = 30 if r in (0, ROWS - 1) or c in (0, COLS - 1) else 0
            return preferred_bonus + corner_bonus + edge_bonus + flips.bit_count()

        moves.sort(key=ordering, reverse=True)
        best_move = moves[0][0]
        best = -INF if turn == 0 else INF
        next_depth = depth if exact else depth - 1

        for square, flips in moves:
            bit = 1 << square
            if turn == 0:
                nx, ny = x | bit | flips, y & ~flips
            else:
                nx, ny = x & ~flips, y | bit | flips
            value, _ = self.search(
                nx, ny, 1 - turn, next_depth, alpha, beta, exact
            )
            if turn == 0:
                if value > best:
                    best, best_move = value, square
                alpha = max(alpha, best)
            else:
                if value < best:
                    best, best_move = value, square
                beta = min(beta, best)
            if alpha >= beta:
                break

        flag = -1 if best <= original_alpha else 1 if best >= original_beta else 0
        self.table[key] = (best, flag, best_move)
        return best, best_move


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    x = y = 0
    for r in range(ROWS):
        for c in range(COLS):
            bit = 1 << (r * COLS + c)
            if board[r][c] == "X":
                x |= bit
            elif board[r][c] == "Y":
                y |= bit

    legal = _moves(x, y)
    # The interface guarantees at least one legal move.
    best_move = legal[0][0]
    empty_count = N - (x | y).bit_count()

    if empty_count <= 11:
        try:
            _, move = _Search().search(x, y, 0, 0, -INF, INF, exact=True)
            if move is not None:
                return divmod(move, COLS)
        except _BudgetExceeded:
            pass
        max_depth = empty_count + 2
    else:
        max_depth = 7

    for depth in range(1, max_depth + 1):
        try:
            _, move = _Search().search(x, y, 0, depth, -INF, INF)
            if move is not None:
                best_move = move
        except _BudgetExceeded:
            break

    return divmod(best_move, COLS)
