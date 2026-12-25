# EktaJossGame player. The board passed to myHeuristic is never modified.
#
# Search uses iterative-deepening alpha-beta with a fresh 25,000-node budget
# for each depth. With at most 11 empty cells, it first attempts an exact
# search; if that exceeds the budget, it falls back to iterative deepening.
# No heuristic search can guarantee that a loss will always be avoided.

ROWS, COLS = 7, 6
N = ROWS * COLS
FULL = (1 << N) - 1
DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),            (0, 1),
    (1, -1),  (1, 0),   (1, 1),
)

# Each shift masks out cells from which that direction leaves the board.
SHIFTS = []
for dr, dc in DIRECTIONS:
    mask = 0
    for r in range(ROWS):
        for c in range(COLS):
            if 0 <= r + dr < ROWS and 0 <= c + dc < COLS:
                mask |= 1 << (r * COLS + c)
    SHIFTS.append((dr * COLS + dc, mask))

CORNERS = (1 << 0) | (1 << (COLS - 1)) | (1 << ((ROWS - 1) * COLS)) | (1 << (N - 1))
EDGES = 0
for r in range(ROWS):
    for c in range(COLS):
        if r in (0, ROWS - 1) or c in (0, COLS - 1):
            EDGES |= 1 << (r * COLS + c)

CORNER_NEIGHBORS = []
for r, c in ((0, 0), (0, COLS - 1), (ROWS - 1, 0), (ROWS - 1, COLS - 1)):
    neighbors = 0
    for dr, dc in DIRECTIONS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < ROWS and 0 <= cc < COLS:
            neighbors |= 1 << (rr * COLS + cc)
    CORNER_NEIGHBORS.append((1 << (r * COLS + c), neighbors))


def _shift(bits, delta, mask):
    bits &= mask
    return (bits << delta) if delta > 0 else (bits >> -delta)


def _legal(me, opp):
    empty = FULL ^ (me | opp)
    moves = 0
    for delta, mask in SHIFTS:
        line = _shift(me, delta, mask) & opp
        # At most five opposing discs can lie between a move and an anchor.
        for _ in range(4):
            line |= _shift(line, delta, mask) & opp
        moves |= _shift(line, delta, mask) & empty
    return moves


def _flips(move, me, opp):
    result = 0
    for delta, mask in SHIFTS:
        p = _shift(move, delta, mask)
        captured = 0
        while p & opp:
            captured |= p
            p = _shift(p, delta, mask)
        if p & me:
            result |= captured
    return result


def _evaluate(me, opp):
    """Position value from the current player's perspective."""
    empty = FULL ^ (me | opp)
    remaining = empty.bit_count()
    my_moves = _legal(me, opp).bit_count()
    their_moves = _legal(opp, me).bit_count()

    score = 90 * ((me & CORNERS).bit_count() - (opp & CORNERS).bit_count())
    score += 10 * (my_moves - their_moves)
    score += 5 * ((me & EDGES).bit_count() - (opp & EDGES).bit_count())

    # Discs adjacent to an unoccupied corner can give it away.
    for corner, neighbors in CORNER_NEIGHBORS:
        if empty & corner:
            score -= 18 * ((me & neighbors).bit_count() - (opp & neighbors).bit_count())

    # Frontier discs are vulnerable to future flips.
    adjacent_empty = 0
    for delta, mask in SHIFTS:
        adjacent_empty |= _shift(empty, delta, mask)
    score -= 3 * ((me & adjacent_empty).bit_count() - (opp & adjacent_empty).bit_count())

    # Disc count becomes more informative as the board fills.
    disc_weight = 1 if remaining > 20 else (3 if remaining > 10 else 8)
    score += disc_weight * (me.bit_count() - opp.bit_count())
    return score


def _terminal(me, opp):
    diff = me.bit_count() - opp.bit_count()
    if diff > 0:
        return 100000 + diff
    if diff < 0:
        return -100000 + diff
    return 0


class _BudgetExceeded(Exception):
    pass


class _Search:
    def __init__(self, budget=25000):
        self.budget = budget
        self.nodes = 0
        self.table = {}

    def search(self, me, opp, depth, alpha, beta, passed=False):
        self.nodes += 1
        if self.nodes > self.budget:
            raise _BudgetExceeded

        key = (me, opp, depth, passed)
        entry = self.table.get(key)
        original_alpha, original_beta = alpha, beta
        if entry is not None:
            value, flag, best = entry
            if flag == 0:
                return value, best
            if flag == 1:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value, best

        moves = _legal(me, opp)
        if not moves:
            if passed or not _legal(opp, me):
                return _terminal(me, opp), 0
            if depth == 0:
                return _evaluate(me, opp), 0
            value, _ = self.search(opp, me, depth - 1, -beta, -alpha, True)
            return -value, 0

        if depth == 0:
            return _evaluate(me, opp), 0

        options = []
        while moves:
            move = moves & -moves
            moves ^= move
            flips = _flips(move, me, opp)
            new_me = me | move | flips
            new_opp = opp & ~flips

            # Corners and low opponent mobility are useful ordering signals.
            order = 10000 if move & CORNERS else 0
            order += 100 if move & EDGES else 0
            order -= 20 * _legal(new_opp, new_me).bit_count()
            order += flips.bit_count()
            for corner, neighbors in CORNER_NEIGHBORS:
                if not ((me | opp) & corner) and move & neighbors:
                    order -= 300
            options.append((order, move, new_me, new_opp))
        options.sort(reverse=True)

        best_value = -10**9
        best_move = options[0][1]
        for _, move, new_me, new_opp in options:
            value, _ = self.search(new_opp, new_me, depth - 1, -beta, -alpha, False)
            value = -value
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, value)
            if alpha >= beta:
                break

        flag = -1 if best_value <= original_alpha else (1 if best_value >= original_beta else 0)
        self.table[key] = (best_value, flag, best_move)
        return best_value, best_move


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    x = y = 0
    for r in range(ROWS):
        for c in range(COLS):
            bit = 1 << (r * COLS + c)
            if board[r][c] == "X":
                x |= bit
            elif board[r][c] == "Y":
                y |= bit

    legal = _legal(x, y)
    if not legal:
        raise ValueError("myHeuristic was called with no legal X move")

    best_move = legal & -legal
    empty_count = N - (x | y).bit_count()

    if empty_count <= 11:
        try:
            # Every placement consumes an empty cell. At most one pass can
            # occur between placements, plus a final pass to end the game.
            _, move = _Search().search(x, y, 2 * empty_count + 2, -10**9, 10**9)
            if move:
                index = move.bit_length() - 1
                return divmod(index, COLS)
        except _BudgetExceeded:
            pass
        max_depth = empty_count + 2
    else:
        max_depth = 7

    for depth in range(1, max_depth + 1):
        try:
            _, move = _Search().search(x, y, depth, -10**9, 10**9)
            if move:
                best_move = move
        except _BudgetExceeded:
            break

    index = best_move.bit_length() - 1
    return divmod(index, COLS)
