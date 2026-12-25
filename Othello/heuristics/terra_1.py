# EktaJossGame player for X.
#
# Uses iterative-deepening alpha-beta search with a separate 25,000-node
# budget for each iteration. At 11 or fewer empty cells, it first attempts
# an exact search under the same budget.
#
# No bounded heuristic can guarantee a win or draw against every opponent.

ROWS, COLS = 7, 6
SIZE = ROWS * COLS
FULL = (1 << SIZE) - 1
DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),            (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

RAYS = []
NEIGHBORS = []
for r in range(ROWS):
    for c in range(COLS):
        rays = []
        neighbors = 0
        for dr, dc in DIRECTIONS:
            ray = []
            rr, cc = r + dr, c + dc
            if 0 <= rr < ROWS and 0 <= cc < COLS:
                neighbors |= 1 << (rr * COLS + cc)
            while 0 <= rr < ROWS and 0 <= cc < COLS:
                ray.append(1 << (rr * COLS + cc))
                rr += dr
                cc += dc
            rays.append(tuple(ray))
        RAYS.append(tuple(rays))
        NEIGHBORS.append(neighbors)

CORNERS = (0, COLS - 1, (ROWS - 1) * COLS, SIZE - 1)
CORNER_MASK = sum(1 << i for i in CORNERS)
EDGES = 0
for r in range(ROWS):
    for c in range(COLS):
        if r in (0, ROWS - 1) or c in (0, COLS - 1):
            EDGES |= 1 << (r * COLS + c)


def _moves(own, opp):
    """Return (square, flips) pairs for all legal moves."""
    empty = FULL & ~(own | opp)
    result = []
    while empty:
        bit = empty & -empty
        empty ^= bit
        square = bit.bit_length() - 1

        # A legal placement must touch an opponent token.
        if not (NEIGHBORS[square] & opp):
            continue

        flips = 0
        for ray in RAYS[square]:
            captured = 0
            for b in ray:
                if b & opp:
                    captured |= b
                else:
                    if b & own:
                        flips |= captured
                    break
        if flips:
            result.append((square, flips))
    return result


def _adjacent_to(bits):
    result = 0
    while bits:
        bit = bits & -bits
        bits ^= bit
        result |= NEIGHBORS[bit.bit_length() - 1]
    return result


def _evaluate(own, opp, own_moves=None):
    """Static score from the perspective of the player to move."""
    empty = FULL & ~(own | opp)
    if own_moves is None:
        own_moves = _moves(own, opp)
    opp_moves = _moves(opp, own)

    mobility = len(own_moves) - len(opp_moves)
    corners = (own & CORNER_MASK).bit_count() - (opp & CORNER_MASK).bit_count()
    edges = (own & EDGES).bit_count() - (opp & EDGES).bit_count()
    discs = own.bit_count() - opp.bit_count()

    # Frontier discs are adjacent to empty cells and are often vulnerable.
    frontier = _adjacent_to(empty)
    frontier_diff = (opp & frontier).bit_count() - (own & frontier).bit_count()

    # Squares next to an unoccupied corner can give that corner away.
    danger = 0
    for corner in CORNERS:
        corner_bit = 1 << corner
        if empty & corner_bit:
            nearby = NEIGHBORS[corner]
            danger += (opp & nearby).bit_count() - (own & nearby).bit_count()

    remaining = empty.bit_count()
    disc_weight = 1 if remaining > 20 else (2 if remaining > 10 else 5)
    return (
        90 * corners
        + 12 * mobility
        + 4 * edges
        + 5 * frontier_diff
        + 18 * danger
        + disc_weight * discs
    )


def _terminal_score(own, opp):
    diff = own.bit_count() - opp.bit_count()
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

    @staticmethod
    def _ordered(moves, own, opp, preferred=None):
        empty = FULL & ~(own | opp)

        def score(move):
            square, flips = move
            bit = 1 << square
            value = 0
            if square == preferred:
                value += 100000
            if bit & CORNER_MASK:
                value += 10000
            elif bit & EDGES:
                value += 200
            for corner in CORNERS:
                if (empty & (1 << corner)) and (NEIGHBORS[corner] & bit):
                    value -= 800
            value += flips.bit_count()
            return value

        return sorted(moves, key=score, reverse=True)

    def search(self, own, opp, depth, alpha, beta, passed=False):
        self.nodes += 1
        if self.nodes > self.budget:
            raise _BudgetExceeded

        original_alpha, original_beta = alpha, beta
        key = (own, opp, passed)
        entry = self.table.get(key)
        preferred = None
        if entry is not None:
            stored_depth, value, flag, preferred = entry
            if stored_depth >= depth:
                if flag == 0:
                    return value
                if flag == 1:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value

        moves = _moves(own, opp)
        if not moves:
            if passed or (own | opp) == FULL:
                return _terminal_score(own, opp)
            # A pass consumes a ply and a visited node in the recursive call.
            if depth <= 0:
                if not _moves(opp, own):
                    return _terminal_score(own, opp)
                return _evaluate(own, opp, moves)
            return -self.search(opp, own, depth - 1, -beta, -alpha, True)

        if depth <= 0:
            return _evaluate(own, opp, moves)

        best = -1000000
        best_square = None
        for square, flips in self._ordered(moves, own, opp, preferred):
            bit = 1 << square
            new_own = own | bit | flips
            new_opp = opp & ~flips
            value = -self.search(new_opp, new_own, depth - 1, -beta, -alpha)
            if value > best:
                best = value
                best_square = square
            alpha = max(alpha, best)
            if alpha >= beta:
                break

        flag = -1 if best <= original_alpha else (1 if best >= original_beta else 0)
        self.table[key] = (depth, best, flag, best_square)
        return best

    def root(self, own, opp, depth, preferred=None):
        self.nodes += 1
        moves = self._ordered(_moves(own, opp), own, opp, preferred)
        best_square = moves[0][0]
        best_value = -1000000
        alpha, beta = -1000000, 1000000

        for square, flips in moves:
            bit = 1 << square
            value = -self.search(
                opp & ~flips, own | bit | flips,
                depth - 1, -beta, -alpha
            )
            if value > best_value:
                best_value = value
                best_square = square
            alpha = max(alpha, best_value)
        return best_square, best_value


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    x = y = 0
    for r in range(ROWS):
        for c in range(COLS):
            bit = 1 << (r * COLS + c)
            if board[r][c] == "X":
                x |= bit
            elif board[r][c] == "Y":
                y |= bit

    moves = _moves(x, y)
    if not moves:
        raise ValueError("myHeuristic was called without a legal X move")

    empty_count = SIZE - (x | y).bit_count()
    best = _Search._ordered(moves, x, y)[0][0]

    if empty_count <= 11:
        # There can be at most one pass between consecutive placements;
        # this depth therefore reaches every possible terminal position.
        try:
            best, _ = _Search().root(x, y, 2 * empty_count + 2, best)
            return divmod(best, COLS)
        except _BudgetExceeded:
            max_depth = empty_count + 2
    else:
        max_depth = 7

    for depth in range(1, max_depth + 1):
        try:
            candidate, _ = _Search().root(x, y, depth, best)
            best = candidate
        except _BudgetExceeded:
            break

    return divmod(best, COLS)
