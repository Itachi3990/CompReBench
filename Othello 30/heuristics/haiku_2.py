import copy

# ---------------------------------------------------------------------------
# EktaJossGame heuristic for X
# Search: negamax with alpha-beta, iterative deepening, per-depth node budget.
# ---------------------------------------------------------------------------

ROWS, COLS = 5, 6
MAX_PLY = 5
NODE_BUDGET = 8000
WIN_SCORE = 10000
INF = 10 ** 9

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Positional weights (used only by the non-terminal evaluation)
POS_W = [
    [4, -2, 2, 2, -2, 4],
    [-2, -3, -1, -1, -3, -2],
    [2, -1, 0, 0, -1, 2],
    [2, -1, 0, 0, -1, 2],
    [4, -2, 2, 2, -2, 4],
]

NODES = 0


class _SearchAbort(Exception):
    pass


def _opp(p):
    return 'Y' if p == 'X' else 'X'


def _empties(b):
    return sum(1 for r in range(ROWS) for c in range(COLS) if b[r][c] == '')


def _counts(b):
    x = y = 0
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] == 'X':
                x += 1
            elif b[r][c] == 'Y':
                y += 1
    return x, y


def _legal_moves(b, p):
    """Return list of ((r, c), flips) for player p."""
    opp = _opp(p)
    result = []
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] != '':
                continue
            flips = []
            for dr, dc in DIRS:
                line = []
                rr, cc = r + dr, c + dc
                while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == opp:
                    line.append((rr, cc))
                    rr += dr
                    cc += dc
                if line and 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == p:
                    flips.extend(line)
            if flips:
                result.append(((r, c), flips))
    return result


def _apply(b, p, move):
    (r, c), flips = move
    nb = [row[:] for row in b]
    nb[r][c] = p
    for rr, cc in flips:
        nb[rr][cc] = p
    return nb


def _terminal(b, p):
    """Game-over score from perspective of p."""
    x, y = _counts(b)
    diff = x - y
    if diff > 0:
        s = WIN_SCORE + diff
    elif diff < 0:
        s = -WIN_SCORE + diff
    else:
        s = 0
    return s if p == 'X' else -s


def _evaluate(b, p):
    """Heuristic evaluation from perspective of p (non-terminal leaves)."""
    x, y = _counts(b)
    score = 10 * (x - y)
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] == 'X':
                score += POS_W[r][c]
            elif b[r][c] == 'Y':
                score -= POS_W[r][c]
    return score if p == 'X' else -score


def _negamax(b, p, depth, alpha, beta, passed):
    global NODES
    NODES += 1
    if NODES > NODE_BUDGET:
        raise _SearchAbort()

    if _empties(b) == 0:
        return _terminal(b, p)

    if depth <= 0:
        return _evaluate(b, p)

    moves = _legal_moves(b, p)
    if not moves:
        if passed:
            return _terminal(b, p)
        # A forced pass costs one ply and one node.
        return -_negamax(b, _opp(p), depth - 1, -beta, -alpha, True)

    moves.sort(key=lambda m: len(m[1]), reverse=True)

    best = -INF
    for mv in moves:
        nb = _apply(b, p, mv)
        val = -_negamax(nb, _opp(p), depth - 1, -beta, -alpha, False)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def _root_search(board, depth):
    """Search all root moves for X at the given depth. Returns best move."""
    global NODES
    NODES = 0
    moves = _legal_moves(board, 'X')
    moves.sort(key=lambda m: len(m[1]), reverse=True)

    alpha = -INF
    best_move = None
    for mv in moves:
        nb = _apply(board, 'X', mv)
        val = -_negamax(nb, 'Y', depth - 1, -INF, -alpha, False)
        if best_move is None or val > alpha:
            alpha = val
            best_move = mv
    return best_move


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    b = [row[:] for row in board]  # work on a copy, never mutate input

    moves = _legal_moves(b, 'X')
    if not moves:
        # Should not happen per the contract; return something sane.
        return (0, 0)

    best_move = moves[0]  # fallback

    empties = _empties(b)
    max_depth = empties + 2 if empties <= 5 else MAX_PLY

    for depth in range(1, max_depth + 1):
        try:
            result = _root_search(b, depth)
            if result is not None:
                best_move = result
        except _SearchAbort:
            # Budget exhausted at this depth: keep the best move from the
            # last fully completed depth.
            break

    (r, c), _ = best_move
    return (r, c)
