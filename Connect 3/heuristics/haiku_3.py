import copy

ROWS = 5
COLS = 5
MAX_DEPTH = 8
NODE_BUDGET = 150_000

WIN_SCORE = 1_000_000   # terminal win for X (adjusted by ply so faster wins are preferred)
DRAW_SCORE = 0
# Static evaluation stays far below WIN_SCORE so terminal results always dominate.

# Precompute all 3-cell windows (horizontal, vertical, diagonal, anti-diagonal)
def _build_windows():
    wins = []
    for r in range(ROWS):                       # horizontal
        for c in range(COLS - 2):
            wins.append([(r, c + k) for k in range(3)])
    for c in range(COLS):                       # vertical
        for r in range(ROWS - 2):
            wins.append([(r + k, c) for k in range(3)])
    for r in range(ROWS - 2):                   # diagonal (down-right)
        for c in range(COLS - 2):
            wins.append([(r + k, c + k) for k in range(3)])
    for r in range(ROWS - 2):                   # anti-diagonal (down-left)
        for c in range(2, COLS):
            wins.append([(r + k, c - k) for k in range(3)])
    return wins

WINDOWS = _build_windows()
WEIGHT = {1: 1, 2: 10}  # static value of an open window with 1 or 2 tokens


class _SearchAbort(Exception):
    pass


def _copy(board):
    return [row[:] for row in board]


def _drop(board, col, sym):
    """Return new board with sym dropped into col, or None if column is full."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == '':
            nb = _copy(board)
            nb[r][col] = sym
            return nb
    return None


def _legal_cols(board):
    return [c for c in range(COLS) if board[0][c] == '']


def _has_three(board, sym):
    for w in WINDOWS:
        if all(board[r][c] == sym for r, c in w):
            return True
    return False


def _evaluate(board):
    """Static evaluation from X's perspective (positive is good for X)."""
    score = 0
    for w in WINDOWS:
        cells = [board[r][c] for r, c in w]
        xs = cells.count('X')
        ys = cells.count('Y')
        if ys == 0 and xs > 0:
            score += WEIGHT[xs]
        elif xs == 0 and ys > 0:
            score -= WEIGHT[ys]
    # Small center preference for tie-breaking
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == 'X':
                score += 1 if c == 2 else 0
            elif board[r][c] == 'Y':
                score -= 1 if c == 2 else 0
    return score


def _column_order():
    # Center-first ordering improves alpha-beta pruning
    return [2, 1, 3, 0, 4]


_ORDER = _column_order()


def _search(board, player, depth, alpha, beta, ply, counter):
    counter[0] += 1
    if counter[0] > NODE_BUDGET:
        raise _SearchAbort()

    # Terminal checks (a win is detected as soon as it appears)
    if _has_three(board, 'X'):
        return WIN_SCORE - ply
    if _has_three(board, 'Y'):
        return -WIN_SCORE + ply

    moves = [c for c in _ORDER if board[0][c] == '']
    if not moves:
        return DRAW_SCORE  # board full -> draw

    if depth == 0:
        return _evaluate(board)

    if player == 'X':
        value = -float('inf')
        for c in moves:
            child = _drop(board, c, 'X')
            v = _search(child, 'Y', depth - 1, alpha, beta, ply + 1, counter)
            if v > value:
                value = v
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return value
    else:
        value = float('inf')
        for c in moves:
            child = _drop(board, c, 'Y')
            v = _search(child, 'X', depth - 1, alpha, beta, ply + 1, counter)
            if v < value:
                value = v
            if value < beta:
                beta = value
            if alpha >= beta:
                break
        return value


def _root_scores(board, depth, order):
    """Score each legal root move for X at the given depth.
    Raises _SearchAbort if the node budget is exhausted."""
    counter = [0]
    scores = {}
    alpha = -float('inf')
    beta = float('inf')
    for c in order:
        child = _drop(board, c, 'X')
        v = _search(child, 'Y', depth - 1, alpha, beta, 1, counter)
        scores[c] = v
        if v > alpha:
            alpha = v
    return scores


def myHeuristic(board: list[list[str]]) -> int:
    legal = _legal_cols(board)

    # 1. Immediate winning move check
    for c in legal:
        nb = _drop(board, c, 'X')
        if _has_three(nb, 'X'):
            return c

    # 2. Iterative deepening with a per-depth node budget
    best_col = legal[0]
    order = [c for c in _ORDER if c in legal]

    for depth in range(1, MAX_DEPTH + 1):
        try:
            scores = _root_scores(board, depth, order)
        except _SearchAbort:
            break  # keep the result from the last completed depth

        best_score = max(scores.values())
        # Ties resolved by the center-first move order
        for c in order:
            if scores[c] == best_score:
                best_col = c
                break
        # Reorder root moves: best first for better pruning at the next depth
        order = sorted(order, key=lambda c: -scores[c])

        # Once a forced win is found, no deeper search is needed
        if best_score >= WIN_SCORE - MAX_DEPTH:
            break

    return best_col
