ROWS, COLS = 6, 7
MAX_DEPTH = 6
NODE_BUDGET = 150_000
COL_ORDER = [3, 2, 4, 1, 5, 0, 6]  # centre-first move ordering
WIN_SCORE = 1_000_000
INF = float('inf')


class _BudgetExceeded(Exception):
    pass


def _drop_row(board, col):
    """Return the row a token would settle in for this column, or -1 if full."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == '':
            return r
    return -1


def _is_win_at(board, r, c, sym):
    """Check whether the token at (r, c) completes four in a row for sym."""
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == sym:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= 4:
            return True
    return False


_WEIGHTS = {1: 1, 2: 10, 3: 100}


def _evaluate(board):
    """Static evaluation for non-terminal leaves (always strictly within win/loss range)."""
    score = 0
    # Enumerate every length-4 window in all four directions.
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er, ec = r + 3 * dr, c + 3 * dc
                if not (0 <= er < ROWS and 0 <= ec < COLS):
                    continue
                x = y = 0
                for k in range(4):
                    cell = board[r + k * dr][c + k * dc]
                    if cell == 'X':
                        x += 1
                    elif cell == 'Y':
                        y += 1
                if x and not y:
                    score += _WEIGHTS.get(x, 0)
                elif y and not x:
                    # Opponent threats weighted slightly higher: defence first.
                    score -= _WEIGHTS.get(y, 0) * 1.2
    return int(score)


def _apply_and_value(board, col, sym, x_next, depth_after, ply_after, alpha, beta, st):
    """
    Place sym in col, evaluate the resulting position, undo the move.
    Returns the value of the position from X's point of view.
    """
    r = _drop_row(board, col)
    board[r][col] = sym
    try:
        if _is_win_at(board, r, col, sym):
            val = WIN_SCORE - ply_after if sym == 'X' else -(WIN_SCORE - ply_after)
        elif depth_after == 0:
            val = _evaluate(board)
        else:
            val = _search(board, depth_after, alpha, beta, x_next, ply_after, st)
    finally:
        board[r][col] = ''
    return val


def _search(board, depth, alpha, beta, x_to_move, ply, st):
    """Alpha-beta minimax. depth = remaining plies to search (>=1 when called)."""
    st['nodes'] += 1
    if st['nodes'] > NODE_BUDGET:
        raise _BudgetExceeded()

    legal = [c for c in COL_ORDER if board[0][c] == '']
    if not legal:
        return 0  # board full: draw

    sym = 'X' if x_to_move else 'Y'
    if x_to_move:
        best = -INF
        for c in legal:
            val = _apply_and_value(board, c, sym, False, depth - 1, ply + 1, alpha, beta, st)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = INF
        for c in legal:
            val = _apply_and_value(board, c, sym, True, depth - 1, ply + 1, alpha, beta, st)
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def _search_root(board, depth):
    """Return (best_col, best_value) for X at the given depth."""
    st = {'nodes': 0}
    legal = [c for c in COL_ORDER if board[0][c] == '']
    alpha, beta = -INF, INF
    best_col, best_val = legal[0], -INF
    for c in legal:
        val = _apply_and_value(board, c, 'X', False, depth - 1, 1, alpha, beta, st)
        if val > best_val:
            best_val, best_col = val, c
        if best_val > alpha:
            alpha = best_val
    return best_col, best_val


def myHeuristic(board: list[list[str]]) -> int:
    # Work on a private copy so the caller's board is never altered.
    b = [row[:] for row in board]
    legal = [c for c in range(COLS) if b[0][c] == '']

    if len(legal) == 1:
        return legal[0]

    # 1. Immediate win check.
    for c in legal:
        r = _drop_row(b, c)
        b[r][c] = 'X'
        won = _is_win_at(b, r, c, 'X')
        b[r][c] = ''
        if won:
            return c

    # 2. Iterative deepening, depth 1..MAX_DEPTH, each with its own node budget.
    best_col = legal[0]
    for depth in range(1, MAX_DEPTH + 1):
        try:
            work = [row[:] for row in b]  # fresh board per depth
            col, _ = _search_root(work, depth)
            best_col = col
        except _BudgetExceeded:
            break  # keep the result of the deepest fully completed depth
    return best_col
