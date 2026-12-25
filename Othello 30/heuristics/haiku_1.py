ROWS = 5
COLS = 6
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NODE_BUDGET = 8000
WIN_SCORE = 10000
INF = float('inf')


class _BudgetExceeded(Exception):
    pass


def _opp(s):
    return 'Y' if s == 'X' else 'X'


def _flips(board, r, c, me):
    """Return list of opponent cells that placing `me` at (r,c) would convert."""
    if board[r][c] != '':
        return []
    opp = _opp(me)
    out = []
    for dr, dc in DIRS:
        line = []
        rr, cc = r + dr, c + dc
        while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == opp:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == me:
            out.extend(line)
    return out


def _moves(board, me):
    """All legal moves for `me` as (row, col, flips)."""
    res = []
    for r in range(ROWS):
        for c in range(COLS):
            f = _flips(board, r, c, me)
            if f:
                res.append((r, c, f))
    return res


def _apply(board, me, r, c, flips):
    nb = [row[:] for row in board]
    nb[r][c] = me
    for rr, cc in flips:
        nb[rr][cc] = me
    return nb


def _counts(board):
    x = sum(row.count('X') for row in board)
    y = sum(row.count('Y') for row in board)
    return x, y


def _terminal_value(board, side):
    """Exact outcome from the perspective of `side` to move."""
    x, y = _counts(board)
    diff = (x - y) if side == 'X' else (y - x)
    if diff > 0:
        return WIN_SCORE + diff
    if diff < 0:
        return -WIN_SCORE + diff
    return 0


def _static_value(board, side):
    """Heuristic evaluation from the perspective of `side` to move."""
    x, y = _counts(board)
    mx = len(_moves(board, 'X'))
    my = len(_moves(board, 'Y'))
    val = (x - y) + (mx - my)
    return val if side == 'X' else -val


def _search(board, side, depth, alpha, beta, state):
    state['n'] += 1
    if state['n'] > NODE_BUDGET:
        raise _BudgetExceeded()

    mv = _moves(board, side)
    if not mv:
        # Check whether the opponent can move; if not, the game is over.
        if not _moves(board, _opp(side)):
            return _terminal_value(board, side)
        # Forced pass: counts as one ply and one node.
        if depth <= 0:
            return _static_value(board, side)
        return -_search(board, _opp(side), depth - 1, -beta, -alpha, state)

    if depth <= 0:
        return _static_value(board, side)

    best = -INF
    opp = _opp(side)
    for r, c, f in mv:
        nb = _apply(board, side, r, c, f)
        v = -_search(nb, opp, depth - 1, -beta, -alpha, state)
        if v > best:
            best = v
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    b = [row[:] for row in board]
    empties = sum(row.count('') for row in b)
    max_depth = empties + 2 if empties <= 5 else 5

    root_moves = _moves(b, 'X')
    if not root_moves:
        # Should not happen per the contract; return any empty cell as fallback.
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] == '':
                    return (r, c)
        return (0, 0)

    best_move = (root_moves[0][0], root_moves[0][1])
    ordered = list(root_moves)

    for d in range(1, max_depth + 1):
        state = {'n': 0}
        try:
            cur_best = None
            cur_val = -INF
            alpha = -INF
            for r, c, f in ordered:
                nb = _apply(b, 'X', r, c, f)
                v = -_search(nb, 'Y', d - 1, -INF, -alpha, state)
                if cur_best is None or v > cur_val:
                    cur_val = v
                    cur_best = (r, c)
                if v > alpha:
                    alpha = v
            best_move = cur_best
            # Put the best move first for better ordering at the next depth.
            ordered.sort(key=lambda m: 0 if (m[0], m[1]) == best_move else 1)
        except _BudgetExceeded:
            break

    return best_move
