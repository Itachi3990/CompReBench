import math

ROWS, COLS = 7, 6
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
WIN = 10 ** 6
MAX_DEPTH = 7
ENDGAME_EMPTY = 11
NODE_BUDGET = 25000

CORNERS = {(0, 0), (0, 5), (6, 0), (6, 5)}
X_SQUARES = {(1, 1), (1, 4), (5, 1), (5, 4)}
C_SQUARES = {(0, 1), (1, 0), (0, 4), (1, 5), (5, 0), (6, 1), (5, 5), (6, 4)}


class _Budget(Exception):
    pass


_count = 0


def _flips(board, r, c, p):
    """Opponent tokens that placing p at (r,c) would convert."""
    if board[r][c] != '':
        return []
    opp = 'Y' if p == 'X' else 'X'
    out = []
    for dr, dc in DIRS:
        line = []
        rr, cc = r + dr, c + dc
        while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == opp:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == p:
            out.extend(line)
    return out


def _moves(board, p):
    res = {}
    for r in range(ROWS):
        for c in range(COLS):
            f = _flips(board, r, c, p)
            if f:
                res[(r, c)] = f
    return res


def _apply(board, r, c, p, flips):
    nb = [row[:] for row in board]
    nb[r][c] = p
    for rr, cc in flips:
        nb[rr][cc] = p
    return nb


def _wt(r, c):
    if (r, c) in CORNERS:
        return 100
    if (r, c) in X_SQUARES:
        return -25
    if (r, c) in C_SQUARES:
        return -8
    if r in (0, ROWS - 1) or c in (0, COLS - 1):
        return 8
    return 1


def _terminal_score(board):
    """Score from X's perspective once the game is over."""
    diff = 0
    for row in board:
        for v in row:
            if v == 'X':
                diff += 1
            elif v == 'Y':
                diff -= 1
    if diff > 0:
        return WIN + diff      # win
    if diff < 0:
        return -WIN + diff     # loss
    return 0                   # draw


def _evaluate(board):
    """Heuristic for non-terminal leaves, from X's perspective."""
    s = 0
    empties = 0
    xc = yc = 0
    for r in range(ROWS):
        for c in range(COLS):
            v = board[r][c]
            if v == 'X':
                s += _wt(r, c)
                xc += 1
            elif v == 'Y':
                s -= _wt(r, c)
                yc += 1
            else:
                empties += 1
    mob = len(_moves(board, 'X')) - len(_moves(board, 'Y'))
    s += 4 * mob
    if empties <= ENDGAME_EMPTY:
        s += 3 * (xc - yc)   # piece count matters more near the end
    return s


def _search(board, p, depth, alpha, beta, passed):
    global _count
    _count += 1
    if _count > NODE_BUDGET:
        raise _Budget()

    other = 'Y' if p == 'X' else 'X'
    moves = _moves(board, p)

    if not moves:
        if passed:                       # both players stuck consecutively
            return _terminal_score(board)
        if depth <= 0:
            return _evaluate(board)
        return _search(board, other, depth - 1, alpha, beta, True)

    if depth <= 0:
        return _evaluate(board)

    ordered = sorted(moves.items(), key=lambda kv: -_wt(*kv[0]))
    if p == 'X':
        best = -math.inf
        for (r, c), f in ordered:
            v = _search(_apply(board, r, c, p, f), other, depth - 1, alpha, beta, False)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = math.inf
        for (r, c), f in ordered:
            v = _search(_apply(board, r, c, p, f), other, depth - 1, alpha, beta, False)
            if v < best:
                best = v
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    global _count
    b = [row[:] for row in board]
    moves = _moves(b, 'X')
    if not moves:
        return (0, 0)  # contract guarantees a legal move exists; fallback only

    empties = sum(row.count('') for row in b)
    target = empties + 2 if empties <= ENDGAME_EMPTY else MAX_DEPTH

    ordered = sorted(moves.items(), key=lambda kv: -_wt(*kv[0]))
    best_move = ordered[0][0]

    for d in range(1, target + 1):
        _count = 0
        try:
            cur_best = None
            cur_score = -math.inf
            alpha = -math.inf
            for (r, c), f in ordered:
                v = _search(_apply(b, r, c, 'X', f), 'Y', d - 1, alpha, math.inf, False)
                if cur_best is None or v > cur_score:
                    cur_score = v
                    cur_best = (r, c)
                if v > alpha:
                    alpha = v
            # depth d fully completed: commit and reorder so best is searched first
            best_move = cur_best
            ordered.sort(key=lambda kv: 0 if kv[0] == best_move else 1)
        except _Budget:
            break  # keep the result from the last completed depth

    return best_move
