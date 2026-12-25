import copy

ROWS, COLS = 6, 7
ME, OPP = 'X', 'Y'
WIN_SCORE = 1_000_000          # terminal win/loss magnitude (dominates heuristics)
MAX_DEPTH = 6                  # maximum search depth in plies
NODE_BUDGET = 150_000          # node budget per iterative-deepening depth
COL_ORDER = [3, 2, 4, 1, 5, 0, 6]   # center-first move ordering
WEIGHTS = {1: 1, 2: 10, 3: 100}     # static eval weights for open 4-windows


def _build_windows():
    """All 69 horizontal, vertical and diagonal 4-cell windows."""
    wins = []
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = []
                for k in range(4):
                    rr, cc = r + dr * k, c + dc * k
                    if 0 <= rr < ROWS and 0 <= cc < COLS:
                        cells.append((rr, cc))
                    else:
                        break
                if len(cells) == 4:
                    wins.append(cells)
    return wins


WINDOWS = _build_windows()
CELL_WINDOWS = {(r, c): [w for w in WINDOWS if (r, c) in w]
                for r in range(ROWS) for c in range(COLS)}


class _Abort(Exception):
    """Raised when the node budget for a depth is exhausted."""


def _top_row(board, col):
    """Row where a token dropped in `col` would settle, or -1 if full."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == '':
            return r
    return -1


def _wins_at(board, r, c, sym):
    """True if the token `sym` at (r, c) completes a 4-in-a-row."""
    for w in CELL_WINDOWS[(r, c)]:
        if all(board[rr][cc] == sym for rr, cc in w):
            return True
    return False


def _evaluate(board):
    """Static evaluation from X's point of view (non-terminal boards only)."""
    score = 0
    for w in WINDOWS:
        x = y = 0
        for r, c in w:
            v = board[r][c]
            if v == ME:
                x += 1
            elif v == OPP:
                y += 1
        if y == 0 and x > 0:
            score += WEIGHTS[x]
        elif x == 0 and y > 0:
            score -= WEIGHTS[y]
    # small preference for center column control
    for r in range(ROWS):
        if board[r][3] == ME:
            score += 3
        elif board[r][3] == OPP:
            score -= 3
    return score


def _alphabeta(board, depth, alpha, beta, maximizing, ply, counter):
    counter[0] += 1
    if counter[0] > NODE_BUDGET:
        raise _Abort()

    if depth == 0:
        return _evaluate(board)

    moves = [c for c in COL_ORDER if board[0][c] == '']
    if not moves:
        return 0  # board full: draw

    if maximizing:
        value = -float('inf')
        for c in moves:
            r = _top_row(board, c)
            board[r][c] = ME
            if _wins_at(board, r, c, ME):
                s = WIN_SCORE - ply
            else:
                s = _alphabeta(board, depth - 1, alpha, beta, False, ply + 1, counter)
            board[r][c] = ''
            if s > value:
                value = s
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return value
    else:
        value = float('inf')
        for c in moves:
            r = _top_row(board, c)
            board[r][c] = OPP
            if _wins_at(board, r, c, OPP):
                s = -WIN_SCORE + ply
            else:
                s = _alphabeta(board, depth - 1, alpha, beta, True, ply + 1, counter)
            board[r][c] = ''
            if s < value:
                value = s
            if value < beta:
                beta = value
            if alpha >= beta:
                break
        return value


def _search_root(board, depth, counter):
    """Root search for X. Returns (best_column, best_score)."""
    work = [row[:] for row in board]   # fresh copy so an abort leaves no residue
    best_col, best_score = None, -float('inf')
    alpha, beta = -float('inf'), float('inf')
    for c in COL_ORDER:
        if work[0][c] != '':
            continue
        r = _top_row(work, c)
        work[r][c] = ME
        if _wins_at(work, r, c, ME):
            score = WIN_SCORE - 1
        else:
            score = _alphabeta(work, depth - 1, alpha, beta, False, 2, counter)
        work[r][c] = ''
        if score > best_score:
            best_score, best_col = score, c
        if best_score > alpha:
            alpha = best_score
    return best_col, best_score


def myHeuristic(board: list[list[str]]) -> int:
    b = [row[:] for row in board]
    legal = [c for c in COL_ORDER if b[0][c] == '']
    if not legal:
        return 3  # unreachable per contract (a legal move always exists)

    # 1. Immediate win check
    for c in legal:
        r = _top_row(b, c)
        b[r][c] = ME
        won = _wins_at(b, r, c, ME)
        b[r][c] = ''
        if won:
            return c

    # 2. Iterative deepening, depth 1..6, budget reset per depth
    best_col = legal[0]
    for depth in range(1, MAX_DEPTH + 1):
        counter = [0]
        try:
            col, _score = _search_root(b, depth, counter)
        except _Abort:
            break  # keep the result of the last completed depth
        if col is not None:
            best_col = col

    return best_col


if __name__ == "__main__":
    empty = [['' for _ in range(COLS)] for _ in range(ROWS)]
    print("Chosen column on empty board:", myHeuristic(empty))
