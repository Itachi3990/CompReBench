import copy

ROWS, COLS = 6, 7
EMPTY, X, Y = '', 'X', 'Y'

WIN_SCORE = 10 ** 9          # terminal win/loss magnitude (dominates heuristic values)
NODE_BUDGET = 150_000        # node budget per iterative-deepening depth
MAX_DEPTH = 6                # maximum search depth in plies
COL_ORDER = [3, 2, 4, 1, 5, 0, 6]   # center-first move ordering
DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]
WINDOW_WEIGHT = {1: 1, 2: 10, 3: 100}  # value of a 4-window with 1/2/3 tokens of one side


class _BudgetExceeded(Exception):
    pass


def _drop(board, col, sym):
    """Place sym in col, settling at the lowest empty row. Returns row or -1."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            board[r][col] = sym
            return r
    return -1


def _undo(board, r, col):
    board[r][col] = EMPTY


def _is_win(board, r, c, sym):
    """Check whether the token of 'sym' at (r, c) creates four in a row."""
    for dr, dc in DIRS:
        count = 1
        for s in (1, -1):
            rr, cc = r + dr * s, c + dc * s
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == sym:
                count += 1
                rr += dr * s
                cc += dc * s
        if count >= 4:
            return True
    return False


def _evaluate(board):
    """Static evaluation from X's point of view (positive is good for X)."""
    score = 0
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in DIRS:
                end_r, end_c = r + 3 * dr, c + 3 * dc
                if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                    continue
                xs = ys = 0
                for k in range(4):
                    v = board[r + k * dr][c + k * dc]
                    if v == X:
                        xs += 1
                    elif v == Y:
                        ys += 1
                if xs and not ys:
                    score += WINDOW_WEIGHT.get(xs, 0)
                elif ys and not xs:
                    score -= WINDOW_WEIGHT.get(ys, 0)
    # small bonus for center-column occupancy
    for r in range(ROWS):
        if board[r][3] == X:
            score += 3
        elif board[r][3] == Y:
            score -= 3
    return score


def _search(board, depth, alpha, beta, x_to_move, plies, ctx):
    """
    Minimax with alpha-beta.
    plies = number of plies already made from the root of the search.
    """
    ctx['nodes'] += 1
    if ctx['nodes'] > NODE_BUDGET:
        raise _BudgetExceeded()

    if depth == 0:
        return _evaluate(board)

    legal = [c for c in COL_ORDER if board[0][c] == EMPTY]
    if not legal:
        return 0  # board full -> draw

    sym = X if x_to_move else Y
    if x_to_move:
        best = -float('inf')
    else:
        best = float('inf')

    for c in legal:
        r = _drop(board, c, sym)
        if _is_win(board, r, c, sym):
            # faster wins are preferred; faster losses are postponed
            val = (WIN_SCORE - (plies + 1)) if x_to_move else -(WIN_SCORE - (plies + 1))
        else:
            val = _search(board, depth - 1, alpha, beta, not x_to_move, plies + 1, ctx)
        _undo(board, r, c)

        if x_to_move:
            if val > best:
                best = val
            if best > alpha:
                alpha = best
        else:
            if val < best:
                best = val
            if best < beta:
                beta = best
        if alpha >= beta:
            break  # alpha-beta cutoff

    return best


def _root(board, depth, ctx, first_choice=None):
    """Search all root moves for X at the given depth. Returns (col, value)."""
    legal = [c for c in COL_ORDER if board[0][c] == EMPTY]
    if first_choice in legal:
        legal.remove(first_choice)
        legal.insert(0, first_choice)

    best_col = legal[0]
    best_val = -float('inf')
    alpha, beta = -float('inf'), float('inf')

    for c in legal:
        r = _drop(board, c, X)
        if _is_win(board, r, c, X):
            val = WIN_SCORE - 1
        else:
            val = _search(board, depth - 1, alpha, beta, False, 1, ctx)
        _undo(board, r, c)

        if val > best_val:
            best_val = val
            best_col = c
        if best_val > alpha:
            alpha = best_val
    return best_col, best_val


def myHeuristic(board: list[list[str]]) -> int:
    original = copy.deepcopy(board)
    legal = [c for c in COL_ORDER if original[0][c] == EMPTY]

    # Only one legal move: take it.
    if len(legal) == 1:
        return legal[0]

    # 1) Immediate win check.
    for c in legal:
        r = _drop(original, c, X)
        win = _is_win(original, r, c, X)
        _undo(original, r, c)
        if win:
            return c

    # 2) Iterative deepening with a fresh node budget per depth.
    best_col = legal[0]
    for depth in range(1, MAX_DEPTH + 1):
        ctx = {'nodes': 0}
        work = copy.deepcopy(original)  # fresh board so aborted searches cannot corrupt state
        try:
            col, _ = _root(work, depth, ctx, first_choice=best_col)
            best_col = col
        except _BudgetExceeded:
            break  # keep result of last completed depth

    return int(best_col)


if __name__ == "__main__":
    # Simple sanity check: empty board, X should choose the center column.
    empty_board = [[EMPTY] * COLS for _ in range(ROWS)]
    print("Opening move:", myHeuristic(empty_board))

    # X has three in a row on the bottom (cols 0-2); X should play col 3 to win.
    b = [[EMPTY] * COLS for _ in range(ROWS)]
    b[5][0] = X
    b[5][1] = X
    b[5][2] = X
    b[4][0] = Y
    b[4][1] = Y
    print("Winning move (expect 3):", myHeuristic(b))
