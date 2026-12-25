import copy

ROWS = 5
COLS = 5
MAX_DEPTH = 8
NODE_BUDGET = 150000
WIN_SCORE = 100000  # terminal magnitude; static eval is kept far below this

# Precompute every 3-cell window (horizontal, vertical, both diagonals).
# Any run of 3+ contiguous tokens contains at least one such window.
_WINDOWS = []
for _r in range(ROWS):
    for _c in range(COLS):
        if _c + 2 < COLS:  # horizontal
            _WINDOWS.append([(_r, _c), (_r, _c + 1), (_r, _c + 2)])
        if _r + 2 < ROWS:  # vertical
            _WINDOWS.append([(_r, _c), (_r + 1, _c), (_r + 2, _c)])
        if _r + 2 < ROWS and _c + 2 < COLS:  # diagonal (down-right)
            _WINDOWS.append([(_r, _c), (_r + 1, _c + 1), (_r + 2, _c + 2)])
        if _r + 2 < ROWS and _c - 2 >= 0:  # anti-diagonal (down-left)
            _WINDOWS.append([(_r, _c), (_r + 1, _c - 1), (_r + 2, _c - 2)])


class _BudgetExceeded(Exception):
    pass


def _has_three(board, sym):
    for win in _WINDOWS:
        if all(board[r][c] == sym for r, c in win):
            return True
    return False


def _legal_columns(board):
    # A column is playable iff its top cell (row 0) is empty.
    cols = [c for c in range(COLS) if board[0][c] == '']
    # Center-first ordering improves alpha-beta pruning.
    cols.sort(key=lambda c: abs(c - (COLS // 2)))
    return cols


def _drop(board, col, sym):
    """Place sym in the bottom-most empty cell of col. Returns the row used."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == '':
            board[r][col] = sym
            return r
    return None


def _undo(board, row, col):
    board[row][col] = ''


def _static_eval(board):
    """Heuristic from X's perspective: reward open X lines, penalize open Y lines."""
    weights = {1: 1, 2: 8}
    score = 0
    for win in _WINDOWS:
        xs = ys = 0
        for r, c in win:
            if board[r][c] == 'X':
                xs += 1
            elif board[r][c] == 'Y':
                ys += 1
        if ys == 0 and xs > 0:
            score += weights.get(xs, 0)
        elif xs == 0 and ys > 0:
            score -= weights.get(ys, 0)
    # Small center preference
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == 'X':
                score += 1 if c == COLS // 2 else 0
            elif board[r][c] == 'Y':
                score -= 1 if c == COLS // 2 else 0
    return score


def _search(board, depth, alpha, beta, x_to_move, ply, counter):
    counter[0] += 1
    if counter[0] > NODE_BUDGET:
        raise _BudgetExceeded()

    # Terminal checks (win/loss take priority over draw; faster wins, slower losses)
    if _has_three(board, 'X'):
        return WIN_SCORE - ply
    if _has_three(board, 'Y'):
        return -(WIN_SCORE - ply)

    moves = _legal_columns(board)
    if not moves:
        return 0  # full board, no winner -> draw

    if depth == 0:
        return _static_eval(board)

    if x_to_move:
        best = -float('inf')
        for col in moves:
            row = _drop(board, col, 'X')
            val = _search(board, depth - 1, alpha, beta, False, ply + 1, counter)
            _undo(board, row, col)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = float('inf')
        for col in moves:
            row = _drop(board, col, 'Y')
            val = _search(board, depth - 1, alpha, beta, True, ply + 1, counter)
            _undo(board, row, col)
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def myHeuristic(board: list[list[str]]) -> int:
    # Work on a private copy so the caller's board is never mutated.
    b = copy.deepcopy(board)
    legal = _legal_columns(b)

    # Step 1: immediate winning move (checked before any depth-0 cutoff).
    for col in legal:
        row = _drop(b, col, 'X')
        won = _has_three(b, 'X')
        _undo(b, row, col)
        if won:
            return col

    # Step 2: iterative deepening alpha-beta with a per-depth node budget.
    chosen = legal[0]  # fallback: always a legal column
    for depth in range(1, MAX_DEPTH + 1):
        counter = [0]
        alpha, beta = -float('inf'), float('inf')
        best_col = None
        best_val = -float('inf')
        try:
            for col in legal:
                row = _drop(b, col, 'X')
                val = _search(b, depth - 1, alpha, beta, False, 1, counter)
                _undo(b, row, col)
                if best_col is None or val > best_val:
                    best_val = val
                    best_col = col
                if best_val > alpha:
                    alpha = best_val
            # Completed this depth within budget: accept its result.
            chosen = best_col
        except _BudgetExceeded:
            # Discard partial results; keep the last fully completed depth.
            break

        # A forced win was found; no need to search deeper.
        if best_val >= WIN_SCORE - MAX_DEPTH:
            break

    return chosen
