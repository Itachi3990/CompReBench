import copy

WIN_SCORE = 1_000_000
INF = float('inf')

# All 4-cell lines on a 4x4 board: 4 rows, 4 columns, 2 main diagonals
LINES = []
for r in range(4):
    LINES.append([(r, c) for c in range(4)])
for c in range(4):
    LINES.append([(r, c) for r in range(4)])
LINES.append([(i, i) for i in range(4)])
LINES.append([(i, 3 - i) for i in range(4)])

# Static evaluation weights by number of own marks in an otherwise open line
LINE_WEIGHTS = {1: 1, 2: 10, 3: 100}


def _winner(board):
    """Return 'X' or 'Y' if that player has four in a line, else None."""
    for line in LINES:
        vals = [board[r][c] for r, c in line]
        if vals[0] != '' and all(v == vals[0] for v in vals):
            return vals[0]
    return None


def _empty_cells(board):
    return [(r, c) for r in range(4) for c in range(4) if board[r][c] == '']


def _evaluate(board):
    """Static evaluation from X's perspective (used at non-terminal leaves)."""
    score = 0
    for line in LINES:
        vals = [board[r][c] for r, c in line]
        x_count = vals.count('X')
        y_count = vals.count('Y')
        if x_count and y_count:
            continue  # blocked line, no value for either side
        if x_count:
            score += LINE_WEIGHTS.get(x_count, 0)
        elif y_count:
            score -= LINE_WEIGHTS.get(y_count, 0)
    return score


def _search(board, ply, depth_limit, alpha, beta, x_to_move):
    """
    Minimax with alpha-beta pruning.
    ply: number of half-moves made from the root of the search.
    depth_limit: maximum number of plies to look ahead.
    Returns a score from X's perspective.
    """
    w = _winner(board)
    if w == 'X':
        return WIN_SCORE - ply      # prefer faster wins
    if w == 'Y':
        return -WIN_SCORE + ply     # prefer slower losses
    empties = _empty_cells(board)
    if not empties:
        return 0                    # draw
    if ply >= depth_limit:
        return _evaluate(board)

    if x_to_move:
        value = -INF
        for r, c in empties:
            board[r][c] = 'X'
            value = max(value, _search(board, ply + 1, depth_limit, alpha, beta, False))
            board[r][c] = ''
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:
        value = INF
        for r, c in empties:
            board[r][c] = 'Y'
            value = min(value, _search(board, ply + 1, depth_limit, alpha, beta, True))
            board[r][c] = ''
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # Work on a private copy so the caller's board is never modified
    work = copy.deepcopy(board)
    empties = _empty_cells(work)

    if not empties:
        raise ValueError("No empty cell available")

    # Search limit: 4 plies if more than 8 empty cells, otherwise to game end
    if len(empties) > 8:
        depth_limit = 4
    else:
        depth_limit = len(empties)  # full search to the end of the game

    best_move = empties[0]
    best_value = -INF
    alpha, beta = -INF, INF

    # It is always X's turn when this function is called
    for r, c in empties:
        work[r][c] = 'X'
        value = _search(work, 1, depth_limit, alpha, beta, False)
        work[r][c] = ''
        if value > best_value:
            best_value = value
            best_move = (r, c)
        alpha = max(alpha, value)

    return best_move
