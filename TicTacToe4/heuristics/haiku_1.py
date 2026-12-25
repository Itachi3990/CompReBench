WIN_SCORE = 1_000_000
INF = float('inf')

# All 10 winning lines on a 4x4 board: 4 rows, 4 columns, 2 main diagonals.
LINES = []
for r in range(4):
    LINES.append([(r, c) for c in range(4)])
for c in range(4):
    LINES.append([(r, c) for r in range(4)])
LINES.append([(i, i) for i in range(4)])
LINES.append([(i, 3 - i) for i in range(4)])

# Weights for static evaluation: lines with only one side's marks.
LINE_WEIGHT = {1: 1, 2: 10, 3: 100}

# Cell ordering: center cells first (helps alpha-beta and gives a sensible tie-break).
CELL_ORDER = sorted(
    [(r, c) for r in range(4) for c in range(4)],
    key=lambda rc: abs(rc[0] - 1.5) + abs(rc[1] - 1.5)
)


def _winner(board):
    """Return 'X' or 'Y' if that side has four in a line, else None."""
    for line in LINES:
        first = board[line[0][0]][line[0][1]]
        if first and all(board[r][c] == first for r, c in line):
            return first
    return None


def _static_eval(board):
    """Heuristic score from X's point of view (positive is good for X)."""
    score = 0
    for line in LINES:
        vals = [board[r][c] for r, c in line]
        x = vals.count('X')
        y = vals.count('Y')
        if y == 0 and x > 0:
            score += LINE_WEIGHT.get(x, 0)
        elif x == 0 and y > 0:
            score -= LINE_WEIGHT.get(y, 0)
    return score


def _empty_cells(board):
    return [(r, c) for r, c in CELL_ORDER if board[r][c] == '']


def _minimax(board, x_to_move, plies_left, alpha, beta, ply):
    """
    Minimax with alpha-beta pruning. Mutates board in place and restores it.
    ply is the distance from the root (used so faster wins / slower losses are preferred).
    """
    w = _winner(board)
    if w == 'X':
        return WIN_SCORE - ply
    if w == 'Y':
        return -WIN_SCORE + ply

    empties = _empty_cells(board)
    if not empties:
        return 0  # draw
    if plies_left == 0:
        return _static_eval(board)

    if x_to_move:
        best = -INF
        for r, c in empties:
            board[r][c] = 'X'
            val = _minimax(board, False, plies_left - 1, alpha, beta, ply + 1)
            board[r][c] = ''
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = INF
        for r, c in empties:
            board[r][c] = 'Y'
            val = _minimax(board, True, plies_left - 1, alpha, beta, ply + 1)
            board[r][c] = ''
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def myHeuristic(board):
    """
    Choose the next move for 'X'.
    - If more than 8 empty cells: search 4 plies ahead, static eval at leaves.
    - Otherwise: search to the end of the game.
    Priority: win > draw > loss.
    Returns (row, col).
    """
    b = [list(row) for row in board]  # work on a private copy
    empties = _empty_cells(b)

    if len(empties) > 8:
        depth = 4          # total plies from now, including X's move
    else:
        depth = len(empties)  # enough to reach the end of the game

    best_move = empties[0]
    best_score = -INF
    for r, c in empties:
        b[r][c] = 'X'
        # After X's move, depth-1 plies remain; it is Y's turn.
        score = _minimax(b, False, depth - 1, -INF, INF, 1)
        b[r][c] = ''
        if score > best_score:
            best_score = score
            best_move = (r, c)
        if best_score >= WIN_SCORE:  # immediate forced win found (fastest possible
            break                    # is already preferred by ply scoring)

    return best_move
