import copy

# The 10 winning lines on a 4x4 board: 4 rows, 4 columns, and the 2 main diagonals.
LINES = [
    [(0, 0), (0, 1), (0, 2), (0, 3)],
    [(1, 0), (1, 1), (1, 2), (1, 3)],
    [(2, 0), (2, 1), (2, 2), (2, 3)],
    [(3, 0), (3, 1), (3, 2), (3, 3)],
    [(0, 0), (1, 0), (2, 0), (3, 0)],
    [(0, 1), (1, 1), (2, 1), (3, 1)],
    [(0, 2), (1, 2), (2, 2), (3, 2)],
    [(0, 3), (1, 3), (2, 3), (3, 3)],
    [(0, 0), (1, 1), (2, 2), (3, 3)],
    [(0, 3), (1, 2), (2, 1), (3, 0)],
]

WIN = 1_000_000
# Static weights for lines that contain only one side's marks (1-3 marks; 4 is terminal).
LINE_WEIGHT = {1: 1, 2: 10, 3: 100}
SEARCH_PLIES = 4
FULL_SEARCH_DEPTH = 16  # larger than any possible number of remaining plies (<= 16)


def _winner(board):
    """Return 'X' or 'Y' if that player has four in a line, otherwise None."""
    for line in LINES:
        r0, c0 = line[0]
        first = board[r0][c0]
        if first and all(board[r][c] == first for r, c in line):
            return first
    return None


def _static_eval(board):
    """Static evaluation from X's perspective: open-line potential for X minus for Y."""
    score = 0
    for line in LINES:
        vals = [board[r][c] for r, c in line]
        x = vals.count('X')
        y = vals.count('Y')
        if y == 0 and x > 0:
            score += LINE_WEIGHT[x]
        elif x == 0 and y > 0:
            score -= LINE_WEIGHT[y]
    return score


def _empties(board):
    return [(r, c) for r in range(4) for c in range(4) if board[r][c] == '']


def _minimax(board, depth, x_to_move, ply, alpha, beta):
    """
    Alpha-beta minimax. X is the maximizing player, Y the minimizing player.
    ply is the number of half-moves made from the root of the search.
    """
    w = _winner(board)
    if w == 'X':
        return WIN - ply
    if w == 'Y':
        return -(WIN - ply)

    empties = _empties(board)
    if not empties:
        return 0  # draw
    if depth == 0:
        return _static_eval(board)

    if x_to_move:
        best = -float('inf')
        for r, c in empties:
            board[r][c] = 'X'
            val = _minimax(board, depth - 1, False, ply + 1, alpha, beta)
            board[r][c] = ''
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = float('inf')
        for r, c in empties:
            board[r][c] = 'Y'
            val = _minimax(board, depth - 1, True, ply + 1, alpha, beta)
            board[r][c] = ''
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose the best move for 'X' on the given board.
    Priority: win > draw > loss (with faster wins and slower losses preferred).
    """
    work = copy.deepcopy(board)
    empties = _empties(work)
    if not empties:
        raise ValueError("No empty cells available.")

    # Search depth: 4 plies if more than 8 empty cells, otherwise search to game end.
    depth = SEARCH_PLIES if len(empties) > 8 else FULL_SEARCH_DEPTH

    best_move = empties[0]
    best_val = -float('inf')
    alpha = -float('inf')
    beta = float('inf')

    for r, c in empties:
        work[r][c] = 'X'
        # After X's move, it is Y's turn (minimizing).
        val = _minimax(work, depth - 1, False, 1, alpha, beta)
        work[r][c] = ''
        if val > best_val:
            best_val = val
            best_move = (r, c)
        if best_val > alpha:
            alpha = best_val

    return best_move
