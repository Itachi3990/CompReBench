ROWS = 6
COLS = 7
MAX_DEPTH = 6
NODE_BUDGET = 150_000
WIN = 1_000_000

# Center-first ordering improves alpha-beta pruning.
COLUMN_ORDER = (3, 2, 4, 1, 5, 0, 6)


def _landing_row(board, col):
    for row in range(ROWS - 1, -1, -1):
        if board[row][col] == '':
            return row
    return None


def _play(board, col, token):
    row = _landing_row(board, col)
    if row is None:
        return None
    board[row][col] = token
    return row


def _undo(board, row, col):
    board[row][col] = ''


def _has_four(board, token):
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] != token:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r = r + 3 * dr
                end_c = c + 3 * dc
                if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                    continue
                if all(board[r + i * dr][c + i * dc] == token for i in range(4)):
                    return True
    return False


def _legal_moves(board):
    return [c for c in COLUMN_ORDER if board[0][c] == '']


def _static_score(board):
    """Positive scores favor X; negative scores favor Y."""
    score = 0

    # Prefer control of the center.
    for r in range(ROWS):
        if board[r][3] == 'X':
            score += 6
        elif board[r][3] == 'Y':
            score -= 6

    # Score unblocked groups of four. Larger groups are more valuable.
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r = r + 3 * dr
                end_c = c + 3 * dc
                if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                    continue

                cells = [board[r + i * dr][c + i * dc] for i in range(4)]
                xs = cells.count('X')
                ys = cells.count('Y')
                if xs and ys:
                    continue
                if xs:
                    score += (0, 2, 12, 90, 0)[xs]
                elif ys:
                    score -= (0, 2, 12, 90, 0)[ys]

    return score


def myHeuristic(board: list[list[str]]) -> int:
    # Work on our own mutable copy.
    state = [row[:] for row in board]
    legal = _legal_moves(state)
    if not legal:
        return 0  # Contract says this cannot occur.

    # Take an immediate win, if available.
    for col in legal:
        row = _play(state, col, 'X')
        won = _has_four(state, 'X')
        _undo(state, row, col)
        if won:
            return col

    # Block any immediate opponent win. If multiple threats cannot all be
    # blocked, the search below chooses the best available defense.
    opponent_wins = []
    for col in legal:
        row = _play(state, col, 'Y')
        won = _has_four(state, 'Y')
        _undo(state, row, col)
        if won:
            opponent_wins.append(col)
    if len(opponent_wins) == 1:
        return opponent_wins[0]

    class BudgetExceeded(Exception):
        pass

    def search(depth, alpha, beta, x_to_move, budget):
        budget[0] += 1
        if budget[0] > NODE_BUDGET:
            raise BudgetExceeded

        # Terminal checks precede the depth cutoff.
        if _has_four(state, 'X'):
            return WIN + depth
        if _has_four(state, 'Y'):
            return -WIN - depth

        moves = _legal_moves(state)
        if not moves:
            return 0

        if depth == 0:
            return _static_score(state)

        if x_to_move:
            best = -WIN * 2
            for col in moves:
                row = _play(state, col, 'X')
                value = search(depth - 1, alpha, beta, False, budget)
                _undo(state, row, col)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        else:
            best = WIN * 2
            for col in moves:
                row = _play(state, col, 'Y')
                value = search(depth - 1, alpha, beta, True, budget)
                _undo(state, row, col)
                best = min(best, value)
                beta = min(beta, best)
                if alpha >= beta:
                    break
            return best

    best_move = legal[0]

    # Each iteration gets a fresh node budget. Keep the deepest fully
    # completed result if a later iteration exhausts its budget.
    for depth_limit in range(1, MAX_DEPTH + 1):
        budget = [0]
        iteration_best = None
        iteration_score = -WIN * 2

        try:
            alpha, beta = -WIN * 2, WIN * 2
            for col in legal:
                row = _play(state, col, 'X')
                value = search(depth_limit - 1, alpha, beta, False, budget)
                _undo(state, row, col)

                if value > iteration_score:
                    iteration_score = value
                    iteration_best = col
                alpha = max(alpha, iteration_score)

            if iteration_best is not None:
                best_move = iteration_best
        except BudgetExceeded:
            break

    return best_move
