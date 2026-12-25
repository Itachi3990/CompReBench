ROWS = 5
COLS = 5
WIN_LENGTH = 3
MAX_DEPTH = 8
NODE_BUDGET = 150_000

_WIN_SCORE = 10**9
_INF = 10**12


def _legal_moves(board):
    # Center-first ordering improves alpha-beta pruning.
    return [c for c in (2, 1, 3, 0, 4) if board[0][c] == ""]


def _drop(board, col, token):
    for row in range(ROWS - 1, -1, -1):
        if board[row][col] == "":
            board[row][col] = token
            return row
    raise ValueError("Cannot drop into a full column")


def _has_win(board, token):
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] != token:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r = r + (WIN_LENGTH - 1) * dr
                end_c = c + (WIN_LENGTH - 1) * dc
                if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                    continue
                if all(board[r + i * dr][c + i * dc] == token
                       for i in range(WIN_LENGTH)):
                    return True
    return False


def _static_score(board):
    """Non-terminal positional estimate; positive favors X."""
    score = 0
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))

    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in directions:
                end_r = r + 2 * dr
                end_c = c + 2 * dc
                if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                    continue

                cells = [board[r + i * dr][c + i * dc] for i in range(3)]
                xs, ys = cells.count("X"), cells.count("Y")
                if xs and ys:
                    continue
                if xs:
                    score += (0, 8, 90)[xs]
                elif ys:
                    score -= (0, 10, 110)[ys]

    # Prefer central columns when otherwise equivalent.
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == "X":
                score += 2 - abs(2 - c)
            elif board[r][c] == "Y":
                score -= 2 - abs(2 - c)

    return score


def myHeuristic(board: list[list[str]]) -> int:
    """Choose a legal column using depth-limited minimax and alpha-beta."""
    board = [row[:] for row in board]
    legal = _legal_moves(board)
    if not legal:
        return 0  # Contract says this cannot occur.

    # Immediate wins take priority, including at the root.
    for col in legal:
        r = _drop(board, col, "X")
        won = _has_win(board, "X")
        board[r][col] = ""
        if won:
            return col

    def has_immediate_win(position, token):
        for col in _legal_moves(position):
            r = _drop(position, col, token)
            won = _has_win(position, token)
            position[r][col] = ""
            if won:
                return True
        return False

    def search(position, depth, maximizing, alpha, beta, budget):
        budget[0] += 1
        if _has_win(position, "X"):
            return _WIN_SCORE + depth
        if _has_win(position, "Y"):
            return -_WIN_SCORE - depth

        moves = _legal_moves(position)
        if not moves:
            return 0

        # Check immediate wins before applying the depth-zero evaluation.
        token = "X" if maximizing else "Y"
        if has_immediate_win(position, token):
            return (_WIN_SCORE + depth if maximizing
                    else -_WIN_SCORE - depth)

        if depth == 0 or budget[0] >= NODE_BUDGET:
            return _static_score(position)

        if maximizing:
            value = -_INF
            for col in moves:
                r = _drop(position, col, "X")
                value = max(value, search(position, depth - 1, False,
                                          alpha, beta, budget))
                position[r][col] = ""
                alpha = max(alpha, value)
                if alpha >= beta or budget[0] >= NODE_BUDGET:
                    break
            return value

        value = _INF
        for col in moves:
            r = _drop(position, col, "Y")
            value = min(value, search(position, depth - 1, True,
                                      alpha, beta, budget))
            position[r][col] = ""
            beta = min(beta, value)
            if alpha >= beta or budget[0] >= NODE_BUDGET:
                break
        return value

    best_col = legal[0]
    # Retain the best move from the deepest fully completed iteration.
    for depth in range(1, MAX_DEPTH + 1):
        budget = [0]
        iteration_best = None
        iteration_value = -_INF
        completed = True

        for col in legal:
            r = _drop(board, col, "X")
            value = search(board, depth - 1, False, -_INF, _INF, budget)
            board[r][col] = ""

            if value > iteration_value:
                iteration_value = value
                iteration_best = col

            if budget[0] >= NODE_BUDGET:
                completed = False
                break

        if iteration_best is not None:
            best_col = iteration_best
        if not completed or budget[0] >= NODE_BUDGET:
            break

    return best_col
