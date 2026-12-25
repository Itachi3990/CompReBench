ROWS = 6
COLS = 7
MAX_DEPTH = 6
NODE_BUDGET = 150_000

# Four-in-a-row windows, including horizontal, vertical, and both diagonals.
_WINDOWS = []
for r in range(ROWS):
    for c in range(COLS):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cells = [(r + i * dr, c + i * dc) for i in range(4)]
            if all(0 <= rr < ROWS and 0 <= cc < COLS for rr, cc in cells):
                _WINDOWS.append(cells)


def _landing_row(board, col):
    for row in range(ROWS - 1, -1, -1):
        if board[row][col] == "":
            return row
    return None


def _drop(board, col, token):
    row = _landing_row(board, col)
    if row is None:
        return None
    board[row][col] = token
    return row


def _undo(board, row, col):
    board[row][col] = ""


def _winner(board):
    for cells in _WINDOWS:
        token = board[cells[0][0]][cells[0][1]]
        if token and all(board[r][c] == token for r, c in cells):
            return token
    return None


def _legal_moves(board):
    # Center-first ordering improves alpha-beta pruning.
    return [c for c in (3, 2, 4, 1, 5, 0, 6) if board[0][c] == ""]


def _static_score(board):
    """Positive favors X; negative favors Y."""
    score = 0

    # Prefer central control, while keeping the evaluation symmetric.
    center_weights = (0, 1, 2, 3, 2, 1, 0)
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == "X":
                score += center_weights[c]
            elif board[r][c] == "Y":
                score -= center_weights[c]

    for cells in _WINDOWS:
        values = [board[r][c] for r, c in cells]
        x_count = values.count("X")
        y_count = values.count("Y")
        empty_count = values.count("")

        # A window containing both players cannot become a winning line.
        if x_count and y_count:
            continue
        if x_count:
            score += (0, 2, 12, 90, 0)[x_count]
        elif y_count:
            score -= (0, 2, 14, 110, 0)[y_count]

        # Slight preference for playable empty cells in promising windows.
        if empty_count and not y_count and x_count == 2:
            if any(board[0][c] == "" for _, c in cells):
                score += 1
        elif empty_count and not x_count and y_count == 2:
            if any(board[0][c] == "" for _, c in cells):
                score -= 1

    return score


def myHeuristic(board: list[list[str]]) -> int:
    """Choose an X move using iterative-deepening alpha-beta search."""
    legal = _legal_moves(board)
    if not legal:
        return 0  # The contract guarantees this will not occur.

    # Always take an immediate win.
    for col in legal:
        row = _drop(board, col, "X")
        won = _winner(board) == "X"
        _undo(board, row, col)
        if won:
            return col

    # If Y can win next turn, block it when possible.
    opponent_wins = []
    for col in legal:
        row = _drop(board, col, "Y")
        won = _winner(board) == "Y"
        _undo(board, row, col)
        if won:
            opponent_wins.append(col)
    if len(opponent_wins) == 1:
        return opponent_wins[0]
    if len(opponent_wins) > 1:
        # A single move cannot stop two distinct immediate threats.
        return opponent_wins[0]

    def search(depth, alpha, beta, maximizing, nodes):
        nodes[0] += 1
        winner = _winner(board)
        if winner == "X":
            return 1_000_000 + depth
        if winner == "Y":
            return -1_000_000 - depth

        moves = _legal_moves(board)
        if not moves:
            return 0

        # Check immediate wins before the depth-zero static evaluation.
        token = "X" if maximizing else "Y"
        for col in moves:
            row = _drop(board, col, token)
            won = _winner(board) == token
            _undo(board, row, col)
            if won:
                return (1_000_000 + depth) if token == "X" else (-1_000_000 - depth)

        if depth == 0 or nodes[0] >= NODE_BUDGET:
            return _static_score(board)

        if maximizing:
            best = -float("inf")
            for col in moves:
                row = _drop(board, col, "X")
                value = search(depth - 1, alpha, beta, False, nodes)
                _undo(board, row, col)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta or nodes[0] >= NODE_BUDGET:
                    break
            return best

        best = float("inf")
        for col in moves:
            row = _drop(board, col, "Y")
            value = search(depth - 1, alpha, beta, True, nodes)
            _undo(board, row, col)
            best = min(best, value)
            beta = min(beta, best)
            if alpha >= beta or nodes[0] >= NODE_BUDGET:
                break
        return best

    best_col = legal[0]
    # Retain the best result from the deepest fully completed iteration.
    for depth in range(1, MAX_DEPTH + 1):
        nodes = [0]
        iteration_best_col = legal[0]
        iteration_best_score = -float("inf")
        completed = True

        for col in legal:
            row = _drop(board, col, "X")
            value = search(depth - 1, -float("inf"), float("inf"), False, nodes)
            _undo(board, row, col)

            if value > iteration_best_score:
                iteration_best_score = value
                iteration_best_col = col

            if nodes[0] >= NODE_BUDGET:
                completed = False
                break

        if completed:
            best_col = iteration_best_col
        else:
            # Keep the prior completed depth's choice if this iteration ran out.
            break

    return best_col
