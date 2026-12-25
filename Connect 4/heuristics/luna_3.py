ROWS = 6
COLS = 7
MAX_DEPTH = 6
NODE_BUDGET = 150_000
WIN = 1_000_000

# Four-in-a-row directions.
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
CENTER_ORDER = (3, 2, 4, 1, 5, 0, 6)


def _valid_board(board):
    return (
        isinstance(board, (list, tuple))
        and len(board) == ROWS
        and all(
            isinstance(row, (list, tuple))
            and len(row) == COLS
            and all(cell in ("", "X", "Y") for cell in row)
            for row in board
        )
    )


def _landing_row(board, col):
    for row in range(ROWS - 1, -1, -1):
        if board[row][col] == "":
            return row
    return None


def _play(board, col, token, row=None):
    """Apply a move to a board copy; return the landing row or None."""
    if row is None:
        row = _landing_row(board, col)
    if row is None:
        return None
    board[row][col] = token
    return row


def _has_four(board, token):
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] != token:
                continue
            for dr, dc in DIRECTIONS:
                end_r = r + 3 * dr
                end_c = c + 3 * dc
                if not (0 <= end_r < ROWS and 0 <= end_c < COLS):
                    continue
                if all(board[r + i * dr][c + i * dc] == token for i in range(4)):
                    return True
    return False


def _legal_moves(board):
    # Center-first ordering usually improves alpha-beta pruning.
    return [c for c in CENTER_ORDER if board[0][c] == ""]


def _windows(board):
    """Yield all four-cell segments on the board."""
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in DIRECTIONS:
                end_r = r + 3 * dr
                end_c = c + 3 * dc
                if 0 <= end_r < ROWS and 0 <= end_c < COLS:
                    yield tuple(board[r + i * dr][c + i * dc] for i in range(4))


def _static_score(board):
    """Position score from X's perspective; terminal positions are handled separately."""
    score = 0

    # Prefer the center column, which participates in more possible lines.
    score += 6 * sum(board[r][3] == "X" for r in range(ROWS))
    score -= 6 * sum(board[r][3] == "Y" for r in range(ROWS))

    for window in _windows(board):
        xs = window.count("X")
        ys = window.count("Y")
        empties = window.count("")

        # A line containing both players cannot become a four.
        if xs and ys:
            continue

        if xs:
            score += (0, 2, 12, 90, 0)[xs]
            if xs == 3 and empties == 1:
                score += 70
        elif ys:
            score -= (0, 2, 14, 110, 0)[ys]
            if ys == 3 and empties == 1:
                score -= 90

    return score


def myHeuristic(board: list[list[str]]) -> int:
    """Choose a legal column, preferring a win, then a draw, then avoiding defeat."""
    if not _valid_board(board):
        raise ValueError("board must be a 6x7 list containing only '', 'X', or 'Y'")

    legal = _legal_moves(board)
    if not legal:
        raise ValueError("myHeuristic requires at least one non-full column")

    # Work only on copies: the caller's board is left unchanged.
    root = [list(row) for row in board]

    # Immediate win takes priority over every other consideration.
    for col in legal:
        child = [row[:] for row in root]
        _play(child, col, "X")
        if _has_four(child, "X"):
            return col

    # If the opponent has an immediate win next turn, only moves that block
    # every such win can avoid an immediate loss.
    safe_moves = []
    for col in legal:
        child = [row[:] for row in root]
        _play(child, col, "X")
        opponent_can_win = False
        for reply in _legal_moves(child):
            reply_board = [row[:] for row in child]
            _play(reply_board, reply, "Y")
            if _has_four(reply_board, "Y"):
                opponent_can_win = True
                break
        if not opponent_can_win:
            safe_moves.append(col)

    candidates = safe_moves if safe_moves else legal
    if len(candidates) == 1:
        return candidates[0]

    nodes = 0
    table = {}

    def search(position, depth, alpha, beta, maximizing, ply):
        nonlocal nodes
        nodes += 1

        # Check wins before the depth cutoff, as required.
        if _has_four(position, "X"):
            return WIN - ply
        if _has_four(position, "Y"):
            return -WIN + ply

        moves = _legal_moves(position)
        if not moves:
            return 0

        if depth == 0:
            return _static_score(position)

        key = (tuple(tuple(row) for row in position), depth, maximizing)
        cached = table.get(key)
        if cached is not None:
            return cached

        if maximizing:
            value = -WIN
            for col in moves:
                child = [row[:] for row in position]
                _play(child, col, "X")
                value = max(value, search(child, depth - 1, alpha, beta, False, ply + 1))
                alpha = max(alpha, value)
                if alpha >= beta or nodes >= NODE_BUDGET:
                    break
        else:
            value = WIN
            for col in moves:
                child = [row[:] for row in position]
                _play(child, col, "Y")
                value = min(value, search(child, depth - 1, alpha, beta, True, ply + 1))
                beta = min(beta, value)
                if alpha >= beta or nodes >= NODE_BUDGET:
                    break

        table[key] = value
        return value

    # Keep the best result from the deepest completed iteration. Each depth
    # receives its own node budget, reset as specified.
    best_move = candidates[0]
    for depth in range(1, MAX_DEPTH + 1):
        nodes = 0
        table = {}
        iteration_best = candidates[0]
        iteration_value = -WIN
        complete = True

        for col in candidates:
            child = [row[:] for row in root]
            _play(child, col, "X")
            value = search(child, depth - 1, -WIN, WIN, False, 1)

            if value > iteration_value:
                iteration_value = value
                iteration_best = col

            if nodes >= NODE_BUDGET:
                complete = False
                break

        if iteration_value > -WIN:
            best_move = iteration_best

        # An interrupted iteration is not used to replace the last completed
        # choice; the current candidate is still a legal fallback.
        if not complete:
            break

    return best_move
