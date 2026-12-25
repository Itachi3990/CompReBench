# Depth-limited play cannot guarantee avoiding a loss against every opponent.
# Completed searches prioritize wins over draws and draws over losses.

ROWS, COLS = 5, 6
DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
CORNERS = (0, COLS - 1, (ROWS - 1) * COLS, ROWS * COLS - 1)
NODE_BUDGET = 8000
WIN_SCORE = 100000


def _legal_moves(board, player):
    opponent = "Y" if player == "X" else "X"
    moves = []

    for pos, cell in enumerate(board):
        if cell != "":
            continue

        row, col = divmod(pos, COLS)
        flips = []

        for dr, dc in DIRECTIONS:
            r, c = row + dr, col + dc
            line = []

            while 0 <= r < ROWS and 0 <= c < COLS:
                square = board[r * COLS + c]
                if square == opponent:
                    line.append(r * COLS + c)
                    r += dr
                    c += dc
                else:
                    if square == player and line:
                        flips.extend(line)
                    break

        if flips:
            moves.append((pos, tuple(flips)))

    return moves


def _play(board, player, move):
    pos, flips = move
    result = list(board)
    result[pos] = player
    for square in flips:
        result[square] = player
    return tuple(result)


def _terminal_score(board):
    difference = board.count("X") - board.count("Y")
    if difference > 0:
        return WIN_SCORE + difference
    if difference < 0:
        return -WIN_SCORE + difference
    return 0


def _evaluate(board, x_moves=None, y_moves=None):
    if x_moves is None:
        x_moves = _legal_moves(board, "X")
    if y_moves is None:
        y_moves = _legal_moves(board, "Y")
    if not x_moves and not y_moves:
        return _terminal_score(board)

    empty = board.count("")
    score = 8 * (len(x_moves) - len(y_moves))

    for corner in CORNERS:
        if board[corner] == "X":
            score += 80
        elif board[corner] == "Y":
            score -= 80
        else:
            # Occupying a square next to an empty corner can give it away.
            cr, cc = divmod(corner, COLS)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    r, c = cr + dr, cc + dc
                    if 0 <= r < ROWS and 0 <= c < COLS:
                        cell = board[r * COLS + c]
                        if cell == "X":
                            score -= 18
                        elif cell == "Y":
                            score += 18

    frontier_x = frontier_y = 0
    for pos, cell in enumerate(board):
        if not cell:
            continue
        row, col = divmod(pos, COLS)
        for dr, dc in DIRECTIONS:
            r, c = row + dr, col + dc
            if 0 <= r < ROWS and 0 <= c < COLS and board[r * COLS + c] == "":
                if cell == "X":
                    frontier_x += 1
                else:
                    frontier_y += 1
                break

    score += 3 * (frontier_y - frontier_x)
    # Material becomes more important as the game approaches its end.
    score += (1 if empty > 12 else 4) * (board.count("X") - board.count("Y"))
    return score


def _ordered_moves(board, moves):
    def priority(move):
        pos, flips = move
        row, col = divmod(pos, COLS)
        corner = pos in CORNERS
        edge = row in (0, ROWS - 1) or col in (0, COLS - 1)
        return (corner, edge, len(flips))

    return sorted(moves, key=priority, reverse=True)


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    position = tuple(cell for row in board for cell in row)
    root_moves = _ordered_moves(position, _legal_moves(position, "X"))
    if not root_moves:
        raise ValueError("myHeuristic was called when X has no legal move")

    best_move = root_moves[0]
    empties = position.count("")
    depth_limit = empties + 2 if empties <= 5 else 5

    for depth in range(1, depth_limit + 1):
        nodes = 0

        def search(state, player, remaining, alpha, beta):
            nonlocal nodes
            if nodes >= NODE_BUDGET:
                raise _BudgetExceeded
            nodes += 1

            moves = _legal_moves(state, player)
            opponent = "Y" if player == "X" else "X"

            if not moves:
                opponent_moves = _legal_moves(state, opponent)
                if not opponent_moves:
                    return _terminal_score(state)
                if remaining == 0:
                    if player == "X":
                        return _evaluate(state, moves, opponent_moves)
                    return _evaluate(state, opponent_moves, moves)
                return search(state, opponent, remaining - 1, alpha, beta)

            if remaining == 0:
                if player == "X":
                    return _evaluate(state, x_moves=moves)
                return _evaluate(state, y_moves=moves)

            if player == "X":
                value = -float("inf")
                for move in _ordered_moves(state, moves):
                    value = max(
                        value,
                        search(_play(state, player, move), opponent,
                               remaining - 1, alpha, beta),
                    )
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        break
                return value

            value = float("inf")
            for move in _ordered_moves(state, moves):
                value = min(
                    value,
                    search(_play(state, player, move), opponent,
                           remaining - 1, alpha, beta),
                )
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

        try:
            # Count the root as a visited node.
            nodes = 1
            iteration_best = None
            iteration_score = -float("inf")
            alpha, beta = -float("inf"), float("inf")

            ordered_root = [best_move] + [m for m in root_moves if m != best_move]
            for move in ordered_root:
                score = search(_play(position, "X", move), "Y",
                               depth - 1, alpha, beta)
                if score > iteration_score:
                    iteration_score = score
                    iteration_best = move
                alpha = max(alpha, iteration_score)

            best_move = iteration_best
        except _BudgetExceeded:
            # Discard incomplete iterations to avoid biased root comparisons.
            break

    return divmod(best_move[0], COLS)
