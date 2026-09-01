DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

STATIC_WEIGHTS = [
    [ 120, -25,  12,   6,  12, -25,  120],
    [ -25, -45,  -3,  -3,  -3, -45,  -25],
    [  12,  -3,   2,   1,   2,  -3,   12],
    [   6,  -3,   1,   0,   1,  -3,    6],
    [  12,  -3,   2,   1,   2,  -3,   12],
    [ -25, -45,  -3,  -3,  -3, -45,  -25],
    [ 120, -25,  12,   6,  12, -25,  120]
]

CORNER_NEIGHBORS = [
    ((0, 0), [(0, 1), (1, 0), (1, 1)]),
    ((0, 6), [(0, 5), (1, 6), (1, 5)]),
    ((6, 0), [(5, 0), (6, 1), (5, 1)]),
    ((6, 6), [(5, 6), (6, 5), (5, 5)])
]


class BudgetExceeded(Exception):
    """Raised when search exceeds the 8,000 node budget per depth."""
    pass


def get_legal_moves(board: list[list[str]], player: str) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """Returns a list of tuples: (row, col, flips) for the given player."""
    opp = 'Y' if player == 'X' else 'X'
    moves = []

    for r in range(7):
        for c in range(7):
            if board[r][c] != '':
                continue

            all_flips = []
            for dr, dc in DIRECTIONS:
                nr, nc = r + dr, c + dc
                flips_dir = []
                while 0 <= nr < 7 and 0 <= nc < 7 and board[nr][nc] == opp:
                    flips_dir.append((nr, nc))
                    nr += dr
                    nc += dc

                if 0 <= nr < 7 and 0 <= nc < 7 and board[nr][nc] == player and flips_dir:
                    all_flips.extend(flips_dir)

            if all_flips:
                moves.append((r, c, all_flips))

    return moves


def apply_move(board: list[list[str]], r: int, c: int, flips: list[tuple[int, int]], player: str) -> list[list[str]]:
    """Applies a placement and returns a new board state."""
    new_board = [row[:] for row in board]
    new_board[r][c] = player
    for fr, fc in flips:
        new_board[fr][fc] = player
    return new_board


def terminal_utility(board: list[list[str]]) -> float:
    """Computes utility strictly prioritizing Win > Draw > Loss."""
    x_count = sum(row.count('X') for row in board)
    y_count = sum(row.count('Y') for row in board)
    diff = x_count - y_count

    if diff > 0:
        return 1_000_000.0 + diff * 1_000.0
    elif diff < 0:
        return -1_000_000.0 + diff * 1_000.0
    return 0.0


def evaluate_board(board: list[list[str]]) -> float:
    """Heuristic static evaluation for non-terminal game states."""
    x_count = 0
    y_count = 0
    pos_score = 0
    x_frontier = 0
    y_frontier = 0

    for r in range(7):
        for c in range(7):
            val = board[r][c]
            if val == 'X':
                x_count += 1
                pos_score += STATIC_WEIGHTS[r][c]
                for dr, dc in DIRECTIONS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 7 and 0 <= nc < 7 and board[nr][nc] == '':
                        x_frontier += 1
                        break
            elif val == 'Y':
                y_count += 1
                pos_score -= STATIC_WEIGHTS[r][c]
                for dr, dc in DIRECTIONS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 7 and 0 <= nc < 7 and board[nr][nc] == '':
                        y_frontier += 1
                        break

    corner_score = 0
    for (cr, cc), adj_list in CORNER_NEIGHBORS:
        c_val = board[cr][cc]
        if c_val == 'X':
            corner_score += 35
            for ar, ac in adj_list:
                if board[ar][ac] == 'X':
                    pos_score += 15
        elif c_val == 'Y':
            corner_score -= 35
            for ar, ac in adj_list:
                if board[ar][ac] == 'Y':
                    pos_score -= 15
        else:
            for ar, ac in adj_list:
                if board[ar][ac] == 'X':
                    pos_score -= 25
                elif board[ar][ac] == 'Y':
                    pos_score += 25

    x_moves = len(get_legal_moves(board, 'X'))
    y_moves = len(get_legal_moves(board, 'Y'))
    if x_moves + y_moves > 0:
        mobility_score = 100.0 * (x_moves - y_moves) / (x_moves + y_moves)
    else:
        mobility_score = 0.0

    total_discs = x_count + y_count
    parity_score = 100.0 * (x_count - y_count) / total_discs if total_discs > 0 else 0.0
    frontier_diff = -(x_frontier - y_frontier)

    if total_discs <= 24:
        return (pos_score * 1.2) + (corner_score * 20.0) + (mobility_score * 18.0) + (frontier_diff * 4.0)
    elif total_discs <= 38:
        return (pos_score * 1.0) + (corner_score * 25.0) + (mobility_score * 12.0) + (frontier_diff * 3.0) + (parity_score * 2.0)
    else:
        return (pos_score * 0.5) + (corner_score * 30.0) + (mobility_score * 5.0) + (parity_score * 25.0)


def sort_moves(moves: list, preferred_move: tuple[int, int] | None = None) -> list:
    """Sorts legal moves to optimize alpha-beta branch cutoffs."""
    def move_key(m):
        r, c, flips = m
        if preferred_move and (r, c) == preferred_move:
            return 10000
        score = STATIC_WEIGHTS[r][c] + len(flips) * 3
        if (r, c) in [(0, 0), (0, 6), (6, 0), (6, 6)]:
            score += 300
        return score

    return sorted(moves, key=move_key, reverse=True)


def alphabeta(
    board: list[list[str]],
    depth: int,
    alpha: float,
    beta: float,
    is_maximizing: bool,
    passed_prev: bool,
    budget: list[int]
) -> float:
    budget[0] += 1
    if budget[0] > 8000:
        raise BudgetExceeded()

    player = 'X' if is_maximizing else 'Y'
    moves = get_legal_moves(board, player)

    if not moves:
        if passed_prev:
            return terminal_utility(board)
        return alphabeta(board, depth, alpha, beta, not is_maximizing, True, budget)

    if depth == 0:
        return evaluate_board(board)

    ordered_moves = sort_moves(moves)

    if is_maximizing:
        val = -float('inf')
        for r, c, flips in ordered_moves:
            next_b = apply_move(board, r, c, flips, 'X')
            score = alphabeta(next_b, depth - 1, alpha, beta, False, False, budget)
            val = max(val, score)
            alpha = max(alpha, val)
            if beta <= alpha:
                break
        return val
    else:
        val = float('inf')
        for r, c, flips in ordered_moves:
            next_b = apply_move(board, r, c, flips, 'Y')
            score = alphabeta(next_b, depth - 1, alpha, beta, True, False, budget)
            val = min(val, score)
            beta = min(beta, val)
            if beta <= alpha:
                break
        return val


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Main entry point for player 'X'.
    Runs iterative deepening up to depth 5 with an 8,000 node budget per depth.
    """
    root_moves = get_legal_moves(board, 'X')
    if not root_moves:
        return (0, 0)
    if len(root_moves) == 1:
        return (root_moves[0][0], root_moves[0][1])

    best_move = (root_moves[0][0], root_moves[0][1])

    for target_depth in range(1, 6):
        budget = [0]
        try:
            current_best = None
            alpha = -float('inf')
            beta = float('inf')
            ordered_roots = sort_moves(root_moves, preferred_move=best_move)
            best_val = -float('inf')

            for r, c, flips in ordered_roots:
                budget[0] += 1
                if budget[0] > 8000:
                    raise BudgetExceeded()

                next_b = apply_move(board, r, c, flips, 'X')
                val = alphabeta(next_b, target_depth - 1, alpha, beta, False, False, budget)

                if val > best_val:
                    best_val = val
                    current_best = (r, c)
                alpha = max(alpha, best_val)

            if current_best is not None:
                best_move = current_best

        except BudgetExceeded:
            break

    return best_move