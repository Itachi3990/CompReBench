from math import inf

SIZE = 5
MAX_DEPTH = 8
NODE_BUDGET = 150_000
WIN = 1_000_000

# Each three-cell window that can make a winning line.
WINDOWS = []
for r in range(SIZE):
    for c in range(SIZE):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            end_r, end_c = r + 2 * dr, c + 2 * dc
            if 0 <= end_r < SIZE and 0 <= end_c < SIZE:
                WINDOWS.append(tuple((r + i * dr, c + i * dc)
                                     for i in range(3)))


def myHeuristic(board: list[list[str]]) -> int:
    """Choose a legal column for X using budgeted iterative deepening."""
    grid = [row[:] for row in board]

    def landing_row(col):
        for row in range(SIZE - 1, -1, -1):
            if grid[row][col] == "":
                return row
        return -1

    def wins_at(row, col, symbol):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for direction in (-1, 1):
                r, c = row + direction * dr, col + direction * dc
                while (0 <= r < SIZE and 0 <= c < SIZE
                       and grid[r][c] == symbol):
                    count += 1
                    r += direction * dr
                    c += direction * dc
            if count >= 3:
                return True
        return False

    def winning_columns(symbol, moves):
        result = []
        for col, row in moves:
            grid[row][col] = symbol
            if wins_at(row, col, symbol):
                result.append(col)
            grid[row][col] = ""
        return result

    def evaluate(symbol):
        """Bounded, nonterminal positional score from symbol's perspective."""
        other = "Y" if symbol == "X" else "X"
        score = 0
        weights = (0, 2, 16, 0)
        for window in WINDOWS:
            own = sum(grid[r][c] == symbol for r, c in window)
            opp = sum(grid[r][c] == other for r, c in window)
            if not opp:
                score += weights[own]
            elif not own:
                score -= weights[opp]

        for r in range(SIZE):
            for c in range(SIZE):
                if grid[r][c] == symbol:
                    score += 2 - abs(2 - c)
                elif grid[r][c] == other:
                    score -= 2 - abs(2 - c)
        return score

    class BudgetExceeded(Exception):
        pass

    initial_moves = [(c, landing_row(c)) for c in range(SIZE)]
    initial_moves = [(c, r) for c, r in initial_moves if r >= 0]

    # Always keep a legal answer, even if an iteration cannot finish.
    initial_moves.sort(key=lambda move: abs(2 - move[0]))
    best_col = initial_moves[0][0]

    for depth_limit in range(1, MAX_DEPTH + 1):
        nodes = 0
        table = {}

        def search(depth, alpha, beta, symbol, ply):
            nonlocal nodes
            if nodes >= NODE_BUDGET:
                raise BudgetExceeded
            nodes += 1

            moves = [(c, landing_row(c)) for c in range(SIZE)]
            moves = [(c, r) for c, r in moves if r >= 0]
            if not moves:
                return 0, None

            # Check immediate wins even when depth is zero.
            wins = winning_columns(symbol, moves)
            if wins:
                return WIN - (ply + 1), wins[0]

            if depth == 0:
                return evaluate(symbol), None

            key = (tuple(tuple(row) for row in grid), symbol, depth)
            original_alpha, original_beta = alpha, beta
            entry = table.get(key)
            if entry is not None:
                value, flag, saved_move = entry
                if flag == "exact":
                    return value, saved_move
                if flag == "lower":
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value, saved_move

            opponent = "Y" if symbol == "X" else "X"
            threats = set(winning_columns(opponent, moves))
            preferred = entry[2] if entry is not None else None
            moves.sort(key=lambda move: (
                move[0] != preferred,
                move[0] not in threats,
                abs(2 - move[0])
            ))

            best_value = -inf
            best_move = moves[0][0]
            for col, row in moves:
                grid[row][col] = symbol
                try:
                    child_value, _ = search(
                        depth - 1, -beta, -alpha, opponent, ply + 1
                    )
                    value = -child_value
                finally:
                    grid[row][col] = ""

                if value > best_value:
                    best_value, best_move = value, col
                alpha = max(alpha, best_value)
                if alpha >= beta:
                    break

            if best_value <= original_alpha:
                flag = "upper"
            elif best_value >= original_beta:
                flag = "lower"
            else:
                flag = "exact"
            table[key] = (best_value, flag, best_move)
            return best_value, best_move

        try:
            value, move = search(depth_limit, -inf, inf, "X", 0)
        except BudgetExceeded:
            break

        if move is not None:
            best_col = move
        # A proven forced win cannot be improved by searching deeper.
        if value >= WIN - depth_limit:
            break

    return best_col
