def myHeuristic(board: list[list[str]]) -> int:
    """Choose a legal column for X using budgeted iterative-deepening search.

    Search is limited to 8 plies and 150,000 visited nodes per depth.
    If a depth exceeds its budget, the last fully completed depth is used.
    As with any depth-limited heuristic, avoiding every loss is not guaranteed.
    """
    SIZE = 5
    MAX_DEPTH = 8
    NODE_BUDGET = 150_000
    WIN = 100_000
    ORDER = (2, 1, 3, 0, 4)

    # Work on our own copy, and precompute the landing row in each column.
    grid = [row[:] for row in board]
    heights = []
    for col in range(SIZE):
        row = SIZE - 1
        while row >= 0 and grid[row][col] != "":
            row -= 1
        heights.append(row)

    # Each length-three segment is enough to detect any longer winning line.
    segments = []
    for row in range(SIZE):
        for col in range(SIZE):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r, end_c = row + 2 * dr, col + 2 * dc
                if 0 <= end_r < SIZE and 0 <= end_c < SIZE:
                    segments.append(
                        tuple((row + i * dr, col + i * dc) for i in range(3))
                    )

    def other(player):
        return "Y" if player == "X" else "X"

    def play(col, player):
        row = heights[col]
        grid[row][col] = player
        heights[col] -= 1
        return row

    def undo(col, row):
        heights[col] = row
        grid[row][col] = ""

    def wins_at(row, col, player):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (-1, 1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < SIZE and 0 <= c < SIZE and grid[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 3:
                return True
        return False

    def winning_columns(player):
        result = []
        for col in ORDER:
            if heights[col] >= 0:
                row = play(col, player)
                if wins_at(row, col, player):
                    result.append(col)
                undo(col, row)
        return result

    def evaluate(player):
        """Static score from the perspective of the player to move."""
        opponent = other(player)
        score = 0

        # Favor open lines, especially immediately playable threats.
        for segment in segments:
            mine = theirs = 0
            empty = None
            for row, col in segment:
                cell = grid[row][col]
                if cell == player:
                    mine += 1
                elif cell == opponent:
                    theirs += 1
                else:
                    empty = (row, col)

            if mine and theirs:
                continue
            if mine == 2:
                score += 12
                if empty is not None and heights[empty[1]] == empty[0]:
                    score += 30
            elif theirs == 2:
                score -= 12
                if empty is not None and heights[empty[1]] == empty[0]:
                    score -= 30
            elif mine == 1:
                score += 1
            elif theirs == 1:
                score -= 1

        return score

    class BudgetExceeded(Exception):
        pass

    nodes = 0

    def search(depth, alpha, beta, player, ply):
        nonlocal nodes
        if nodes >= NODE_BUDGET:
            raise BudgetExceeded
        nodes += 1

        legal = [col for col in ORDER if heights[col] >= 0]
        if not legal:
            return 0

        # This check intentionally precedes the depth-zero cutoff.
        if winning_columns(player):
            return WIN - (ply + 1)

        if depth == 0:
            return evaluate(player)

        # Search blocks first, followed by the remaining center-first moves.
        opponent_wins = set(winning_columns(other(player)))
        ordered = [c for c in legal if c in opponent_wins]
        ordered += [c for c in legal if c not in opponent_wins]

        best = -WIN * 2
        for col in ordered:
            row = play(col, player)
            try:
                value = -search(depth - 1, -beta, -alpha, other(player), ply + 1)
            finally:
                undo(col, row)

            if value > best:
                best = value
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return best

    legal = [col for col in ORDER if heights[col] >= 0]

    # Immediate wins have priority regardless of the search budget.
    wins = winning_columns("X")
    if wins:
        return wins[0]

    best_move = legal[0]
    for depth in range(1, MAX_DEPTH + 1):
        nodes = 1  # Count the root as a visited node.
        alpha, beta = -WIN * 2, WIN * 2
        iteration_move = best_move
        iteration_score = -WIN * 2

        # Principal variation first, then immediate blocks, then other moves.
        threats = set(winning_columns("Y"))
        ordered = [best_move]
        ordered += [c for c in legal if c != best_move and c in threats]
        ordered += [c for c in legal if c != best_move and c not in threats]

        try:
            for col in ordered:
                row = play(col, "X")
                try:
                    score = -search(depth - 1, -beta, -alpha, "Y", 1)
                finally:
                    undo(col, row)

                if score > iteration_score:
                    iteration_score = score
                    iteration_move = col
                if score > alpha:
                    alpha = score
        except BudgetExceeded:
            break

        best_move = iteration_move

        # A proven win or loss within this horizon cannot be improved by
        # searching further for a different game-theoretic outcome.
        if abs(iteration_score) >= WIN - (MAX_DEPTH + 1):
            break

    return best_move
