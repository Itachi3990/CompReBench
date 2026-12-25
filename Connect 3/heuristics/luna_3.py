def myHeuristic(board: list[list[str]]) -> int:
    """Choose an X move with depth-limited minimax and alpha-beta pruning."""
    ROWS = COLS = 5
    MAX_DEPTH = 8
    NODE_BUDGET = 150_000
    WIN_SCORE = 1_000_000

    def landing_row(state, col):
        for row in range(ROWS - 1, -1, -1):
            if state[row][col] == "":
                return row
        return None

    def play(state, col, token):
        row = landing_row(state, col)
        if row is None:
            return None
        child = [r[:] for r in state]
        child[row][col] = token
        return child

    def has_win(state, token):
        for r in range(ROWS):
            for c in range(COLS):
                if state[r][c] != token:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    rr, cc = r + 2 * dr, c + 2 * dc
                    if (0 <= rr < ROWS and 0 <= cc < COLS
                            and state[r + dr][c + dc] == token
                            and state[rr][cc] == token):
                        return True
        return False

    def legal_moves(state):
        return [c for c in range(COLS) if landing_row(state, c) is not None]

    def evaluate(state):
        # Score unblocked length-three windows, with extra value for two-in-a-row.
        score = 0
        for r in range(ROWS):
            for c in range(COLS):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    cells = []
                    for k in range(3):
                        rr, cc = r + k * dr, c + k * dc
                        if not (0 <= rr < ROWS and 0 <= cc < COLS):
                            break
                        cells.append(state[rr][cc])
                    if len(cells) != 3:
                        continue
                    xs, ys = cells.count("X"), cells.count("Y")
                    if xs and ys:
                        continue
                    if xs:
                        score += (1, 8, 90)[xs - 1]
                    elif ys:
                        score -= (1, 8, 90)[ys - 1]

        # Mild center preference helps create more useful lines.
        for r in range(ROWS):
            for c in range(COLS):
                if state[r][c] == "X":
                    score += 2 - abs(2 - c)
                elif state[r][c] == "Y":
                    score -= 2 - abs(2 - c)
        return score

    def ordered_moves(state, token):
        moves = legal_moves(state)
        # Try immediate wins first, then central columns.
        wins = []
        others = []
        for col in moves:
            child = play(state, col, token)
            if has_win(child, token):
                wins.append(col)
            else:
                others.append(col)
        others.sort(key=lambda c: (abs(c - 2), c))
        return wins + others

    def search(state, depth, alpha, beta, token, ply, budget):
        budget[0] += 1
        if budget[0] > NODE_BUDGET:
            raise RuntimeError("node budget")

        if has_win(state, "X"):
            return WIN_SCORE - ply
        if has_win(state, "Y"):
            return -WIN_SCORE + ply

        moves = legal_moves(state)
        if not moves:
            return 0

        # Check immediate wins before the static depth cutoff.
        for col in moves:
            child = play(state, col, token)
            if has_win(child, token):
                return (WIN_SCORE - (ply + 1)) if token == "X" else (-WIN_SCORE + (ply + 1))

        if depth == 0:
            return evaluate(state)

        if token == "X":
            value = -WIN_SCORE
            for col in ordered_moves(state, token):
                value = max(value, search(play(state, col, token), depth - 1,
                                          alpha, beta, "Y", ply + 1, budget))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:
            value = WIN_SCORE
            for col in ordered_moves(state, token):
                value = min(value, search(play(state, col, token), depth - 1,
                                          alpha, beta, "X", ply + 1, budget))
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

    moves = legal_moves(board)
    # The contract guarantees a legal move.
    best_move = min(moves, key=lambda c: (abs(c - 2), c))
    preferred = best_move

    for depth in range(1, MAX_DEPTH + 1):
        budget = [0]
        iteration_best = None
        iteration_value = -WIN_SCORE

        try:
            for col in ordered_moves(board, "X"):
                child = play(board, col, "X")
                value = search(child, depth - 1, -WIN_SCORE, WIN_SCORE,
                               "Y", 1, budget)
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = col
            if iteration_best is not None:
                best_move = iteration_best
                preferred = best_move
        except RuntimeError:
            # Keep the result from the last fully completed iteration.
            break

    return best_move
