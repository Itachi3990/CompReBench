from math import inf

ROWS = COLS = 5
MAX_DEPTH = 8
NODE_BUDGET = 150_000

def myHeuristic(board: list[list[str]]) -> int:
    """Choose an X move using iterative-deepening alpha-beta search."""
    grid = [row[:] for row in board]

    def legal_moves(b):
        return [c for c in range(COLS) if b[0][c] == ""]

    def drop(b, col, token):
        for r in range(ROWS - 1, -1, -1):
            if b[r][col] == "":
                b[r][col] = token
                return r
        raise ValueError("Cannot drop into a full column")

    def has_three(b, token):
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] != token:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    r2, c2 = r + 2 * dr, c + 2 * dc
                    if (0 <= r2 < ROWS and 0 <= c2 < COLS
                            and all(b[r + i * dr][c + i * dc] == token
                                    for i in range(3))):
                        return True
        return False

    def evaluate(b):
        # Non-terminal positional score: favor promising pairs, while
        # strongly discouraging positions that give Y useful threats.
        score = 0
        for r in range(ROWS):
            for c in range(COLS):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    cells = [(r + i * dr, c + i * dc) for i in range(3)]
                    if not all(0 <= rr < ROWS and 0 <= cc < COLS
                               for rr, cc in cells):
                        continue
                    vals = [b[rr][cc] for rr, cc in cells]
                    if "X" in vals and "Y" in vals:
                        continue
                    x_count, y_count = vals.count("X"), vals.count("Y")
                    if x_count:
                        score += (0, 2, 18, 0)[x_count]
                    elif y_count:
                        score -= (0, 3, 24, 0)[y_count]

        # Small center preference breaks otherwise equal evaluations.
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] == "X":
                    score += 2 - abs(2 - c)
                elif b[r][c] == "Y":
                    score -= 2 - abs(2 - c)
        return score

    def terminal_score(b, ply):
        if has_three(b, "X"):
            return 1_000_000 - ply
        if has_three(b, "Y"):
            return -1_000_000 + ply
        if not legal_moves(b):
            return 0
        return None

    def ordered_moves(b, token):
        moves = legal_moves(b)
        # Prefer immediate wins, then central columns for better pruning.
        def key(c):
            child = [row[:] for row in b]
            drop(child, c, token)
            return (has_three(child, token), -abs(c - 2))
        return sorted(moves, key=key, reverse=True)

    def search(b, depth, alpha, beta, turn, ply, counter):
        counter[0] += 1
        if counter[0] > NODE_BUDGET:
            raise RuntimeError("node budget")

        terminal = terminal_score(b, ply)
        if terminal is not None:
            return terminal

        # Check immediate wins before the depth-zero static evaluation.
        moves = legal_moves(b)
        for c in moves:
            child = [row[:] for row in b]
            drop(child, c, turn)
            if has_three(child, turn):
                return (1_000_000 - (ply + 1) if turn == "X"
                        else -1_000_000 + (ply + 1))

        if depth == 0:
            return evaluate(b)

        maximizing = turn == "X"
        best = -inf if maximizing else inf
        next_turn = "Y" if maximizing else "X"

        for c in ordered_moves(b, turn):
            child = [row[:] for row in b]
            drop(child, c, turn)
            value = search(child, depth - 1, alpha, beta,
                           next_turn, ply + 1, counter)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if beta <= alpha:
                break
        return best

    moves = legal_moves(grid)
    # Guaranteed legal fallback, also used if even depth 1 exceeds budget.
    best_move = min(moves, key=lambda c: abs(c - 2))

    for depth in range(1, MAX_DEPTH + 1):
        counter = [0]
        depth_best_move = best_move
        depth_best_score = -inf

        try:
            for c in ordered_moves(grid, "X"):
                child = [row[:] for row in grid]
                drop(child, c, "X")
                score = search(child, depth - 1, -inf, inf,
                               "Y", 1, counter)
                if score > depth_best_score:
                    depth_best_score = score
                    depth_best_move = c
        except RuntimeError:
            # Keep the result from the deepest fully completed iteration.
            break

        best_move = depth_best_move

    return best_move
