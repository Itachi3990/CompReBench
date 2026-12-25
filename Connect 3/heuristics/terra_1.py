from typing import List

SIZE = 5
MAX_DEPTH = 8
NODE_BUDGET = 150_000
WIN = 1_000_000
INF = 2_000_000
COLUMN_ORDER = (2, 1, 3, 0, 4)

# Every contiguous segment of length three.
WINDOWS = []
for r in range(SIZE):
    for c in range(SIZE):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            end_r, end_c = r + 2 * dr, c + 2 * dc
            if 0 <= end_r < SIZE and 0 <= end_c < SIZE:
                WINDOWS.append(tuple((r + i * dr, c + i * dc) for i in range(3)))


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: List[List[str]]) -> int:
    # Work on our own copy, preserving the caller's snapshot.
    grid = [row[:] for row in board]
    heights = []
    for c in range(SIZE):
        r = SIZE - 1
        while r >= 0 and grid[r][c] != "":
            r -= 1
        heights.append(r)

    def legal_moves():
        return [c for c in COLUMN_ORDER if heights[c] >= 0]

    def play(c, symbol):
        r = heights[c]
        grid[r][c] = symbol
        heights[c] -= 1
        return r

    def undo(c, r):
        grid[r][c] = ""
        heights[c] = r

    def wins_at(r, c, symbol):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (-1, 1):
                rr, cc = r + sign * dr, c + sign * dc
                while (
                    0 <= rr < SIZE
                    and 0 <= cc < SIZE
                    and grid[rr][cc] == symbol
                ):
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= 3:
                return True
        return False

    def winning_moves(symbol, moves):
        result = []
        for c in moves:
            r = play(c, symbol)
            if wins_at(r, c, symbol):
                result.append(c)
            undo(c, r)
        return result

    def evaluate():
        # Positive favors X. Scores remain far below a proven win or loss.
        score = 0
        for window in WINDOWS:
            xs = ys = 0
            empty = None
            for r, c in window:
                cell = grid[r][c]
                if cell == "X":
                    xs += 1
                elif cell == "Y":
                    ys += 1
                else:
                    empty = (r, c)

            if xs and ys:
                continue
            if xs == 2:
                score += 30 if heights[empty[1]] == empty[0] else 5
            elif ys == 2:
                score -= 30 if heights[empty[1]] == empty[0] else 5
            elif xs == 1:
                score += 1
            elif ys == 1:
                score -= 1

        for r in range(SIZE):
            for c in range(SIZE):
                if grid[r][c] == "X":
                    score += 2 - abs(2 - c)
                elif grid[r][c] == "Y":
                    score -= 2 - abs(2 - c)
        return score

    nodes = 0

    def search(depth, alpha, beta, symbol, ply):
        nonlocal nodes
        nodes += 1
        if nodes > NODE_BUDGET:
            raise _BudgetExceeded

        moves = legal_moves()
        if not moves:
            return 0

        # This check deliberately precedes the depth-zero cutoff.
        if winning_moves(symbol, moves):
            return (WIN - ply) if symbol == "X" else (-WIN + ply)

        if depth == 0:
            return evaluate()

        opponent = "Y" if symbol == "X" else "X"
        threats = set(winning_moves(opponent, moves))
        # Blocking moves first improves pruning without excluding alternatives.
        moves.sort(key=lambda c: c not in threats)

        if symbol == "X":
            value = -INF
            for c in moves:
                r = play(c, symbol)
                try:
                    child = search(depth - 1, alpha, beta, opponent, ply + 1)
                finally:
                    undo(c, r)
                value = max(value, child)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value

        value = INF
        for c in moves:
            r = play(c, symbol)
            try:
                child = search(depth - 1, alpha, beta, opponent, ply + 1)
            finally:
                undo(c, r)
            value = min(value, child)
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    moves = legal_moves()
    immediate_wins = winning_moves("X", moves)
    if immediate_wins:
        return immediate_wins[0]

    # A legal fallback is available even if an iteration exhausts its budget.
    threats = set(winning_moves("Y", moves))
    moves.sort(key=lambda c: c not in threats)
    best_move = moves[0]

    for depth in range(1, MAX_DEPTH + 1):
        nodes = 0
        iteration_best = None
        iteration_score = -INF
        alpha, beta = -INF, INF

        # Search the previous iteration's best move first.
        ordered = [best_move] + [c for c in moves if c != best_move]
        try:
            # Count the root as a visited node too.
            nodes += 1
            for c in ordered:
                r = play(c, "X")
                try:
                    score = search(depth - 1, alpha, beta, "Y", 1)
                finally:
                    undo(c, r)
                if score > iteration_score:
                    iteration_score = score
                    iteration_best = c
                alpha = max(alpha, iteration_score)
        except _BudgetExceeded:
            # Only trust fully completed iterative-deepening iterations.
            break

        best_move = iteration_best

    return best_move
