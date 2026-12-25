# Depth-limited alpha-beta search for Tekka (Connect Four).
# The search prioritizes wins over draws over losses. Because the search
# is limited to six plies, it cannot guarantee avoidance of every loss.

ROWS, COLS = 6, 7
MAX_DEPTH = 6
NODE_LIMIT = 150_000
WIN = 1_000_000
INF = 2_000_000
ORDER = (3, 2, 4, 1, 5, 0, 6)

WINDOWS = []
for r in range(ROWS):
    for c in range(COLS):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            end_r, end_c = r + 3 * dr, c + 3 * dc
            if 0 <= end_r < ROWS and 0 <= end_c < COLS:
                WINDOWS.append(tuple((r + i * dr, c + i * dc)
                                     for i in range(4)))


class SearchLimit(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> int:
    # Work on a separate copy, even though the caller supplies a snapshot.
    grid = [row[:] for row in board]
    heights = [sum(grid[r][c] != '' for r in range(ROWS))
               for c in range(COLS)]

    def legal_moves():
        return [c for c in ORDER if heights[c] < ROWS]

    def play(c, symbol):
        r = ROWS - 1 - heights[c]
        grid[r][c] = symbol
        heights[c] += 1
        return r

    def undo(c, r):
        grid[r][c] = ''
        heights[c] -= 1

    def wins(r, c, symbol):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (-1, 1):
                rr, cc = r + sign * dr, c + sign * dc
                while (0 <= rr < ROWS and 0 <= cc < COLS
                       and grid[rr][cc] == symbol):
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= 4:
                return True
        return False

    def winning_moves(symbol, moves):
        result = []
        for c in moves:
            r = play(c, symbol)
            if wins(r, c, symbol):
                result.append(c)
            undo(c, r)
        return result

    def evaluate():
        # Nonterminal estimates stay far below a proven win or loss.
        score = 0
        for r in range(ROWS):
            if grid[r][3] == 'X':
                score += 6
            elif grid[r][3] == 'Y':
                score -= 6

        weights = (0, 1, 8, 45, 0)
        for window in WINDOWS:
            x = y = 0
            empty = None
            for r, c in window:
                cell = grid[r][c]
                if cell == 'X':
                    x += 1
                elif cell == 'Y':
                    y += 1
                else:
                    empty = (r, c)
            if x and y:
                continue
            if x:
                score += weights[x]
                if x == 3 and empty[0] == ROWS - 1 - heights[empty[1]]:
                    score += 35
            elif y:
                score -= weights[y]
                if y == 3 and empty[0] == ROWS - 1 - heights[empty[1]]:
                    score -= 35
        return score

    nodes = 0

    def search(depth, alpha, beta, symbol, ply):
        nonlocal nodes
        if nodes >= NODE_LIMIT:
            raise SearchLimit
        nodes += 1

        moves = legal_moves()
        if not moves:
            return 0

        # Check immediate wins even at the depth-zero cutoff.
        own_wins = winning_moves(symbol, moves)
        if own_wins:
            return (WIN - ply if symbol == 'X' else -WIN + ply)

        if depth == 0:
            return evaluate()

        opponent = 'Y' if symbol == 'X' else 'X'
        threats = winning_moves(opponent, moves)
        # Blocking columns first improves pruning without excluding moves.
        ordered = [c for c in moves if c in threats]
        ordered.extend(c for c in moves if c not in threats)

        if symbol == 'X':
            value = -INF
            for c in ordered:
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
        else:
            value = INF
            for c in ordered:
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
    immediate = winning_moves('X', moves)
    if immediate:
        return immediate[0]

    # Prefer an immediate block as the fallback if an iteration is interrupted.
    threats = winning_moves('Y', moves)
    best_move = threats[0] if threats else moves[0]

    for depth in range(1, MAX_DEPTH + 1):
        nodes = 0
        iteration_best = None
        iteration_score = -INF
        alpha, beta = -INF, INF
        root_order = [best_move] + [c for c in moves if c != best_move]

        try:
            # Count the root as a visited node.
            nodes += 1
            for c in root_order:
                r = play(c, 'X')
                try:
                    score = search(depth - 1, alpha, beta, 'Y', 1)
                finally:
                    undo(c, r)
                if score > iteration_score:
                    iteration_score = score
                    iteration_best = c
                alpha = max(alpha, iteration_score)
        except SearchLimit:
            # Keep the move from the last fully completed iteration.
            break

        best_move = iteration_best

    return best_move
