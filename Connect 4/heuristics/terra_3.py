from typing import List, Tuple

ROWS = 6
COLS = 7
MAX_DEPTH = 6
NODE_BUDGET = 150_000
WIN_SCORE = 1_000_000
INF = 2_000_000
COLUMN_ORDER = (3, 2, 4, 1, 5, 0, 6)

# Every possible group of four consecutive cells.
WINDOWS = []
for r in range(ROWS):
    for c in range(COLS):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            end_r = r + 3 * dr
            end_c = c + 3 * dc
            if 0 <= end_r < ROWS and 0 <= end_c < COLS:
                WINDOWS.append(tuple((r + i * dr, c + i * dc) for i in range(4)))


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: List[List[str]]) -> int:
    """
    Choose a legal column for X using iterative-deepening alpha-beta search.

    Completed search depths are retained if the next depth exceeds its node
    budget. This is a bounded heuristic search, not a guarantee against
    losing: consequences beyond the search horizon may be missed.
    """
    grid = [row[:] for row in board]

    def landing_row(col: int) -> int:
        for row in range(ROWS - 1, -1, -1):
            if grid[row][col] == "":
                return row
        return -1

    def legal_moves() -> List[Tuple[int, int]]:
        moves = []
        for col in COLUMN_ORDER:
            row = landing_row(col)
            if row >= 0:
                moves.append ( (col, row) )
        return moves

    def wins_at(row: int, col: int, player: str) -> bool:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (-1, 1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < ROWS and 0 <= c < COLS and grid[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 4:
                return True
        return False

    def immediate_wins(player: str, moves: List[Tuple[int, int]]) -> List[int]:
        result = []
        for col, row in moves:
            grid[row][col] = player
            if wins_at(row, col, player):
                result.append(col)
            grid[row][col] = ""
        return result

    def evaluate(player: str) -> int:
        """Nonterminal position score from the perspective of player."""
        opponent = "Y" if player == "X" else "X"
        score = 0

        # Central control gives more opportunities to form lines.
        for row in range(ROWS):
            if grid[row][3] == player:
                score += 3
            elif grid[row][3] == opponent:
                score -= 3

        weights = (0, 1, 8, 50, 0)
        for window in WINDOWS:
            own = other = 0
            for row, col in window:
                cell = grid[row][col]
                own += cell == player
                other += cell == opponent
            if other == 0:
                score += weights[own]
            elif own == 0:
                score -= weights[other]

        return score

    nodes = 0

    def search(depth: int, alpha: int, beta: int, player: str,
               ply: int) -> Tuple[int, int]:
        nonlocal nodes
        if nodes >= NODE_BUDGET:
            raise _BudgetExceeded
        nodes += 1

        moves = legal_moves()
        if not moves:
            return 0, -1

        # Check wins before the depth-zero evaluation, including at the
        # horizon. Terminal wins score above every static evaluation.
        wins = immediate_wins(player, moves)
        if wins:
            return WIN_SCORE - ply - 1, wins[0]

        if depth == 0:
            return evaluate(player), -1

        opponent = "Y" if player == "X" else "X"
        opponent_wins = set(immediate_wins(opponent, moves))
        # Search blocks first, then retain center-first ordering.
        moves.sort(key=lambda move: move[0] not in opponent_wins)

        best_score = -INF
        best_col = moves[0][0]
        for col, row in moves:
            grid[row][col] = player
            try:
                child_score, _ = search(depth - 1, -beta, -alpha,
                                        opponent, ply + 1)
                score = -child_score
            finally:
                grid[row][col] = ""

            if score > best_score:
                best_score = score
                best_col = col
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score, best_col

    # The contract guarantees at least one legal move.
    best_move = legal_moves()[0][0]
    for depth in range(1, MAX_DEPTH + 1):
        nodes = 0
        try:
            _, move = search(depth, -INF, INF, "X", 0)
        except _BudgetExceeded:
            break
        if move >= 0:
            best_move = move

    return best_move
