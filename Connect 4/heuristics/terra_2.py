ROWS = 6
COLS = 7
WIN_SCORE = 1_000_000
NODE_BUDGET = 150_000
MAX_DEPTH = 6
COLUMN_ORDER = (3, 2, 4, 1, 5, 0, 6)

# Bitboards use seven bits per column: six cells and one sentinel.
WINDOWS = []
for row in range(ROWS):
    for col in range(COLS):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            end_row = row + 3 * dr
            end_col = col + 3 * dc
            if 0 <= end_row < ROWS and 0 <= end_col < COLS:
                mask = 0
                for i in range(4):
                    mask |= 1 << ((col + i * dc) * 7 + row + i * dr)
                WINDOWS.append(mask)

CENTER_MASK = sum(1 << (3 * 7 + row) for row in range(ROWS))


def _has_four(bits):
    for shift in (1, 7, 6, 8):
        pairs = bits & (bits >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


def _evaluate(current, opponent, playable):
    """Static score from the perspective of the player to move."""
    score = 3 * ((current & CENTER_MASK).bit_count()
                 - (opponent & CENTER_MASK).bit_count())
    weights = (0, 1, 8, 40, 0)

    for mask in WINDOWS:
        own = (current & mask).bit_count()
        other = (opponent & mask).bit_count()
        if own and other:
            continue
        if own:
            score += weights[own]
            if own == 3 and mask & playable:
                score += 35
        elif other:
            score -= weights[other]
            if other == 3 and mask & playable:
                score -= 35

    return score


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> int:
    x_bits = 0
    y_bits = 0
    heights = [0] * COLS

    for col in range(COLS):
        for board_row in range(ROWS - 1, -1, -1):
            cell = board[board_row][col]
            if cell:
                bit = 1 << (col * 7 + (ROWS - 1 - board_row))
                if cell == "X":
                    x_bits |= bit
                elif cell == "Y":
                    y_bits |= bit
                heights[col] += 1

    legal = [col for col in COLUMN_ORDER if heights[col] < ROWS]

    def move_bit(col):
        return 1 << (col * 7 + heights[col])

    # Always take an immediate win, independently of the search budget.
    for col in legal:
        if _has_four(x_bits | move_bit(col)):
            return col

    best_move = legal[0]

    for depth in range(1, MAX_DEPTH + 1):
        nodes = [0]

        def search(current, opponent, remaining, alpha, beta, ply):
            nodes[0] += 1
            if nodes[0] > NODE_BUDGET:
                raise _BudgetExceeded

            available = [c for c in COLUMN_ORDER if heights[c] < ROWS]
            if not available:
                return 0

            playable = 0
            opposing_wins = 0
            for c in available:
                bit = move_bit(c)
                playable |= bit
                # Check immediate wins even at the depth-zero cutoff.
                if _has_four(current | bit):
                    return WIN_SCORE - ply
                if _has_four(opponent | bit):
                    opposing_wins |= bit

            if remaining == 0:
                return _evaluate(current, opponent, playable)

            # Search blocks first, then use center-first ordering.
            available.sort(key=lambda c: not bool(move_bit(c) & opposing_wins))
            value = -WIN_SCORE - 1

            for c in available:
                bit = move_bit(c)
                heights[c] += 1
                try:
                    child = -search(
                        opponent, current | bit, remaining - 1,
                        -beta, -alpha, ply + 1
                    )
                finally:
                    heights[c] -= 1

                if child > value:
                    value = child
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break

            return value

        # Keep the last fully completed iteration if the budget is exceeded.
        iteration_move = best_move
        iteration_score = -WIN_SCORE - 1
        alpha = -WIN_SCORE - 1
        beta = WIN_SCORE + 1

        ordered = list(legal)
        ordered.sort(
            key=lambda c: (
                c != best_move,
                not _has_four(y_bits | move_bit(c)),
            )
        )

        try:
            # Count the root as a visited node.
            nodes[0] = 1
            for col in ordered:
                bit = move_bit(col)
                heights[col] += 1
                try:
                    score = -search(
                        y_bits, x_bits | bit, depth - 1,
                        -beta, -alpha, 1
                    )
                finally:
                    heights[col] -= 1

                if score > iteration_score:
                    iteration_score = score
                    iteration_move = col
                if score > alpha:
                    alpha = score
        except _BudgetExceeded:
            break

        best_move = iteration_move

    return best_move
