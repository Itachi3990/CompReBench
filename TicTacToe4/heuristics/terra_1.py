def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose an X move using minimax with alpha-beta pruning.

    Positions with more than eight empty cells are searched four plies;
    positions with eight or fewer are searched to the end. The depth-limited
    search cannot guarantee avoidance of every eventual loss.
    """
    lines = []
    for r in range(4):
        lines.append(sum(1 << (4 * r + c) for c in range(4)))
    for c in range(4):
        lines.append(sum(1 << (4 * r + c) for r in range(4)))
    lines.append(sum(1 << (5 * i) for i in range(4)))
    lines.append(sum(1 << (4 * i + 3 - i) for i in range(4)))

    full = (1 << 16) - 1
    x_mask = y_mask = 0
    for r in range(4):
        for c in range(4):
            bit = 1 << (4 * r + c)
            if board[r][c] == "X":
                x_mask |= bit
            elif board[r][c] == "Y":
                y_mask |= bit

    def has_won(mask):
        return any(mask & line == line for line in lines)

    def evaluate(x, y):
        # All static scores remain far below a terminal win or loss.
        weights = (0, 1, 8, 64, 0)
        score = 0
        for line in lines:
            nx = (x & line).bit_count()
            ny = (y & line).bit_count()
            if not ny:
                score += weights[nx]
            if not nx:
                score -= weights[ny]
        return score

    def ordered_moves(x, y, player):
        empty = full & ~(x | y)
        moves = []
        while empty:
            bit = empty & -empty
            empty ^= bit
            if player == "X":
                value = 100000 if has_won(x | bit) else evaluate(x | bit, y)
            else:
                value = -100000 if has_won(y | bit) else evaluate(x, y | bit)
            moves.append((value, bit))
        moves.sort(key=lambda item: item[0], reverse=(player == "X"))
        return [bit for _, bit in moves]

    # Entries are (value, bound type): exact, lower, or upper.
    table = {}
    infinity = 10**9

    def search(x, y, depth, player, alpha, beta):
        if has_won(x):
            return 100000
        if has_won(y):
            return -100000
        if (x | y) == full:
            return 0
        if depth == 0:
            return evaluate(x, y)

        key = (x, y, depth, player)
        original_alpha, original_beta = alpha, beta
        entry = table.get(key)
        if entry is not None:
            value, bound = entry
            if bound == "exact":
                return value
            if bound == "lower":
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value

        if player == "X":
            value = -infinity
            for bit in ordered_moves(x, y, player):
                value = max(value, search(x | bit, y, depth - 1, "Y", alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = infinity
            for bit in ordered_moves(x, y, player):
                value = min(value, search(x, y | bit, depth - 1, "X", alpha, beta))
                beta = min(beta, value)
                if alpha >= beta:
                    break

        if value <= original_alpha:
            bound = "upper"
        elif value >= original_beta:
            bound = "lower"
        else:
            bound = "exact"
        table[key] = (value, bound)
        return value

    empty_count = 16 - (x_mask | y_mask).bit_count()
    depth = 4 if empty_count > 8 else empty_count

    best_bit = None
    best_value = -infinity
    alpha = -infinity
    for bit in ordered_moves(x_mask, y_mask, "X"):
        value = search(x_mask | bit, y_mask, depth - 1, "Y", alpha, infinity)
        if value > best_value:
            best_value = value
            best_bit = bit
        alpha = max(alpha, best_value)
        if best_value == 100000:
            break

    index = best_bit.bit_length() - 1
    return divmod(index, 4)
