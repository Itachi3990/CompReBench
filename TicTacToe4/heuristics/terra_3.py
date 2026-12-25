def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using depth-limited minimax with alpha-beta pruning.

    Positions with eight or fewer empty cells are searched to completion.
    Earlier positions are searched four plies; consequently, avoiding a loss
    cannot be guaranteed when the decisive play lies beyond that horizon.
    """
    lines = []

    for r in range(4):
        lines.append(tuple(4 * r + c for c in range(4)))
    for c in range(4):
        lines.append(tuple(4 * r + c for r in range(4)))
    lines.append((0, 5, 10, 15))
    lines.append((3, 6, 9, 12))

    line_masks = [sum(1 << i for i in line) for line in lines]
    full_mask = (1 << 16) - 1

    x_mask = 0
    y_mask = 0
    for r in range(4):
        for c in range(4):
            bit = 1 << (4 * r + c)
            if board[r][c] == "X":
                x_mask |= bit
            elif board[r][c] == "Y":
                y_mask |= bit

    def won(mask):
        return any(mask & line == line for line in line_masks)

    def evaluate(x, y):
        # All static scores remain strictly between terminal win/loss scores.
        weights = (0, 1, 8, 60, 0)
        score = 0
        for line in line_masks:
            nx = (x & line).bit_count()
            ny = (y & line).bit_count()
            if not ny:
                score += weights[nx]
            if not nx:
                score -= weights[ny]
        return score

    def ordered_moves(x, y, x_turn):
        empty = full_mask & ~(x | y)
        moves = []
        own = x if x_turn else y
        opponent = y if x_turn else x

        while empty:
            bit = empty & -empty
            empty -= bit

            # Search immediate wins and blocks first to improve pruning.
            priority = 0
            if won(own | bit):
                priority += 10000
            if won(opponent | bit):
                priority += 5000
            for line in line_masks:
                if line & bit:
                    priority += 1
            moves.append((priority, bit))

        moves.sort(reverse=True)
        return [bit for _, bit in moves]

    WIN = 100000
    empty_count = 16 - (x_mask | y_mask).bit_count()
    depth = empty_count if empty_count <= 8 else 4

    def search(x, y, remaining, x_turn, alpha, beta):
        if won(x):
            return WIN
        if won(y):
            return -WIN
        if (x | y) == full_mask:
            return 0
        if remaining == 0:
            return evaluate(x, y)

        if x_turn:
            value = -WIN - 1
            for bit in ordered_moves(x, y, True):
                value = max(value, search(x | bit, y, remaining - 1,
                                          False, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = WIN + 1
            for bit in ordered_moves(x, y, False):
                value = min(value, search(x, y | bit, remaining - 1,
                                          True, alpha, beta))
                beta = min(beta, value)
                if alpha >= beta:
                    break
        return value

    best_move = None
    best_score = -WIN - 1
    alpha = -WIN - 1
    beta = WIN + 1

    for bit in ordered_moves(x_mask, y_mask, True):
        score = search(x_mask | bit, y_mask, depth - 1, False, alpha, beta)
        if score > best_score:
            best_score = score
            best_move = bit
        alpha = max(alpha, best_score)
        if best_score == WIN:
            break

    index = best_move.bit_length() - 1
    return divmod(index, 4)
