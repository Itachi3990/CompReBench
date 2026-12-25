def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using bounded, iterative-deepening negamax."""
    ROWS, COLS = 5, 6
    DIRECTIONS = (
        (-1, -1), (-1, 0), (-1, 1), (0, -1),
        (0, 1), (1, -1), (1, 0), (1, 1),
    )
    INF = 10**9
    NODE_BUDGET = 8000

    # Favor corners, then edges; avoid squares beside empty corners.
    positional = [
        [100, -25, 10, 10, -25, 100],
        [-25, -40, -5, -5, -40, -25],
        [10, -5, 5, 5, -5, 10],
        [-25, -40, -5, -5, -40, -25],
        [100, -25, 10, 10, -25, 100],
    ]

    def legal_moves(b, side):
        other = "Y" if side == "X" else "X"
        moves = []
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] != "":
                    continue
                flips = set()
                for dr, dc in DIRECTIONS:
                    rr, cc = r + dr, c + dc
                    line = []
                    while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == other:
                        line.append((rr, cc))
                        rr += dr
                        cc += dc
                    if line and 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == side:
                        flips.update(line)
                if flips:
                    moves.append((r, c, tuple(flips)))
        return moves

    def play(b, move, side):
        r, c, flips = move
        child = [row[:] for row in b]
        child[r][c] = side
        for rr, cc in flips:
            child[rr][cc] = side
        return child

    def evaluate(b):
        # Terminal scores dominate all non-terminal evaluations.
        x_count = sum(cell == "X" for row in b for cell in row)
        y_count = sum(cell == "Y" for row in b for cell in row)
        empties = ROWS * COLS - x_count - y_count
        x_moves = legal_moves(b, "X")
        y_moves = legal_moves(b, "Y")

        if empties == 0 or (not x_moves and not y_moves):
            if x_count > y_count:
                return 100000 + (x_count - y_count)
            if x_count < y_count:
                return -100000 + (x_count - y_count)
            return 0

        score = 0
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] == "X":
                    score += positional[r][c]
                elif b[r][c] == "Y":
                    score -= positional[r][c]

        # Mobility and corner control help guide shallow searches.
        score += 8 * (len(x_moves) - len(y_moves))
        score += 2 * (x_count - y_count)

        # Prefer moves that leave the opponent fewer immediate options.
        return score

    def search(b, side, depth, alpha, beta, counter):
        counter[0] += 1
        moves = legal_moves(b, side)

        if depth == 0 or (not moves and not legal_moves(b, "Y" if side == "X" else "X")):
            return evaluate(b)

        if not moves:
            # A pass consumes one ply.
            return -search(b, "Y" if side == "X" else "X", depth - 1,
                           -beta, -alpha, counter)

        moves.sort(key=lambda m: positional[m[0]][m[1]] + 3 * len(m[2]),
                   reverse=True)

        best = -INF
        next_side = "Y" if side == "X" else "X"
        for move in moves:
            if counter[0] >= NODE_BUDGET:
                break
            value = -search(play(b, move, side), next_side, depth - 1,
                            -beta, -alpha, counter)
            if value > best:
                best = value
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break

        # If the budget prevented exploring any child, use static evaluation.
        return evaluate(b) if best == -INF else best

    root_moves = legal_moves(board, "X")
    # The contract guarantees at least one legal X move.
    root_moves.sort(key=lambda m: positional[m[0]][m[1]] + 3 * len(m[2]),
                    reverse=True)

    empties = sum(cell == "" for row in board for cell in row)
    max_depth = empties + 2 if empties <= 5 else 5
    chosen = root_moves[0]

    for depth in range(1, max_depth + 1):
        counter = [0]
        best_move = chosen
        best_value = -INF
        alpha = -INF

        for move in root_moves:
            if counter[0] >= NODE_BUDGET:
                break
            value = -search(play(board, move, "X"), "Y", depth - 1,
                            -INF, -alpha, counter)
            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, best_value)

        chosen = best_move

    return chosen[0], chosen[1]
