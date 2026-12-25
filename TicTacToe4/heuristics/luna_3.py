def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using minimax with alpha-beta pruning."""
    LINES = (
        [(r, c) for c in range(4)] for r in range(4)
    )
    lines = list(LINES)
    lines += [[(r, c) for r in range(4)] for c in range(4)]
    lines += [
        [(i, i) for i in range(4)],
        [(i, 3 - i) for i in range(4)],
    ]

    WIN_SCORE = 1_000_000

    def winner(b):
        for line in lines:
            marks = b[line[0][0]][line[0][1]]
            if marks and all(b[r][c] == marks for r, c in line):
                return marks
        return None

    def evaluate(b):
        won = winner(b)
        if won == "X":
            return WIN_SCORE
        if won == "Y":
            return -WIN_SCORE

        score = 0
        weights = (0, 2, 12, 100)
        for line in lines:
            x_count = sum(b[r][c] == "X" for r, c in line)
            y_count = sum(b[r][c] == "Y" for r, c in line)
            if not y_count:
                score += weights[x_count]
            elif not x_count:
                score -= weights[y_count]

        return score

    empty_cells = [
        (r, c)
        for r in range(4)
        for c in range(4)
        if board[r][c] == ""
    ]
    depth_limit = 4 if len(empty_cells) > 8 else len(empty_cells)

    def minimax(b, depth, x_turn, alpha, beta, ply):
        won = winner(b)
        if won == "X":
            return WIN_SCORE - ply
        if won == "Y":
            return -WIN_SCORE + ply

        moves = [
            (r, c)
            for r in range(4)
            for c in range(4)
            if b[r][c] == ""
        ]
        if not moves:
            return 0
        if depth == 0:
            return evaluate(b)

        if x_turn:
            best = -float("inf")
            for r, c in moves:
                b[r][c] = "X"
                value = minimax(b, depth - 1, False, alpha, beta, ply + 1)
                b[r][c] = ""
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best

        best = float("inf")
        for r, c in moves:
            b[r][c] = "Y"
            value = minimax(b, depth - 1, True, alpha, beta, ply + 1)
            b[r][c] = ""
            best = min(best, value)
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    best_move = empty_cells[0]
    best_score = -float("inf")
    alpha = -float("inf")
    beta = float("inf")

    for r, c in empty_cells:
        board[r][c] = "X"
        score = minimax(board, depth_limit - 1, False, alpha, beta, 1)
        board[r][c] = ""

        if score > best_score:
            best_score = score
            best_move = (r, c)
        alpha = max(alpha, best_score)

    return best_move
