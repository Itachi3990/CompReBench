def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an optimal move for X: win if possible, otherwise draw if possible."""
    lines = (
        ((0, 0), (0, 1), (0, 2)),
        ((1, 0), (1, 1), (1, 2)),
        ((2, 0), (2, 1), (2, 2)),
        ((0, 0), (1, 0), (2, 0)),
        ((0, 1), (1, 1), (2, 1)),
        ((0, 2), (1, 2), (2, 2)),
        ((0, 0), (1, 1), (2, 2)),
        ((0, 2), (1, 1), (2, 0)),
    )

    def winner(b):
        for line in lines:
            values = [b[r][c] for r, c in line]
            if values[0] and values[0] == values[1] == values[2]:
                return values[0]
        return None

    def minimax(b, x_turn):
        result = winner(b)
        if result == "X":
            return 1
        if result == "Y":
            return -1

        moves = [(r, c) for r in range(3) for c in range(3) if b[r][c] == ""]
        if not moves:
            return 0

        if x_turn:
            best = -2
            for r, c in moves:
                b[r][c] = "X"
                best = max(best, minimax(b, False))
                b[r][c] = ""
            return best
        else:
            best = 2
            for r, c in moves:
                b[r][c] = "Y"
                best = min(best, minimax(b, True))
                b[r][c] = ""
            return best

    best_score = -2
    best_move = None

    for r in range(3):
        for c in range(3):
            if board[r][c] == "":
                board[r][c] = "X"
                score = minimax(board, False)
                board[r][c] = ""

                if score > best_score:
                    best_score = score
                    best_move = (r, c)

    return best_move
