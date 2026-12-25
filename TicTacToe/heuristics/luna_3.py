def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an optimal move for X: win if possible, otherwise draw if possible."""
    wins = (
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
        for line in wins:
            marks = [b[r][c] for r, c in line]
            if marks[0] and marks[0] == marks[1] == marks[2]:
                return marks[0]
        return None

    def minimax(b, x_turn):
        result = winner(b)
        if result == "X":
            return 1
        if result == "Y":
            return -1

        moves = [
            (r, c) for r in range(3) for c in range(3)
            if b[r][c] == ""
        ]
        if not moves:
            return 0

        scores = []
        mark = "X" if x_turn else "Y"
        for r, c in moves:
            b[r][c] = mark
            scores.append(minimax(b, not x_turn))
            b[r][c] = ""

        return max(scores) if x_turn else min(scores)

    best_move = None
    best_score = -2

    for r in range(3):
        for c in range(3):
            if board[r][c] != "":
                continue

            board[r][c] = "X"
            score = minimax(board, False)
            board[r][c] = ""

            if score > best_score:
                best_score = score
                best_move = (r, c)

    return best_move
