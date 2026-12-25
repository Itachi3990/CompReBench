def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using minimax with the requested search limits."""
    SIZE = 4
    LINES = (
        *((r, c) for r in range(SIZE) for c in range(SIZE)),  # unused; keeps no state
    )

    # All winning rows, columns, and the two main diagonals.
    win_lines = []
    win_lines.extend([[(r, c) for c in range(SIZE)] for r in range(SIZE)])
    win_lines.extend([[(r, c) for r in range(SIZE)] for c in range(SIZE)])
    win_lines.append([(i, i) for i in range(SIZE)])
    win_lines.append([(i, SIZE - 1 - i) for i in range(SIZE)])

    empties = sum(cell == "" for row in board for cell in row)
    max_depth = None if empties <= 8 else 4

    # Larger scores always represent better outcomes for X.
    WIN_SCORE = 1_000_000

    def terminal_score(position, ply):
        for line in win_lines:
            marks = [position[r][c] for r, c in line]
            if all(mark == "X" for mark in marks):
                return WIN_SCORE - ply
            if all(mark == "Y" for mark in marks):
                return -WIN_SCORE + ply
        if all(position[r][c] != "" for r in range(SIZE) for c in range(SIZE)):
            return 0
        return None

    def static_score(position):
        # At the depth limit, estimate promising uncontested lines.
        weights = (0, 1, 8, 80, 0)
        score = 0
        for line in win_lines:
            marks = [position[r][c] for r, c in line]
            xs, ys = marks.count("X"), marks.count("Y")
            if xs and ys:
                continue
            if xs:
                score += weights[xs]
            elif ys:
                score -= weights[ys]
        return score

    def minimax(position, depth, x_to_move, ply):
        result = terminal_score(position, ply)
        if result is not None:
            return result
        if depth == 0:
            return static_score(position)

        best = -float("inf") if x_to_move else float("inf")
        mark = "X" if x_to_move else "Y"

        for r in range(SIZE):
            for c in range(SIZE):
                if position[r][c] != "":
                    continue
                position[r][c] = mark
                value = minimax(position, depth - 1, not x_to_move, ply + 1)
                position[r][c] = ""
                if x_to_move:
                    best = max(best, value)
                else:
                    best = min(best, value)
        return best

    # X is to move now. In deep-search mode, the current move is included
    # among the four searched plies.
    depth = empties if max_depth is None else max_depth
    best_move = None
    best_value = -float("inf")

    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != "":
                continue
            board[r][c] = "X"
            value = minimax(board, depth - 1, False, 1)
            board[r][c] = ""
            if value > best_value:
                best_value = value
                best_move = (r, c)

    return best_move
