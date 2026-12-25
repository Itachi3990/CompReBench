def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using minimax, preferring wins, then draws."""
    SIZE = 4
    LINES = []

    # Rows and columns
    for i in range(SIZE):
        LINES.append([(i, j) for j in range(SIZE)])
        LINES.append([(j, i) for j in range(SIZE)])

    # The two main diagonals
    LINES.append([(i, i) for i in range(SIZE)])
    LINES.append([(i, SIZE - 1 - i) for i in range(SIZE)])

    empty_count = sum(cell == "" for row in board for cell in row)
    search_depth = empty_count if empty_count <= 8 else 4

    def winner(position):
        for line in LINES:
            marks = [position[r][c] for r, c in line]
            if marks[0] != "" and all(mark == marks[0] for mark in marks):
                return marks[0]
        return None

    def evaluate(position, depth_left, maximizing):
        won = winner(position)
        if won == "X":
            return 1000 + depth_left
        if won == "Y":
            return -1000 - depth_left

        empties = [(r, c) for r in range(SIZE) for c in range(SIZE)
                   if position[r][c] == ""]
        if not empties:
            return 0
        if depth_left == 0:
            return static_evaluation(position)

        player = "X" if maximizing else "Y"
        if maximizing:
            best = -float("inf")
            for r, c in empties:
                position[r][c] = player
                score = evaluate(position, depth_left - 1, False)
                position[r][c] = ""
                best = max(best, score)
            return best

        best = float("inf")
        for r, c in empties:
            position[r][c] = player
            score = evaluate(position, depth_left - 1, True)
            position[r][c] = ""
            best = min(best, score)
        return best

    def static_evaluation(position):
        # At the search horizon, favor lines that remain possible for X
        # and penalize lines that remain possible for Y.
        score = 0
        for line in LINES:
            marks = [position[r][c] for r, c in line]
            if "X" not in marks:
                y_count = marks.count("Y")
                score -= (1, 4, 20, 100)[y_count]
            elif "Y" not in marks:
                x_count = marks.count("X")
                score += (1, 4, 20, 100)[x_count]
        return score

    best_move = None
    best_score = -float("inf")

    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != "":
                continue
            board[r][c] = "X"
            score = evaluate(board, search_depth - 1, False)
            board[r][c] = ""

            if score > best_score:
                best_score = score
                best_move = (r, c)

    return best_move
