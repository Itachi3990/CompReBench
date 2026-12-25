LINES = (
    (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15),
    (0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
    (0, 5, 10, 15), (3, 6, 9, 12),
)
WIN = 1_000_000
WEIGHTS = (0, 1, 8, 64, WIN)


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    cells = [cell for row in board for cell in row]
    empty_count = cells.count("")
    depth_limit = 4 if empty_count > 8 else empty_count

    def winner():
        for line in LINES:
            mark = cells[line[0]]
            if mark and all(cells[i] == mark for i in line[1:]):
                return mark
        return ""

    def evaluate():
        score = 0
        for line in LINES:
            x = sum(cells[i] == "X" for i in line)
            y = sum(cells[i] == "Y" for i in line)
            if not y:
                score += WEIGHTS[x]
            elif not x:
                score -= WEIGHTS[y]
        return score

    def ordered_moves(player):
        opponent = "Y" if player == "X" else "X"
        moves = [i for i, cell in enumerate(cells) if not cell]

        def priority(i):
            own_threats = 0
            opponent_threats = 0
            for line in LINES:
                if i not in line:
                    continue
                own = sum(cells[j] == player for j in line)
                other = sum(cells[j] == opponent for j in line)
                if other == 0:
                    own_threats += WEIGHTS[own + 1]
                if own == 0:
                    opponent_threats += WEIGHTS[other + 1]
            return own_threats + opponent_threats

        return sorted(moves, key=priority, reverse=True)

    def search(depth, player, alpha, beta):
        result = winner()
        if result == "X":
            return WIN
        if result == "Y":
            return -WIN
        if "" not in cells:
            return 0
        if depth == 0:
            return evaluate()

        if player == "X":
            value = -WIN - 1
            for move in ordered_moves(player):
                cells[move] = player
                value = max(value, search(depth - 1, "Y", alpha, beta))
                cells[move] = ""
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value

        value = WIN + 1
        for move in ordered_moves(player):
            cells[move] = player
            value = min(value, search(depth - 1, "X", alpha, beta))
            cells[move] = ""
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    best_move = None
    best_value = -WIN - 1
    alpha = -WIN - 1
    for move in ordered_moves("X"):
        cells[move] = "X"
        value = search(depth_limit - 1, "Y", alpha, WIN + 1)
        cells[move] = ""
        if value > best_value:
            best_value = value
            best_move = move
        alpha = max(alpha, best_value)
        if best_value == WIN:
            break

    return divmod(best_move, 4)
