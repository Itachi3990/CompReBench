def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose an X move using iterative-deepening negamax with alpha-beta pruning.
    Searches to depth 7, or solves positions with at most 11 empty cells when
    possible. Node limits keep the search bounded.
    """
    ROWS, COLS = 7, 6
    DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
    NODE_LIMIT = 25_000
    INF = 10**18
    WIN = 10**12

    board = [row[:] for row in board]

    def moves_for(b, side):
        opponent = "Y" if side == "X" else "X"
        moves = []
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] != "":
                    continue
                flips = set()
                for dr, dc in DIRECTIONS:
                    line = []
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < ROWS and 0 <= nc < COLS and b[nr][nc] == opponent:
                        line.append((nr, nc))
                        nr += dr
                        nc += dc
                    if line and 0 <= nr < ROWS and 0 <= nc < COLS and b[nr][nc] == side:
                        flips.update(line)
                if flips:
                    moves.append((r, c, tuple(flips)))
        return moves

    def apply_move(b, side, move):
        r, c, flips = move
        b[r][c] = side
        for fr, fc in flips:
            b[fr][fc] = side

    def evaluate(b, side):
        other = "Y" if side == "X" else "X"
        count = sum(cell == side for row in b for cell in row)
        other_count = sum(cell == other for row in b for cell in row)
        empties = sum(cell == "" for row in b for cell in row)

        # Strongly favor corners and discourage moves that expose them.
        positional = 0
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] == side:
                    if (r, c) in ((0, 0), (0, 5), (6, 0), (6, 5)):
                        positional += 35
                    elif r in (0, 6) or c in (0, 5):
                        positional += 5
                elif b[r][c] == other:
                    if (r, c) in ((0, 0), (0, 5), (6, 0), (6, 5)):
                        positional -= 35
                    elif r in (0, 6) or c in (0, 5):
                        positional -= 5

        mobility = len(moves_for(b, side)) - len(moves_for(b, other))
        if empties == 0 or (not moves_for(b, side) and not moves_for(b, other)):
            diff = count - other_count
            return (WIN + diff) if diff > 0 else (-WIN + diff) if diff < 0 else 0

        # Disc count matters increasingly as the board fills.
        return (count - other_count) * (1 + (42 - empties) // 8) + 4 * mobility + positional

    class SearchTimeout(Exception):
        pass

    def search(b, side, depth, alpha, beta, nodes, exact):
        nodes[0] += 1
        if nodes[0] > NODE_LIMIT:
            raise SearchTimeout

        moves = moves_for(b, side)
        opponent = "Y" if side == "X" else "X"

        if not moves:
            if not moves_for(b, opponent):
                return evaluate(b, side), None
            if exact:
                value, _ = search(b, opponent, depth, -beta, -alpha, nodes, True)
                return -value, None
            if depth <= 0:
                return evaluate(b, side), None
            value, _ = search(b, opponent, depth - 1, -beta, -alpha, nodes, False)
            return -value, None

        if depth <= 0 and not exact:
            return evaluate(b, side), None

        # Prefer corners, then moves that flip fewer pieces.
        moves.sort(key=lambda m: (
            (m[0], m[1]) in ((0, 0), (0, 5), (6, 0), (6, 5)),
            -len(m[2])
        ), reverse=True)

        best_value, best_move = -INF, moves[0]
        for move in moves:
            child = [row[:] for row in b]
            apply_move(child, side, move)
            value, _ = search(child, opponent, depth - 1, -beta, -alpha, nodes, exact)
            value = -value
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best_value, best_move

    legal = moves_for(board, "X")
    if not legal:  # The contract guarantees this won't happen.
        return (0, 0)

    legal.sort(key=lambda m: (
        (m[0], m[1]) in ((0, 0), (0, 5), (6, 0), (6, 5)),
        -len(m[2])
    ), reverse=True)
    best_move = legal[0]

    empties = sum(cell == "" for row in board for cell in row)
    if empties <= 11:
        try:
            _, move = search(board, "X", empties + 2, -INF, INF, [0], True)
            if move is not None:
                best_move = move
        except SearchTimeout:
            pass
        else:
            return best_move[0], best_move[1]

    # Keep the best result from the deepest fully completed iteration.
    for depth in range(1, 8):
        try:
            _, move = search(board, "X", depth, -INF, INF, [0], False)
            if move is not None:
                best_move = move
        except SearchTimeout:
            break

    return best_move[0], best_move[1]
