def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using bounded, iterative-deepening negamax."""
    ROWS, COLS = 5, 6
    DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                  (0, 1), (1, -1), (1, 0), (1, 1))
    INF = 10**9
    NODE_BUDGET = 8000

    def moves_and_flips(position, side):
        other = "Y" if side == "X" else "X"
        result = []
        for r in range(ROWS):
            for c in range(COLS):
                if position[r][c] != "":
                    continue
                flips = []
                for dr, dc in DIRECTIONS:
                    nr, nc = r + dr, c + dc
                    line = []
                    while (0 <= nr < ROWS and 0 <= nc < COLS
                           and position[nr][nc] == other):
                        line.append((nr, nc))
                        nr += dr
                        nc += dc
                    if (line and 0 <= nr < ROWS and 0 <= nc < COLS
                            and position[nr][nc] == side):
                        flips.extend(line)
                if flips:
                    result.append((r, c, tuple(set(flips))))
        return result

    def apply(position, move, side):
        r, c, flips = move
        child = [row[:] for row in position]
        child[r][c] = side
        for fr, fc in flips:
            child[fr][fc] = side
        return child

    def terminal_score(position):
        x = sum(cell == "X" for row in position for cell in row)
        y = sum(cell == "Y" for row in position for cell in row)
        # Win/draw/loss are ordered more strongly than any heuristic score.
        if x > y:
            return 100000 + (x - y)
        if x < y:
            return -100000 + (x - y)
        return 0

    def positional(position, side):
        """Nonterminal evaluation from the perspective of side to move."""
        other = "Y" if side == "X" else "X"
        weights = (
            (30, -8, 5, 5, -8, 30),
            (-8, -12, 2, 2, -12, -8),
            (5, 2, 3, 3, 2, 5),
            (-8, -12, 2, 2, -12, -8),
            (30, -8, 5, 5, -8, 30),
        )
        score = 0
        for r in range(ROWS):
            for c in range(COLS):
                if position[r][c] == side:
                    score += weights[r][c]
                elif position[r][c] == other:
                    score -= weights[r][c]

        own_moves = len(moves_and_flips(position, side))
        opp_moves = len(moves_and_flips(position, other))
        score += 4 * (own_moves - opp_moves)

        # Favor retaining empty squares for later mobility, without overvaluing
        # raw piece count early in the game.
        empty = sum(cell == "" for row in position for cell in row)
        if empty <= 10:
            own = sum(cell == side for row in position for cell in row)
            opp = sum(cell == other for row in position for cell in row)
            score += (10 - empty) * (own - opp)
        return score

    root_moves = moves_and_flips(board, "X")
    # The contract guarantees at least one legal move.
    best_move = (root_moves[0][0], root_moves[0][1])
    empties = sum(cell == "" for row in board for cell in row)
    max_depth = empties + 2 if empties <= 5 else 5

    for depth_limit in range(1, max_depth + 1):
        nodes = 0
        cutoff = False
        root_best = best_move
        root_best_score = -INF

        def search(position, side, depth, alpha, beta, consecutive_passes):
            nonlocal nodes, cutoff
            if nodes >= NODE_BUDGET:
                cutoff = True
                return positional(position, side)
            nodes += 1

            legal = moves_and_flips(position, side)
            if not legal:
                if consecutive_passes == 1:
                    return terminal_score(position)
                if depth <= 0:
                    return positional(position, side)
                return -search(position, "Y" if side == "X" else "X",
                               depth - 1, -beta, -alpha, 1)

            if depth <= 0:
                return positional(position, side)

            ordered = sorted(
                legal,
                key=lambda m: (m[0] in (0, ROWS - 1) and
                               m[1] in (0, COLS - 1),
                               len(m[2])),
                reverse=True,
            )
            best = -INF
            for move in ordered:
                value = -search(apply(position, move, side),
                                "Y" if side == "X" else "X",
                                depth - 1, -beta, -alpha, 0)
                if value > best:
                    best = value
                if best > alpha:
                    alpha = best
                if alpha >= beta or cutoff:
                    break
            return best

        ordered_root = sorted(
            root_moves,
            key=lambda m: (m[0] in (0, ROWS - 1) and
                           m[1] in (0, COLS - 1),
                           len(m[2])),
            reverse=True,
        )
        for move in ordered_root:
            value = -search(apply(board, move, "X"), "Y",
                            depth_limit - 1, -INF, INF, 0)
            if value > root_best_score:
                root_best_score = value
                root_best = (move[0], move[1])
            if cutoff:
                break

        # Keep only completed iterations; this makes the budget a safe cutoff.
        if not cutoff:
            best_move = root_best

    return best_move
