def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using bounded, iterative-deepening negamax."""
    ROWS, COLS = 7, 6
    DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
    INF = 10**9
    NODE_LIMIT = 25_000

    def legal_moves(pos, player):
        opponent = "Y" if player == "X" else "X"
        moves = []
        for r in range(ROWS):
            for c in range(COLS):
                if pos[r][c] != "":
                    continue
                flips = set()
                for dr, dc in DIRECTIONS:
                    line = []
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < ROWS and 0 <= nc < COLS and pos[nr][nc] == opponent:
                        line.append((nr, nc))
                        nr += dr
                        nc += dc
                    if line and 0 <= nr < ROWS and 0 <= nc < COLS and pos[nr][nc] == player:
                        flips.update(line)
                if flips:
                    moves.append((r, c, tuple(flips)))
        return moves

    def apply_move(pos, move, player):
        r, c, flips = move
        child = [row[:] for row in pos]
        child[r][c] = player
        for fr, fc in flips:
            child[fr][fc] = player
        return child

    def evaluate(pos, player):
        """Position value from `player`'s perspective."""
        opponent = "Y" if player == "X" else "X"
        counts = {player: 0, opponent: 0}
        empties = 0
        for row in pos:
            for cell in row:
                if cell == "":
                    empties += 1
                elif cell in counts:
                    counts[cell] += 1

        # Terminal results dominate every nonterminal heuristic value.
        if empties == 0 or (
            not legal_moves(pos, player) and not legal_moves(pos, opponent)
        ):
            diff = counts[player] - counts[opponent]
            return 1_000_000 + diff if diff > 0 else (-1_000_000 + diff if diff < 0 else 0)

        corners = ((0, 0), (0, 5), (6, 0), (6, 5))
        corner_score = sum(
            1 if pos[r][c] == player else -1 if pos[r][c] == opponent else 0
            for r, c in corners
        )

        mobility = len(legal_moves(pos, player)) - len(legal_moves(pos, opponent))
        disc_diff = counts[player] - counts[opponent]

        # Corners are stable and valuable; mobility matters especially early.
        return 25 * corner_score + 5 * mobility + disc_diff

    def negamax(pos, player, depth, alpha, beta, budget, passed=False):
        if budget[0] <= 0:
            return evaluate(pos, player), None
        budget[0] -= 1

        moves = legal_moves(pos, player)
        opponent = "Y" if player == "X" else "X"

        if not moves:
            if passed:
                return evaluate(pos, player), None
            value, _ = negamax(pos, opponent, depth - 1, -beta, -alpha, budget, True)
            return -value, None

        if depth <= 0:
            return evaluate(pos, player), None

        # Try corners first, then prefer moves that flip fewer discs.
        moves.sort(key=lambda m: (
            (m[0], m[1]) in ((0, 0), (0, 5), (6, 0), (6, 5)),
            -len(m[2])
        ), reverse=True)

        best_value, best_move = -INF, None
        for move in moves:
            child = apply_move(pos, move, player)
            value, _ = negamax(child, opponent, depth - 1, -beta, -alpha, budget, False)
            value = -value
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, value)
            if alpha >= beta or budget[0] <= 0:
                break
        return best_value, best_move

    root = [row[:] for row in board]
    moves = legal_moves(root, "X")
    if not moves:
        # The contract guarantees this does not happen; keep a valid fallback.
        for r in range(ROWS):
            for c in range(COLS):
                if root[r][c] == "":
                    return r, c
        return 0, 0

    moves.sort(key=lambda m: (
        (m[0], m[1]) in ((0, 0), (0, 5), (6, 0), (6, 5)),
        -len(m[2])
    ), reverse=True)
    best_move = moves[0]

    empties = sum(cell == "" for row in root for cell in row)

    # Search to exact completion when feasible; otherwise deepen up to 7 plies.
    max_depth = empties if empties <= 11 else 7
    for depth in range(1, max_depth + 1):
        budget = [NODE_LIMIT]
        value, candidate = negamax(root, "X", depth, -INF, INF, budget)
        if candidate is not None:
            best_move = candidate

    return best_move[0], best_move[1]
