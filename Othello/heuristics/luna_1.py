def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose an X move using iterative-deepening negamax with alpha-beta pruning.

    Searches up to 7 plies, or searches to the end when 11 or fewer cells
    are empty. Each depth has a 25,000-node limit. If exact endgame search
    exceeds its limit, falls back to depth-limited search.
    """
    ROWS, COLS = 7, 6
    DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
    NODE_LIMIT = 25_000
    INF = 10**9

    # Prefer interior cells; corners and edges tend to be harder to flip.
    positional = [
        [2, 3, 3, 3, 3, 2],
        [3, 4, 4, 4, 4, 3],
        [3, 4, 5, 5, 4, 3],
        [3, 4, 5, 5, 4, 3],
        [3, 4, 5, 5, 4, 3],
        [3, 4, 4, 4, 4, 3],
        [2, 3, 3, 3, 3, 2],
    ]

    def legal_moves(pos, player):
        opponent = "Y" if player == "X" else "X"
        moves = []
        for r in range(ROWS):
            for c in range(COLS):
                if pos[r][c] != "":
                    continue
                flips = []
                for dr, dc in DIRECTIONS:
                    line = []
                    rr, cc = r + dr, c + dc
                    while 0 <= rr < ROWS and 0 <= cc < COLS and pos[rr][cc] == opponent:
                        line.append((rr, cc))
                        rr += dr
                        cc += dc
                    if line and 0 <= rr < ROWS and 0 <= cc < COLS and pos[rr][cc] == player:
                        flips.extend(line)
                if flips:
                    moves.append((r, c, tuple(flips)))
        return moves

    def apply_move(pos, player, move):
        r, c, flips = move
        pos[r][c] = player
        for rr, cc in flips:
            pos[rr][cc] = player

    def undo_move(pos, move):
        r, c, flips = move
        pos[r][c] = ""
        opponent = "Y" if pos[r][c] == "X" else "X"
        # The placed square was cleared above, so infer the flipped side from
        # the current search player through the saved move metadata instead.
        return opponent

    def evaluate(pos, player):
        # Score is always from X's perspective; terminal outcomes dominate.
        moves_x = legal_moves(pos, "X")
        moves_y = legal_moves(pos, "Y")
        empties = sum(cell == "" for row in pos for cell in row)

        if empties == 0 or (not moves_x and not moves_y):
            diff = sum(cell == "X" for row in pos for cell in row) - sum(
                cell == "Y" for row in pos for cell in row
            )
            return (1_000_000 + diff if diff > 0 else
                    -1_000_000 + diff if diff < 0 else 0)

        disc_diff = sum(cell == "X" for row in pos for cell in row) - sum(
            cell == "Y" for row in pos for cell in row
        )
        mobility = len(moves_x) - len(moves_y)
        position_score = sum(
            positional[r][c] * (1 if pos[r][c] == "X" else -1)
            for r in range(ROWS) for c in range(COLS) if pos[r][c]
        )
        # Disc count matters increasingly near the end.
        return 8 * mobility + 3 * position_score + (42 - empties) * disc_diff

    def search(pos, player, depth, alpha, beta, counter, ply):
        counter[0] += 1
        if counter[0] > NODE_LIMIT:
            raise RuntimeError("node limit")

        moves = legal_moves(pos, player)
        if not moves:
            other_moves = legal_moves(pos, "Y" if player == "X" else "X")
            if not other_moves:
                return evaluate(pos, player)
            if depth <= 0:
                return evaluate(pos, player)
            return search(pos, "Y" if player == "X" else "X",
                          depth - 1, alpha, beta, counter, ply + 1)

        if depth <= 0:
            return evaluate(pos, player)

        # Negamax values are from the current player's perspective.
        moves.sort(key=lambda m: positional[m[0]][m[1]], reverse=True)
        best = -INF
        for move in moves:
            r, c, flips = move
            old = [(rr, cc, pos[rr][cc]) for rr, cc in flips]
            pos[r][c] = player
            for rr, cc, _ in old:
                pos[rr][cc] = player

            value = -search(pos, "Y" if player == "X" else "X",
                            depth - 1, -beta, -alpha, counter, ply + 1)

            pos[r][c] = ""
            for rr, cc, token in old:
                pos[rr][cc] = token

            if value > best:
                best = value
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    moves = legal_moves(board, "X")
    # The contract guarantees at least one legal move.
    if not moves:
        return (0, 0)

    empties = sum(cell == "" for row in board for cell in row)
    max_depth = empties + 2 if empties <= 11 else 7
    best_move = moves[0]

    # Iterative deepening keeps a valid choice available if a later depth
    # reaches the node budget.
    for depth in range(1, max_depth + 1):
        counter = [0]
        depth_best = best_move
        depth_value = -INF
        ordered = sorted(
            moves,
            key=lambda m: positional[m[0]][m[1]],
            reverse=True
        )
        try:
            for move in ordered:
                r, c, flips = move
                old = [(rr, cc, board[rr][cc]) for rr, cc in flips]
                board[r][c] = "X"
                for rr, cc, _ in old:
                    board[rr][cc] = "X"

                value = -search(board, "Y", depth - 1, -INF, -depth_value,
                                counter, 1)

                board[r][c] = ""
                for rr, cc, token in old:
                    board[rr][cc] = token

                if value > depth_value:
                    depth_value = value
                    depth_best = move
        except RuntimeError:
            # For exact endgames, continue with bounded iterative deepening.
            if empties <= 11:
                max_depth = min(empties + 2, depth - 1)
            break

        best_move = depth_best

    return best_move[0], best_move[1]
