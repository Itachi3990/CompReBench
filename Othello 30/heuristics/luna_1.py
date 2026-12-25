def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using bounded, iterative-deepening alpha-beta search."""
    ROWS, COLS = 5, 6
    DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                  (0, 1), (1, -1), (1, 0), (1, 1))
    INF = 10**9
    NODE_BUDGET = 8000

    # Use a compact immutable board internally.
    root = tuple("".join(row) for row in board)

    def legal_moves(pos, player):
        opponent = "Y" if player == "X" else "X"
        moves = []
        for r in range(ROWS):
            for c in range(COLS):
                if pos[r][c] != ".":
                    continue
                captured = set()
                for dr, dc in DIRECTIONS:
                    rr, cc = r + dr, c + dc
                    line = []
                    while (0 <= rr < ROWS and 0 <= cc < COLS
                           and pos[rr][cc] == opponent):
                        line.append((rr, cc))
                        rr += dr
                        cc += dc
                    if (line and 0 <= rr < ROWS and 0 <= cc < COLS
                            and pos[rr][cc] == player):
                        captured.update(line)
                if captured:
                    moves.append((r, c, tuple(captured)))
        return moves

    def apply(pos, move, player):
        r, c, captured = move
        rows = [list(row) for row in pos]
        rows[r][c] = player
        for rr, cc in captured:
            rows[rr][cc] = player
        return tuple("".join(row) for row in rows)

    def evaluate(pos):
        # Terminal scores dominate every nonterminal positional estimate.
        x_count = sum(row.count("X") for row in pos)
        y_count = sum(row.count("Y") for row in pos)
        empties = ROWS * COLS - x_count - y_count

        if not empties:
            return 100000 if x_count > y_count else -100000 if x_count < y_count else 0

        x_moves = legal_moves(pos, "X")
        y_moves = legal_moves(pos, "Y")
        if not x_moves and not y_moves:
            return 100000 if x_count > y_count else -100000 if x_count < y_count else 0

        # Disc count matters increasingly as the board fills.
        score = (x_count - y_count) * (1 + (30 - empties) ** 2 // 5)
        score += 18 * (len(x_moves) - len(y_moves))

        # Corners are hard to capture and usually strategically valuable.
        for r, c in ((0, 0), (0, 5), (4, 0), (4, 5)):
            if pos[r][c] == "X":
                score += 90
            elif pos[r][c] == "Y":
                score -= 90

        # Prefer safe edge occupancy; lightly penalize squares next to empty corners.
        for r in range(ROWS):
            for c in range(COLS):
                token = pos[r][c]
                if token not in ("X", "Y"):
                    continue
                value = 0
                if r in (0, ROWS - 1) or c in (0, COLS - 1):
                    value += 7
                for cr, cc in ((0, 0), (0, 5), (4, 0), (4, 5)):
                    if pos[cr][cc] == "." and abs(r - cr) <= 1 and abs(c - cc) <= 1:
                        value -= 10
                score += value if token == "X" else -value
        return score

    def move_order(pos, moves, player):
        corners = {(0, 0), (0, 5), (4, 0), (4, 5)}
        opponent = "Y" if player == "X" else "X"
        scored = []
        for move in moves:
            r, c, captured = move
            nxt = apply(pos, move, player)
            # Ordering only: prioritize corners and moves that reduce replies.
            replies = len(legal_moves(nxt, opponent))
            key = (10000 if (r, c) in corners else 0) - 20 * replies + len(captured)
            scored.append((key, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]

    def search(pos, player, depth, alpha, beta, budget, passed=False):
        if budget[0] >= NODE_BUDGET:
            return evaluate(pos), None, False
        budget[0] += 1

        moves = legal_moves(pos, player)
        if not moves:
            if passed:
                return evaluate(pos), None, True
            value, _, complete = search(
                pos, "Y" if player == "X" else "X",
                depth - 1, alpha, beta, budget, True
            )
            return value, None, complete

        if depth <= 0:
            return evaluate(pos), None, True

        maximizing = player == "X"
        best_move = None
        best_value = -INF if maximizing else INF
        for move in move_order(pos, moves, player):
            value, _, complete = search(
                apply(pos, move, player),
                "Y" if player == "X" else "X",
                depth - 1, alpha, beta, budget, False
            )
            if maximizing:
                if value > best_value:
                    best_value, best_move = value, move
                alpha = max(alpha, best_value)
            else:
                if value < best_value:
                    best_value, best_move = value, move
                beta = min(beta, best_value)
            if beta <= alpha or budget[0] >= NODE_BUDGET:
                break
        return best_value, best_move, budget[0] < NODE_BUDGET

    root_moves = legal_moves(root, "X")
    # The contract guarantees at least one legal move.
    fallback = root_moves[0]
    best = fallback
    empty_count = sum(row.count(".") for row in root)
    max_depth = empty_count + 2 if empty_count <= 5 else 5

    for depth in range(1, max_depth + 1):
        budget = [0]
        _, candidate, complete = search(root, "X", depth, -INF, INF, budget)
        if candidate is not None:
            best = candidate
        if not complete:
            break

    return best[0], best[1]
