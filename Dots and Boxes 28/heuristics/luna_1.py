def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose an X move using iterative-deepening negamax with alpha-beta pruning,
    capture-chain quiescence, a node budget, and exact endgame search.

    Moves are scored by final X-minus-Y land difference. Search depth counts
    branching decisions; forced captures do not consume depth.
    """
    ROWS, COLS = 7, 13
    MAX_DEPTH = 10
    NODE_BUDGET = 50_000
    ENDGAME_EXACT_FENCES = 26
    INF = 10**9

    # Each land is identified by its center cell. Its sides are fence-slot
    # coordinates in top, bottom, left, right order.
    boxes = []
    edge_to_boxes = {}
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            sides = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            boxes.append((r, c, sides))
            for edge in sides:
                edge_to_boxes.setdefault(edge, []).append((r, c))

    # Internal mutable board used by search. Changes are always undone.
    b = [row[:] for row in board]
    empty_edges = [
        (r, c)
        for r in range(ROWS)
        for c in range(COLS)
        if (r + c) % 2 == 1 and b[r][c] == ""
    ]
    if not empty_edges:
        raise ValueError("No unplanted fence slot is available.")

    remaining_at_root = len(empty_edges)

    def box_count(r, c):
        return sum(b[er][ec] != "" for er, ec in edge_to_boxes[(r, c)])

    def legal_moves():
        return [
            (r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if (r + c) % 2 == 1 and b[r][c] == ""
        ]

    def apply(move, player):
        """Plant a fence; return captured centers and whether this was a capture."""
        r, c = move
        b[r][c] = "w" if r % 2 == 0 else "3"
        captured = []
        for br, bc in edge_to_boxes.get(move, ()):
            if b[br][bc] == "" and box_count(br, bc) == 4:
                b[br][bc] = player
                captured.append((br, bc))
        return captured

    def undo(move, captured):
        for br, bc in captured:
            b[br][bc] = ""
        b[move[0]][move[1]] = ""

    def score_x():
        return sum(
            1 if b[r][c] == "X" else -1 if b[r][c] == "Y" else 0
            for r, c, _ in boxes
        )

    def terminal():
        return not any(
            (r + c) % 2 == 1 and b[r][c] == ""
            for r in range(ROWS)
            for c in range(COLS)
        )

    def evaluate(player):
        # At a leaf, unclaimed lands are a neutral estimate. Captured land
        # difference is always the primary objective.
        value = score_x()
        return value if player == "X" else -value

    def search(player, depth, alpha, beta, budget):
        budget[0] += 1
        if budget[0] > NODE_BUDGET:
            raise RuntimeError("node budget exceeded")

        if terminal():
            return evaluate(player), None

        moves = legal_moves()

        # Resolve all available captures, and continue capture chains, even
        # when the nominal depth limit has been reached.
        capture_moves = []
        for move in moves:
            r, c = move
            adjacent = edge_to_boxes.get(move, ())
            if any(b[br][bc] == "" and box_count(br, bc) == 3
                   for br, bc in adjacent):
                capture_moves.append(move)

        if depth <= 0 and not capture_moves:
            return evaluate(player), None

        if capture_moves:
            candidates = capture_moves
        else:
            candidates = moves

        best_move = None
        best_value = -INF

        # Captures first; among quiet moves, prefer moves that do not create
        # a third side on a land.
        def move_order(move):
            adjacent = edge_to_boxes.get(move, ())
            captures = sum(
                b[br][bc] == "" and box_count(br, bc) == 3
                for br, bc in adjacent
            )
            creates_three = sum(
                b[br][bc] == "" and box_count(br, bc) == 2
                for br, bc in adjacent
            )
            return (-captures, creates_three)

        candidates.sort(key=move_order)

        for move in candidates:
            captured = apply(move, player)
            next_player = player if captured else ("Y" if player == "X" else "X")
            next_depth = depth if captured else depth - 1
            child_value, _ = search(
                next_player, next_depth, -beta, -alpha, budget
            )
            value = -child_value
            undo(move, captured)

            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, value)
            if alpha >= beta:
                break

        return best_value, best_move

    # Iterative deepening preserves the best result from the last completed
    # iteration if the next one exceeds its node budget.
    depth_limit = (
        remaining_at_root
        if remaining_at_root <= ENDGAME_EXACT_FENCES
        else MAX_DEPTH
    )
    best_move = empty_edges[0]

    for depth in range(1, depth_limit + 1):
        budget = [0]
        try:
            _, move = search("X", depth, -INF, INF, budget)
        except RuntimeError:
            break
        if move is not None:
            best_move = move

    return best_move
