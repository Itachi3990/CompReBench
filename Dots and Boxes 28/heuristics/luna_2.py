def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose a fence using iterative-deepening alpha-beta search.

    The supplied board has 3 rows by 6 columns of lands (18 total), as
    implied by its 7x13 dimensions. Scores are evaluated as X's land count
    minus Y's. Extra moves are modeled by keeping the same player after a
    fence claims land.
    """
    ROWS, COLS = 3, 6
    MAX_DEPTH = 10
    NODE_BUDGET = 50_000
    EXACT_FENCES = 26

    # Each land has four edges: top, bottom, left, right.
    edges = []
    edge_to_cells = {}
    cell_edges = []

    for r in range(ROWS):
        for c in range(COLS):
            top = (2 * r, 2 * c + 1)
            bottom = (2 * r + 2, 2 * c + 1)
            left = (2 * r + 1, 2 * c)
            right = (2 * r + 1, 2 * c + 2)
            cell_edges.append((top, bottom, left, right))
            for edge in (top, bottom, left, right):
                if edge not in edge_to_cells:
                    edge_to_cells[edge] = len(edges)
                    edges.append(edge)

    adjacent = [[] for _ in edges]
    for ci, cell in enumerate(cell_edges):
        for edge in cell:
            adjacent[edge_to_cells[edge]].append(ci)

    n_edges = len(edges)
    n_cells = ROWS * COLS
    full_mask = (1 << n_edges) - 1
    cell_edge_ids = [
        tuple(edge_to_cells[e] for e in cell) for cell in cell_edges
    ]

    mask = 0
    owners = [0] * n_cells  # 0 unclaimed, 1 X, -1 Y
    x_score = y_score = 0

    for ei, (r, c) in enumerate(edges):
        value = board[r][c]
        if value != "":
            mask |= 1 << ei

    for ci in range(n_cells):
        r, c = 2 * (ci // COLS) + 1, 2 * (ci % COLS) + 1
        value = board[r][c]
        if value == "X":
            owners[ci] = 1
            x_score += 1
        elif value == "Y":
            owners[ci] = -1
            y_score += 1

    # Cache cell edge counts for a given fence mask.
    nodes = 0
    exhausted = False

    def counts_for(position):
        return [sum((position >> e) & 1 for e in cell) for cell in cell_edge_ids]

    def evaluate(position, x_points, y_points):
        # Remaining cells with 0-2 edges are not immediately claimable.
        # Their value is uncertain, so retain a conservative score estimate.
        counts = counts_for(position)
        score = x_points - y_points
        for count, owner in zip(counts, owners):
            if owner == 0 and count <= 2:
                score += 0.0
        return score

    def search(position, x_points, y_points, player, depth, alpha, beta):
        nonlocal nodes, exhausted
        nodes += 1
        if nodes > NODE_BUDGET:
            exhausted = True
            return evaluate(position, x_points, y_points)

        if position == full_mask:
            return x_points - y_points

        counts = counts_for(position)
        legal = [i for i in range(n_edges) if not (position >> i) & 1]

        # Order moves: immediate claims first, then moves that avoid giving
        # the opponent a chain of easy captures.
        scored_moves = []
        for ei in legal:
            made = []
            for ci in adjacent[ei]:
                if owners[ci] == 0 and counts[ci] == 3:
                    made.append(ci)
            scored_moves.append((ei, made))
        scored_moves.sort(key=lambda item: len(item[1]), reverse=True)

        # At depth zero, resolve capture sequences fully; otherwise use the
        # static score once no immediate capture is available.
        has_capture = any(made for _, made in scored_moves)
        if depth <= 0 and not has_capture:
            return evaluate(position, x_points, y_points)

        best = float("-inf") if player == 1 else float("inf")
        for ei, made in scored_moves:
            new_position = position | (1 << ei)
            nx, ny = x_points, y_points
            if made:
                for ci in made:
                    owners[ci] = player
                if player == 1:
                    nx += len(made)
                else:
                    ny += len(made)

            next_player = player if made else -player
            next_depth = depth if made else depth - 1
            value = search(new_position, nx, ny, next_player,
                           next_depth, alpha, beta)

            if made:
                for ci in made:
                    owners[ci] = 0

            if player == 1:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if beta <= alpha or exhausted:
                break
        return best

    remaining = n_edges - mask.bit_count()
    depth_limit = remaining if remaining <= EXACT_FENCES else MAX_DEPTH

    legal_root = [i for i in range(n_edges) if not (mask >> i) & 1]
    if not legal_root:
        return (0, 1)

    best_move = legal_root[0]
    # Prefer a safe legal fallback if an iteration exceeds its budget.
    best_value = float("-inf")

    for depth in range(1, depth_limit + 1):
        nodes = 0
        exhausted = False
        iteration_best = best_move
        iteration_value = float("-inf")

        root_counts = counts_for(mask)
        root_moves = []
        for ei in legal_root:
            claims = sum(
                1 for ci in adjacent[ei]
                if owners[ci] == 0 and root_counts[ci] == 3
            )
            root_moves.append((ei, claims))
        root_moves.sort(key=lambda item: item[1], reverse=True)

        alpha = float("-inf")
        for ei, claims in root_moves:
            new_position = mask | (1 << ei)
            nx, ny = x_score, y_score
            changed = []
            for ci in adjacent[ei]:
                if owners[ci] == 0 and root_counts[ci] == 3:
                    owners[ci] = 1
                    changed.append(ci)
            nx += len(changed)

            value = search(new_position, nx, y_score,
                           1 if changed else -1,
                           depth if changed else depth - 1,
                           alpha, float("inf"))

            for ci in changed:
                owners[ci] = 0

            if value > iteration_value:
                iteration_value, iteration_best = value, ei
            alpha = max(alpha, iteration_value)
            if exhausted:
                break

        if exhausted:
            break
        best_move, best_value = iteration_best, iteration_value
        if abs(best_value) >= n_cells:
            break

    return edges[best_move]
