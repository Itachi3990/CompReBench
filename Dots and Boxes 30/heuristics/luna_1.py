from functools import lru_cache

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20

ROWS = 9
COLS = 11
LAND_ROWS = 4
LAND_COLS = 5


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an X move using bounded, extra-turn-aware alpha-beta search."""

    # Each land is represented by its four fence-slot indices.
    edge_cells = []
    edge_to_boxes = {}
    box_edges = []

    for br in range(LAND_ROWS):
        for bc in range(LAND_COLS):
            r, c = 2 * br + 1, 2 * bc + 1
            edges = (
                (r - 1, c),  # top
                (r + 1, c),  # bottom
                (r, c - 1),  # left
                (r, c + 1),  # right
            )
            box_id = br * LAND_COLS + bc
            box_edges.append(edges)
            for edge in edges:
                edge_to_boxes.setdefault(edge, []).append(box_id)

    edge_cells = list(edge_to_boxes)
    edge_index = {edge: i for i, edge in enumerate(edge_cells)}
    box_edge_ids = [tuple(edge_index[e] for e in edges) for edges in box_edges]
    edge_boxes = [tuple(edge_to_boxes[e]) for e in edge_cells]

    occupied = 0
    owners = [0] * (LAND_ROWS * LAND_COLS)  # 0 unclaimed, 1 X, -1 Y
    x_score = y_score = 0

    for i, (r, c) in enumerate(edge_cells):
        if board[r][c] != "":
            occupied |= 1 << i

    for br in range(LAND_ROWS):
        for bc in range(LAND_COLS):
            r, c = 2 * br + 1, 2 * bc + 1
            owner = board[r][c]
            box_id = br * LAND_COLS + bc
            if owner == "X":
                owners[box_id] = 1
                x_score += 1
            elif owner == "Y":
                owners[box_id] = -1
                y_score += 1

    remaining = len(edge_cells) - occupied.bit_count()
    root_limit = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH

    def box_counts(mask):
        counts = []
        for edges in box_edge_ids:
            counts.append(sum((mask >> e) & 1 for e in edges))
        return counts

    def immediate_moves(mask):
        """Return (edge, boxes completed) for every scoring move."""
        counts = box_counts(mask)
        result = []
        for e in range(len(edge_cells)):
            if (mask >> e) & 1:
                continue
            made = tuple(b for b in edge_boxes[e] if counts[b] == 3)
            if made:
                result.append((e, made))
        return result

    def potential(mask):
        """Small tie-breaker favoring safe positions without overriding score."""
        counts = box_counts(mask)
        value = 0
        for n in counts:
            if n == 0:
                value += 2
            elif n == 1:
                value += 1
            elif n == 2:
                value -= 2
            elif n == 3:
                value -= 5
        return value

    nodes = 0
    aborted = False

    def search(mask, diff, turn, depth, alpha, beta, root=False):
        nonlocal nodes, aborted
        nodes += 1
        if nodes > NODE_BUDGET:
            aborted = True
            return 0, None

        left = len(edge_cells) - mask.bit_count()
        if left == 0:
            return diff, None

        scoring = immediate_moves(mask)

        # Resolve all scoring continuations, including beyond the nominal depth.
        if scoring:
            best_value = -10**9 if turn == 1 else 10**9
            best_edge = None
            for edge, made in scoring:
                new_mask = mask | (1 << edge)
                new_diff = diff + turn * len(made)
                value, _ = search(new_mask, new_diff, turn, depth, alpha, beta)
                if aborted:
                    return 0, None
                if turn == 1:
                    if value > best_value:
                        best_value, best_edge = value, edge
                    alpha = max(alpha, best_value)
                else:
                    if value < best_value:
                        best_value, best_edge = value, edge
                    beta = min(beta, best_value)
                if beta <= alpha:
                    break
            return best_value, best_edge

        if depth <= 0:
            # No immediate captures: a quiet move changes who moves next.
            return diff + turn * potential(mask) * 0.001, None

        legal = [e for e in range(len(edge_cells)) if not (mask >> e) & 1]
        # Try moves that leave fewer easy captures for the opponent.
        def order_key(e):
            new_mask = mask | (1 << e)
            counts = box_counts(new_mask)
            danger = sum(1 for b in edge_boxes[e] if counts[b] == 3)
            return danger, e

        legal.sort(key=order_key)
        best_value = -10**9 if turn == 1 else 10**9
        best_edge = None

        for edge in legal:
            new_mask = mask | (1 << edge)
            value, _ = search(new_mask, diff, -turn, depth - 1,
                              alpha, beta)
            if aborted:
                return 0, None
            if turn == 1:
                if value > best_value:
                    best_value, best_edge = value, edge
                alpha = max(alpha, best_value)
            else:
                if value < best_value:
                    best_value, best_edge = value, edge
                beta = min(beta, best_value)
            if beta <= alpha:
                break

        return best_value, best_edge

    fallback = next(i for i in range(len(edge_cells)) if not (occupied >> i) & 1)
    chosen = fallback

    for depth in range(1, root_limit + 1):
        nodes = 0
        aborted = False
        _, move = search(occupied, x_score - y_score, 1, depth,
                         -10**9, 10**9, root=True)
        if aborted:
            break
        if move is not None:
            chosen = move

    return edge_cells[chosen]
