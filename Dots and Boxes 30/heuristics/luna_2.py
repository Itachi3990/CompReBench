from functools import lru_cache

ROWS = 9
COLS = 11
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Return an unplanted fence as (row, col). X maximizes the final score
    (X lands minus Y lands); Y minimizes it. Extra turns are modeled as
    consecutive moves by the same player whenever a move claims land.
    """

    # Represent each land by the bitmask of its four fences.
    boxes = []
    edge_cells = []
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            cells = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            boxes.append(cells)
            edge_cells.extend(cells)

    fence_cells = list(dict.fromkeys(edge_cells))
    fence_index = {cell: i for i, cell in enumerate(fence_cells)}
    box_edges = [
        tuple(fence_index[cell] for cell in cells) for cells in boxes
    ]
    edge_boxes = [[] for _ in fence_cells]
    for bi, edges in enumerate(box_edges):
        for ei in edges:
            edge_boxes[ei].append(bi)

    full_mask = (1 << len(fence_cells)) - 1
    initial_mask = 0
    for i, (r, c) in enumerate(fence_cells):
        if board[r][c] in ("w", "3"):
            initial_mask |= 1 << i

    x_score = sum(board[r][c] == "X" for r in range(1, ROWS, 2)
                  for c in range(1, COLS, 2))
    y_score = sum(board[r][c] == "Y" for r in range(1, ROWS, 2)
                  for c in range(1, COLS, 2))

    remaining = len(fence_cells) - initial_mask.bit_count()
    if remaining == 0:
        raise ValueError("No unplanted fence remains.")

    # Cached box edge masks make move scoring inexpensive.
    box_masks = [sum(1 << e for e in edges) for edges in box_edges]

    def legal_moves(mask):
        free = full_mask ^ mask
        while free:
            bit = free & -free
            yield bit.bit_length() - 1
            free ^= bit

    def completed_by(mask, ei):
        new_mask = mask | (1 << ei)
        count = 0
        for bi in edge_boxes[ei]:
            if (box_masks[bi] & new_mask) == box_masks[bi]:
                count += 1
        return count

    def safe_moves(mask):
        """Moves that do not leave a three-sided box."""
        for ei in legal_moves(mask):
            new_mask = mask | (1 << ei)
            if all((bm & new_mask).bit_count() != 3 for bm in box_masks):
                yield ei

    # Negamax value is the eventual X-minus-Y score, from the current
    # player's perspective. Extra-turn moves retain the same perspective.
    nodes = 0
    aborted = False

    def evaluate(mask, x, y, player):
        # Static score with a modest preference for avoiding immediate gifts.
        value = x - y
        danger = 0
        for bm in box_masks:
            if (bm & mask).bit_count() == 3:
                danger += 1
        return value if player == 1 else -value, danger

    def search(mask, x, y, player, depth, alpha, beta):
        nonlocal nodes, aborted
        nodes += 1
        if nodes > NODE_BUDGET:
            aborted = True
            return 0

        if mask == full_mask:
            score = x - y
            return score if player == 1 else -score

        moves = list(legal_moves(mask))
        captures = [(ei, completed_by(mask, ei)) for ei in moves]
        captures = [(ei, n) for ei, n in captures if n]

        # A capture keeps the mover's turn. Search forced captures even at
        # the horizon, and allow choices among captures to resolve chains.
        if depth <= 0 and not captures:
            val, _ = evaluate(mask, x, y, player)
            return val

        if captures:
            ordered = sorted(captures, key=lambda item: item[1], reverse=True)
            best = -10**9
            for ei, gain in ordered:
                child = mask | (1 << ei)
                if player == 1:
                    value = search(child, x + gain, y, player,
                                   max(0, depth - 1), alpha, beta)
                else:
                    value = search(child, x, y + gain, player,
                                   max(0, depth - 1), alpha, beta)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta or aborted:
                    break
            return best

        # No capture: the turn passes. Prefer safe moves; if none exist,
        # every move necessarily gives the opponent a capture.
        candidates = list(safe_moves(mask))
        if not candidates:
            candidates = moves
        best = -10**9
        for ei in candidates:
            value = -search(mask | (1 << ei), x, y, -player,
                            depth - 1, -beta, -alpha)
            best = max(best, value)
            alpha = max(alpha, best)
            if alpha >= beta or aborted:
                break
        return best

    root_moves = list(legal_moves(initial_mask))
    # Stable fallback: prefer a safe move, otherwise the least damaging
    # available move.
    safe_root = list(safe_moves(initial_mask))
    fallback_pool = safe_root if safe_root else root_moves
    fallback = min(
        fallback_pool,
        key=lambda ei: completed_by(initial_mask, ei)
    )

    depth_limit = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH
    best_move = fallback

    for depth in range(1, depth_limit + 1):
        nodes = 0
        aborted = False
        alpha = -10**9
        best_value = -10**9
        iteration_best = fallback

        # Captures first; otherwise safe moves first.
        ordered = sorted(
            root_moves,
            key=lambda ei: (
                completed_by(initial_mask, ei) > 0,
                completed_by(initial_mask, ei)
            ),
            reverse=True,
        )
        if not any(completed_by(initial_mask, ei) for ei in ordered):
            ordered = safe_root if safe_root else ordered

        for ei in ordered:
            gain = completed_by(initial_mask, ei)
            child = initial_mask | (1 << ei)
            if gain:
                value = search(child, x_score + gain, y_score, 1,
                               max(0, depth - 1), alpha, 10**9)
            else:
                value = -search(child, x_score, y_score, -1,
                                depth - 1, -10**9, -alpha)
            if value > best_value:
                best_value, iteration_best = value, ei
            alpha = max(alpha, best_value)
            if aborted:
                break

        # Discard incomplete iterations, retaining the last completed choice.
        if aborted:
            break
        best_move = iteration_best

    return fence_cells[best_move]
