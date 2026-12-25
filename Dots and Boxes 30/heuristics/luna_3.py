from functools import lru_cache

ROWS = 9
COLS = 11
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20
INF = 10**9


def _prepare(board):
    # Represent each unclaimed land by a four-bit fence mask.
    # Fence IDs are shared by adjacent lands, so moves update all affected lands.
    masks = []
    fence_cells = []
    fence_to_boxes = {}

    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 1 and board[r][c] == "":
                fence_cells.append((r, c))

    fence_id = {cell: i for i, cell in enumerate(fence_cells)}
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            if board[r][c] != "":
                continue
            sides = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            mask = 0
            for bit, cell in enumerate(sides):
                if board[cell[0]][cell[1]] != "":
                    mask |= 1 << bit
                else:
                    fid = fence_id[cell]
                    fence_to_boxes.setdefault(fid, []).append((len(masks), bit))
            masks.append(mask)

    # Rebuild incidences using compact box indices.
    incidences = [[] for _ in fence_cells]
    box_masks = []
    box_index = {}
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            if board[r][c] == "":
                box_index[(r, c)] = len(box_masks)
                box_masks.append(0)

    for (r, c), bi in box_index.items():
        sides = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        mask = 0
        for bit, cell in enumerate(sides):
            if board[cell[0]][cell[1]] != "":
                mask |= 1 << bit
            else:
                fid = fence_id[cell]
                mask |= 0  # The bit is set when this move is played.
                incidences[fid].append((bi, bit))
        box_masks.append(mask)

    # The loop above appended masks twice; use the correctly indexed values.
    box_masks = []
    for (r, c), bi in box_index.items():
        sides = ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        mask = 0
        for bit, cell in enumerate(sides):
            if board[cell[0]][cell[1]] != "":
                mask |= 1 << bit
        box_masks.append(mask)

    return fence_cells, incidences, tuple(box_masks)


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    fence_cells, incidences, start_masks = _prepare(board)
    n_fences = len(fence_cells)
    if n_fences == 0:
        raise ValueError("No legal fence remains")

    # Search scores are from X's perspective. A completed box is scored
    # immediately, and the player keeps moving after scoring at least one.
    budget = NODE_BUDGET
    root_depth = n_fences if n_fences <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH
    root_depth = min(root_depth, n_fences)

    def terminal_score(score):
        return score * 10000

    def evaluate(masks, score):
        # Prefer claimed material; mildly penalize leaving easy gifts.
        value = score * 10000
        for m in masks:
            sides = m.bit_count()
            if sides == 3:
                value -= 35
            elif sides == 2:
                value -= 3
        return value

    def solve_root(depth, node_limit):
        nodes = 0
        aborted = False

        @lru_cache(maxsize=None)
        def search(masks, remaining, turn, depth_left):
            nonlocal nodes, aborted
            nodes += 1
            if nodes > node_limit:
                aborted = True
                return 0

            if remaining == 0:
                return 0

            # At the root, score is tracked outside the cache; below, use
            # relative score (+ for X, - for Y).
            if depth_left <= 0 and not any(m.bit_count() == 3 for m in masks):
                return evaluate(masks, 0)

            best = -INF if turn == 1 else INF
            legal_found = False
            for fid in range(n_fences):
                if fid in used:
                    continue
                used.add(fid)
                new_masks = list(masks)
                captured = 0
                for bi, bit in incidences[fid]:
                    if not (new_masks[bi] >> bit) & 1:
                        new_masks[bi] |= 1 << bit
                        if new_masks[bi].bit_count() == 4:
                            captured += 1
                # A move is legal even if it captures nothing.
                legal_found = True
                next_turn = turn if captured else -turn
                next_depth = depth_left - (0 if captured else 1)
                child = search(tuple(new_masks), remaining - 1, next_turn, next_depth)
                value = child + turn * captured * 10000
                used.remove(fid)
                if turn == 1:
                    if value > best:
                        best = value
                elif value < best:
                    best = value
                if aborted:
                    return 0

            return best if legal_found else 0

        # Use a mutable set to represent fences already selected along a path.
        # Each root candidate gets its own traversal state.
        best_move = 0
        best_value = -INF
        used = set()

        for fid in range(n_fences):
            used.add(fid)
            new_masks = list(start_masks)
            captured = 0
            for bi, bit in incidences[fid]:
                if not (new_masks[bi] >> bit) & 1:
                    new_masks[bi] |= 1 << bit
                    if new_masks[bi].bit_count() == 4:
                        captured += 1

            if captured:
                value = captured * 10000 + search(
                    tuple(new_masks), n_fences - 1, 1, depth
                )
            else:
                value = search(tuple(new_masks), n_fences - 1, -1, depth - 1)
            used.remove(fid)

            if value > best_value:
                best_value = value
                best_move = fid
            if aborted:
                return None

        return best_move

    chosen = None
    for depth in range(1, root_depth + 1):
        candidate = solve_root(depth, NODE_BUDGET)
        if candidate is None:
            break
        chosen = candidate

    if chosen is None:
        # Safe fallback: avoid creating a three-sided land if possible.
        best_key = None
        for fid in range(n_fences):
            risk = 0
            for bi, bit in incidences[fid]:
                if start_masks[bi].bit_count() == 2:
                    risk += 1
                elif start_masks[bi].bit_count() == 3:
                    risk -= 1
            key = (risk, fid)
            if best_key is None or key < best_key:
                best_key = key
                chosen = fid

    return fence_cells[chosen]
