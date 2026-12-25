"""
Bounded alpha-beta player for BhumiDosshu.

Call myHeuristic(board) on X's turn. The function always returns a legal
empty fence slot. Search is exact if a full-depth iteration finishes within
the node budget; otherwise it uses the last completed iteration. Consequently,
the heuristic cannot guarantee a win or draw against every opponent.
"""

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 26

# Give each fence a fixed bit in a 45-bit integer.
SLOTS = [
    (r, c)
    for r in range(7)
    for c in range(13)
    if (r + c) % 2 == 1
]
SLOT_INDEX = {slot: i for i, slot in enumerate(SLOTS)}
FULL_MASK = (1 << len(SLOTS)) - 1

BOX_MASKS = []
EDGE_BOXES = [[] for _ in SLOTS]
for r in (1, 3, 5):
    for c in (1, 3, 5, 7, 9, 11):
        edges = [
            SLOT_INDEX[(r - 1, c)],
            SLOT_INDEX[(r + 1, c)],
            SLOT_INDEX[(r, c - 1)],
            SLOT_INDEX[(r, c + 1)],
        ]
        box_index = len(BOX_MASKS)
        box_mask = 0
        for edge in edges:
            box_mask |= 1 << edge
            EDGE_BOXES[edge].append(box_index)
        BOX_MASKS.append(box_mask)


class _BudgetExceeded(Exception):
    pass


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    mask = 0
    for i, (r, c) in enumerate(SLOTS):
        if board[r][c] != "":
            mask |= 1 << i

    score = sum(
        1 if board[r][c] == "X" else -1 if board[r][c] == "Y" else 0
        for r in (1, 3, 5)
        for c in (1, 3, 5, 7, 9, 11)
    )
    remaining = len(SLOTS) - mask.bit_count()
    if remaining == 0:
        raise ValueError("myHeuristic requires at least one empty fence slot")

    def moves_for(position):
        """Return (edge, captures, newly endangered boxes) for each move."""
        counts = [(position & box).bit_count() for box in BOX_MASKS]
        moves = []
        free = FULL_MASK ^ position
        while free:
            bit = free & -free
            free ^= bit
            edge = bit.bit_length() - 1
            captures = sum(counts[b] == 3 for b in EDGE_BOXES[edge])
            danger = sum(counts[b] == 2 for b in EDGE_BOXES[edge])
            moves.append((edge, captures, danger))
        return moves

    def static_value(position, difference, player):
        # Score is measured in hundredths of a box. This estimate is only
        # used at cutoffs; completed games use their exact final score.
        counts = [(position & box).bit_count() for box in BOX_MASKS]
        threats = sum(count == 3 for count in counts)
        safe = any(captures == 0 and danger == 0
                   for _, captures, danger in moves_for(position))
        value = 100 * difference
        if threats:
            value += player * min(threats, 3) * 35
        elif not safe:
            # The player to move must open a box or chain.
            value -= player * 25
        return value

    # Establish a legal fallback even if the first iteration runs out of time.
    root_moves = moves_for(mask)
    root_moves.sort(key=lambda m: (-m[1], m[2], m[0]))
    best_edge = root_moves[0][0]

    max_depth = remaining if remaining <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH

    for iteration_depth in range(1, max_depth + 1):
        nodes = [0]
        # Entries are (value, bound type). Bounds are relative to the
        # original alpha-beta window for the position.
        table = {}

        def search(position, difference, player, depth, alpha, beta):
            nodes[0] += 1
            if nodes[0] > NODE_BUDGET:
                raise _BudgetExceeded

            if position == FULL_MASK:
                return 100 * difference

            key = (position, difference, player, depth)
            original_alpha, original_beta = alpha, beta
            cached = table.get(key)
            if cached is not None:
                value, bound = cached
                if bound == 0:
                    return value
                if bound == 1:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value

            moves = moves_for(position)
            has_capture = any(captures for _, captures, _ in moves)
            # Resolve enclosure decisions even at the nominal horizon,
            # including moves that concede an available enclosure.
            if depth <= 0 and not has_capture:
                return static_value(position, difference, player)

            moves.sort(key=lambda m: (-m[1], m[2], m[0]))
            value = -10_000 if player == 1 else 10_000

            for edge, captures, danger in moves:
                next_position = position | (1 << edge)
                next_difference = difference + player * captures
                next_player = player if captures else -player
                # A capture that creates no new three-sided box costs no
                # depth. The position still advances, so recursion terminates.
                next_depth = depth if captures and danger == 0 else depth - 1
                child = search(
                    next_position, next_difference, next_player,
                    next_depth, alpha, beta
                )
                if player == 1:
                    value = max(value, child)
                    alpha = max(alpha, value)
                else:
                    value = min(value, child)
                    beta = min(beta, value)
                if alpha >= beta:
                    break

            bound = -1 if value <= original_alpha else 1 if value >= original_beta else 0
            table[key] = (value, bound)
            return value

        try:
            iteration_best = None
            iteration_value = -10_000
            alpha = -10_000
            beta = 10_000

            # Try the previous iteration's best move first.
            ordered = sorted(
                root_moves,
                key=lambda m: (m[0] != best_edge, -m[1], m[2], m[0])
            )
            for edge, captures, danger in ordered:
                child_depth = (
                    iteration_depth
                    if captures and danger == 0
                    else iteration_depth - 1
                )
                value = search(
                    mask | (1 << edge),
                    score + captures,
                    1 if captures else -1,
                    child_depth,
                    alpha,
                    beta,
                )
                if value > iteration_value:
                    iteration_value = value
                    iteration_best = edge
                alpha = max(alpha, iteration_value)

            best_edge = iteration_best
        except _BudgetExceeded:
            # Do not use a partially searched iteration.
            break

    return SLOTS[best_edge]
