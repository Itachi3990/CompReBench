# BhumiDosshu heuristic for player 'X'.
#
# Board: 9x11 grid. Fence slots are cells with (r + c) odd (49 total).
# Lands are cells with r and c both odd (20 total, a 4x5 arrangement).
#
# Search model:
#   * A state is a 49-bit mask of planted fences (lands are derived from it).
#   * Completing one or more lands with a fence gives the same player an
#     extra move (no depth cost). Other moves cost one unit of depth.
#   * Values are "future X land count minus future Y land count", so the
#     search maximises X's margin. Maximising the margin also favours
#     winning over drawing over losing, because the sign of the final
#     difference decides the result.
#   * Iterative deepening (up to MAX_SEARCH_DEPTH, or the number of remaining
#     fences once <= ENDGAME_EXACT_FENCES remain) with a node budget per depth.
#     An iteration that exceeds the budget is discarded.
#   * Leaf evaluation: lands with three fences planted are immediately
#     claimable by whoever is to move, so they are counted for the side to move.

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20

ROWS, COLS = 9, 11
SLOTS = [(r, c) for r in range(ROWS) for c in range(COLS) if (r + c) % 2 == 1]
SLOT_INDEX = {s: i for i, s in enumerate(SLOTS)}
NSLOTS = len(SLOTS)  # 49
FULL = (1 << NSLOTS) - 1

LANDS = [(r, c) for r in range(1, ROWS, 2) for c in range(1, COLS, 2)]
LAND_MASK = []
for (r, c) in LANDS:
    m = 0
    for s in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        m |= 1 << SLOT_INDEX[s]
    LAND_MASK.append(m)

SLOT_LANDS = [[] for _ in range(NSLOTS)]
for li, lm in enumerate(LAND_MASK):
    for i in range(NSLOTS):
        if (lm >> i) & 1:
            SLOT_LANDS[i].append(li)

INF = float("inf")


def popc(x):
    return bin(x).count("1")


def board_to_mask(board):
    mask = 0
    for i, (r, c) in enumerate(SLOTS):
        if board[r][c] in ("w", "3"):
            mask |= 1 << i
    return mask


def play(mask, i):
    """Plant fence i. Returns (new_mask, number_of_lands_completed)."""
    new = mask | (1 << i)
    gain = 0
    for li in SLOT_LANDS[i]:
        lm = LAND_MASK[li]
        if (new & lm) == lm and (mask & lm) != lm:
            gain += 1
    return new, gain


def leaf_eval(mask, turn):
    """Count lands with three sides planted: the side to move can claim them."""
    c3 = 0
    for lm in LAND_MASK:
        if popc(mask & lm) == 3:
            c3 += 1
    return c3 if turn == "X" else -c3


def ordered_moves(mask):
    moves = []
    for i in range(NSLOTS):
        if (mask >> i) & 1:
            continue
        new, gain = play(mask, i)
        if gain > 0:
            prio = 0
        else:
            creates3 = 0
            for li in SLOT_LANDS[i]:
                lm = LAND_MASK[li]
                if popc(new & lm) == 3:
                    creates3 += 1
            prio = 1 if creates3 == 0 else 2
        moves.append((prio, i, new, gain))
    moves.sort(key=lambda t: t[0])
    return moves


class Searcher:
    def __init__(self, budget):
        self.nodes = 0
        self.budget = budget
        self.aborted = False

    def value(self, mask, turn, depth, alpha, beta):
        """Future (X - Y) land margin from a position with `turn` to move."""
        if mask == FULL:
            return 0
        self.nodes += 1
        if self.nodes > self.budget:
            self.aborted = True
            return leaf_eval(mask, turn)
        if depth <= 0:
            return leaf_eval(mask, turn)

        other = "Y" if turn == "X" else "X"
        best = -INF if turn == "X" else INF
        for _, i, new, gain in ordered_moves(mask):
            if gain > 0:
                # Completing a land grants an extra move, costing no depth.
                child = self.value(new, turn, depth, alpha, beta)
                v = (gain if turn == "X" else -gain) + child
            else:
                child = self.value(new, other, depth - 1, alpha, beta)
                v = child
            if turn == "X":
                if v > best:
                    best = v
                alpha = max(alpha, best)
            else:
                if v < best:
                    best = v
                beta = min(beta, best)
            if beta <= alpha:
                break
            if self.aborted:
                break
        return best


def root_search(searcher, mask, depth):
    """Return the best slot index for X at the root, or None if aborted early."""
    best_i = None
    best_v = -INF
    alpha = -INF
    beta = INF
    for _, i, new, gain in ordered_moves(mask):
        if gain > 0:
            child = searcher.value(new, "X", depth, alpha, beta)
            v = gain + child
        else:
            child = searcher.value(new, "Y", depth - 1, alpha, beta)
            v = child
        if searcher.aborted:
            return None
        if v > best_v:
            best_v = v
            best_i = i
        alpha = max(alpha, best_v)
    return best_i


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    mask = board_to_mask(board)
    empties = [i for i in range(NSLOTS) if not (mask >> i) & 1]
    if not empties:
        raise ValueError("No unplanted fence available")

    best_i = empties[0]
    remaining = len(empties)
    max_depth = MAX_SEARCH_DEPTH
    if remaining <= ENDGAME_EXACT_FENCES:
        max_depth = max(MAX_SEARCH_DEPTH, remaining)

    for depth in range(1, max_depth + 1):
        s = Searcher(NODE_BUDGET)
        res = root_search(s, mask, depth)
        if s.aborted or res is None:
            break
        best_i = res

    return SLOTS[best_i]
