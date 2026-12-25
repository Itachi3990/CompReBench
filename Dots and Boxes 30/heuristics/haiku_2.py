# BhumiDosshu heuristic for player 'X'
# Negamax (alpha-beta) with iterative deepening, node budget, quiescence on
# completing moves, and an endgame full-depth rule.
# Score = (#lands X) - (#lands Y) from the side to move's perspective.
# Maximising this difference ranks win > draw > loss.

ROWS, COLS = 9, 11
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20
INF = 10 ** 9


class _SearchAbort(Exception):
    """Raised when the per-depth node budget is exhausted."""


def _build_tables():
    fences = []          # index -> (row, col) of fence slot
    fidx = {}            # (row, col) -> index
    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 1:
                fidx[(r, c)] = len(fences)
                fences.append((r, c))

    lands = []           # index -> (row, col) of land centre
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            lands.append((r, c))

    fence_lands = [[] for _ in fences]
    land_fences = [[] for _ in lands]
    land_mask = [0] * len(lands)
    for li, (r, c) in enumerate(lands):
        for (fr, fc) in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            fi = fidx[(fr, fc)]
            land_fences[li].append(fi)
            fence_lands[fi].append(li)
            land_mask[li] |= 1 << fi
    return fences, fidx, lands, fence_lands, land_fences, land_mask


_FENCES, _FIDX, _LANDS, _FENCE_LANDS, _LAND_FENCES, _LAND_MASK = _build_tables()
_NFENCES = len(_FENCES)            # 49
_FULL = (1 << _NFENCES) - 1


def _popcount(x):
    return bin(x).count("1")


def _gen_moves(mask, owners, p):
    """
    Return legal moves as tuples (fence, completes, new_mask, new_owners),
    ordered: completing moves first, then neutral, then moves that hand the
    opponent a 3-fenced land.
    """
    scored = []
    for f in range(_NFENCES):
        if mask >> f & 1:
            continue
        nm = mask | (1 << f)
        comp = False
        creates = False
        for li in _FENCE_LANDS[f]:
            if owners[li] == 0:
                lm = _LAND_MASK[li]
                if nm & lm == lm:
                    comp = True
                elif _popcount(nm & lm) == 3:
                    creates = True
        if comp:
            score = 2
        elif creates:
            score = -1
        else:
            score = 0
        scored.append((score, f, comp, nm))

    scored.sort(key=lambda t: -t[0])  # stable sort keeps index order otherwise

    moves = []
    for _, f, comp, nm in scored:
        if comp:
            no = list(owners)
            for li in _FENCE_LANDS[f]:
                if owners[li] == 0:
                    lm = _LAND_MASK[li]
                    if nm & lm == lm:
                        no[li] = p
            moves.append((f, True, nm, tuple(no)))
        else:
            moves.append((f, False, nm, owners))
    return moves


def _static(owners, p):
    return p * sum(owners)


def _child_value(nm, no, p, comp, depth, alpha, beta, ctx):
    """Value for player p after making a move (already applied as nm/no)."""
    if comp:
        # Enclosing a land grants an extra move: same player moves again.
        return _negamax(nm, no, p, depth, alpha, beta, ctx)
    return -_negamax(nm, no, -p, depth - 1, -beta, -alpha, ctx)


def _negamax(mask, owners, p, depth, alpha, beta, ctx):
    ctx["n"] += 1
    if ctx["n"] > NODE_BUDGET:
        raise _SearchAbort()

    if mask == _FULL:
        return _static(owners, p)

    moves = _gen_moves(mask, owners, p)

    if depth <= 0:
        # Quiescence: only follow capture chains; never cut mid-enclosure.
        stand = _static(owners, p)
        caps = [m for m in moves if m[1]]
        if not caps:
            return stand
        best = stand
        for f, comp, nm, no in caps:
            if best >= beta:
                break
            v = _negamax(nm, no, p, 0, max(alpha, best), beta, ctx)
            if v > best:
                best = v
        return best

    best = -INF
    for f, comp, nm, no in moves:
        v = _child_value(nm, no, p, comp, depth, alpha, beta, ctx)
        if v > best:
            best = v
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def _search_root(mask, owners, max_depth):
    order = _gen_moves(mask, owners, 1)
    if not order:
        return None
    best_fence = order[0][0]

    for depth in range(1, max_depth + 1):
        ctx = {"n": 0}
        try:
            alpha, beta = -INF, INF
            iter_best = None
            iter_val = -INF
            for f, comp, nm, no in order:
                v = _child_value(nm, no, 1, comp, depth, alpha, beta, ctx)
                if iter_best is None or v > iter_val:
                    iter_val = v
                    iter_best = f
                if v > alpha:
                    alpha = v
        except _SearchAbort:
            break  # discard incomplete iteration, keep last full result
        best_fence = iter_best
        # Move previous best to the front for better pruning next depth.
        order.sort(key=lambda m: m[0] != iter_best)
    return best_fence


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    mask = 0
    for f, (r, c) in enumerate(_FENCES):
        if board[r][c] in ("w", "3"):
            mask |= 1 << f

    owners = []
    for (r, c) in _LANDS:
        ch = board[r][c]
        owners.append(1 if ch == "X" else -1 if ch == "Y" else 0)
    owners = tuple(owners)

    free = _NFENCES - _popcount(mask)
    if free <= ENDGAME_EXACT_FENCES:
        max_depth = free
    else:
        max_depth = MAX_SEARCH_DEPTH

    f = _search_root(mask, owners, max_depth)
    if f is None:
        # Should not happen (a legal move always exists), but be safe.
        for (r, c) in _FENCES:
            if board[r][c] == "":
                return (r, c)
        return (0, 1)
    r, c = _FENCES[f]
    return (r, c)


if __name__ == "__main__":
    # Quick self-check on an empty board.
    empty = [["" for _ in range(COLS)] for _ in range(ROWS)]
    for r in range(ROWS):
        for c in range(COLS):
            if r % 2 == 0 and c % 2 == 0:
                empty[r][c] = "l"
    print("First move:", myHeuristic(empty))
