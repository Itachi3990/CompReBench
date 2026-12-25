# BhumiDosshu heuristic for player 'X'
# Search: iterative-deepening alpha-beta with a per-depth node budget.
# Completing a land grants the same player an extra move (no depth cost).
# Terminal score: win/draw/loss dominates (sign of land difference), then margin.

ROWS, COLS = 7, 13
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000          # visited nodes per iterative-deepening depth
ENDGAME_EXACT_FENCES = 26     # at <= 26 unplanted fences, depth = remaining fences
INF = 10 ** 9
WIN_BONUS = 1000              # dominates land margin so outcome class is prioritised

# ---------- static geometry (built once) ----------
FENCES = [(r, c) for r in range(ROWS) for c in range(COLS) if (r + c) % 2 == 1]
NF = len(FENCES)                                   # 45
FIDX = {p: i for i, p in enumerate(FENCES)}
LANDS = [(r, c) for r in range(1, ROWS, 2) for c in range(1, COLS, 2)]
NL = len(LANDS)                                    # 18
LAND_FENCES = [[FIDX[(r - 1, c)], FIDX[(r + 1, c)], FIDX[(r, c - 1)], FIDX[(r, c + 1)]]
               for (r, c) in LANDS]
LAND_MASK = [sum(1 << f for f in fs) for fs in LAND_FENCES]
FENCE_LANDS = [[] for _ in range(NF)]
for li, fs in enumerate(LAND_FENCES):
    for f in fs:
        FENCE_LANDS[f].append(li)


class BudgetExceeded(Exception):
    pass


def parse(board):
    """Convert board to (fence bitmask, land owner list: 1=X, -1=Y, 0=none)."""
    mask = 0
    for f, (r, c) in enumerate(FENCES):
        if board[r][c] not in ('', None):
            mask |= 1 << f
    owners = [0] * NL
    for li, (r, c) in enumerate(LANDS):
        if board[r][c] == 'X':
            owners[li] = 1
        elif board[r][c] == 'Y':
            owners[li] = -1
    return mask, owners


def expand(mask, owners):
    """All legal moves as (fence, completed_lands, creates_3_fenced_land)."""
    out = []
    for f in range(NF):
        if (mask >> f) & 1:
            continue
        nm = mask | (1 << f)
        comp, c3 = [], False
        for l in FENCE_LANDS[f]:
            k = bin(nm & LAND_MASK[l]).count('1')
            if k == 4 and owners[l] == 0:
                comp.append(l)
            elif k == 3 and owners[l] == 0:
                c3 = True
        out.append((f, comp, c3))
    return out


def order_key(m):
    # captures first; moves that hand the opponent a 3-fenced land last
    return (0 if m[1] else 1, 1 if m[2] else 0)


def diff(owners):
    return sum(owners)  # X lands minus Y lands


def terminal_value(owners):
    d = diff(owners)
    sign = (d > 0) - (d < 0)
    return sign * WIN_BONUS + d


def search(mask, owners, player, depth, alpha, beta, ctx):
    ctx[0] += 1
    if ctx[0] > NODE_BUDGET:
        raise BudgetExceeded()

    moves = expand(mask, owners)
    if not moves:
        return terminal_value(owners)

    caps = [m for m in moves if m[1]]
    if depth <= 0:
        # quiescence: only enclosures (they grant extra moves, no depth cost)
        if not caps:
            return diff(owners)
        moves = caps
    moves.sort(key=order_key)

    if player == 1:
        best = -INF
        for f, comp, _ in moves:
            no = owners[:]
            for l in comp:
                no[l] = player
            nm = mask | (1 << f)
            if comp:   # extra move for same player, depth not decremented
                v = search(nm, no, player, depth, alpha, beta, ctx)
            else:
                v = search(nm, no, -player, depth - 1, alpha, beta, ctx)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = INF
        for f, comp, _ in moves:
            no = owners[:]
            for l in comp:
                no[l] = player
            nm = mask | (1 << f)
            if comp:
                v = search(nm, no, player, depth, alpha, beta, ctx)
            else:
                v = search(nm, no, -player, depth - 1, alpha, beta, ctx)
            if v < best:
                best = v
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    mask, owners = parse(board)
    moves = expand(mask, owners)
    if len(moves) == 1:
        return FENCES[moves[0][0]]

    remaining = len(moves)
    if remaining <= ENDGAME_EXACT_FENCES:
        max_depth = remaining
    else:
        max_depth = MAX_SEARCH_DEPTH

    root_order = sorted(moves, key=order_key)
    best_move = root_order[0]

    for d in range(1, max_depth + 1):
        ctx = [0]
        results = []
        try:
            alpha = -INF
            cur_best, cur_val = None, -INF
            for m in root_order:
                f, comp, _ = m
                no = owners[:]
                for l in comp:
                    no[l] = 1
                nm = mask | (1 << f)
                if comp:
                    v = search(nm, no, 1, d, alpha, INF, ctx)
                else:
                    v = search(nm, no, -1, d - 1, alpha, INF, ctx)
                results.append((v, m))
                if v > cur_val:
                    cur_val, cur_best = v, m
                    alpha = max(alpha, cur_val)
        except BudgetExceeded:
            break  # discard incomplete depth, keep last completed result
        best_move = cur_best
        results.sort(key=lambda x: -x[0])
        root_order = [m for _, m in results]

    return FENCES[best_move[0]]
