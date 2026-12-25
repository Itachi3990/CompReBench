# BhumiDosshu heuristic for player 'X'.
# Board: 7x13 grid. Fence slots: (r+c) odd. Lands: r odd, c odd (18 lands, 45 fence slots).
# Search: iterative-deepening alpha-beta minimax over a 45-bit fence mask,
# with extra-move rule on land completion, quiescence over capturable lands,
# a transposition table, and a per-depth node budget.
# Scoring is outcome-first: win > draw > loss (terminal +WIN / 0 / -WIN).

WIN = 10000
INF = 10 ** 9
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 26

# ---------- static geometry ----------
SLOTS = [(r, c) for r in range(7) for c in range(13) if (r + c) % 2 == 1]
N_SLOTS = len(SLOTS)                      # 45
SIDX = {p: i for i, p in enumerate(SLOTS)}
FULL = (1 << N_SLOTS) - 1
LANDS = [(r, c) for r in (1, 3, 5) for c in (1, 3, 5, 7, 9, 11)]   # 18 lands
N_LANDS = len(LANDS)
LAND_MASK = []
for (r, c) in LANDS:
    m = 0
    for p in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        m |= 1 << SIDX[p]
    LAND_MASK.append(m)
SLOT_LANDS = [[k for k in range(N_LANDS) if (LAND_MASK[k] >> i) & 1]
              for i in range(N_SLOTS)]


def pc(x):
    return bin(x).count("1")


def term_value(diff):
    if diff > 0:
        return WIN
    if diff < 0:
        return -WIN
    return 0


class _Abort(Exception):
    pass


class Searcher:
    def __init__(self, budget):
        self.nodes = 0
        self.budget = budget
        self.tt = {}

    def gen(self, mask):
        """Return list of (slot_index, new_mask, gained) ordered by usefulness."""
        out = []
        for i in range(N_SLOTS):
            b = 1 << i
            if mask & b:
                continue
            nm = mask | b
            g = 0
            creates = 0
            for k in SLOT_LANDS[i]:
                L = LAND_MASK[k]
                new = nm & L
                if new == L:
                    if (mask & L) != L:
                        g += 1
                elif pc(new) == 3:
                    creates += 1  # leaves a 3-sided land for the opponent
            out.append(((-g, creates, i), i, nm, g))
        out.sort(key=lambda t: t[0])
        return [(i, nm, g) for (_, i, nm, g) in out]

    def static_eval(self, mask, diff, toX):
        three = 0
        for L in LAND_MASK:
            if pc(mask & L) == 3:
                three += 1
        e = 100 * diff + (60 * three if toX else -60 * three)
        if e > 4000:
            e = 4000
        elif e < -4000:
            e = -4000
        return e

    def search(self, mask, diff, toX, depth, alpha, beta):
        self.nodes += 1
        if self.nodes > self.budget:
            raise _Abort()
        if mask == FULL:
            return term_value(diff)

        moves = self.gen(mask)
        caps = [m for m in moves if m[2] > 0]

        if depth <= 0:
            if not caps:
                return self.static_eval(mask, diff, toX)
            cand = caps            # quiescence: only enclosures continue
        else:
            cand = moves

        key = (mask, diff, toX)
        ent = self.tt.get(key)
        if ent is not None and ent[0] >= depth:
            d0, v0, f0 = ent
            if f0 == 0:
                return v0
            if f0 == 1:
                if v0 > alpha:
                    alpha = v0
            else:
                if v0 < beta:
                    beta = v0
            if alpha >= beta:
                return v0

        oa, ob = alpha, beta
        if toX:
            best = -INF
            for (i, nm, g) in cand:
                if g > 0:
                    v = self.search(nm, diff + g, True, depth, alpha, beta)
                else:
                    v = self.search(nm, diff, False, depth - 1, alpha, beta)
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        else:
            best = INF
            for (i, nm, g) in cand:
                if g > 0:
                    v = self.search(nm, diff - g, False, depth, alpha, beta)
                else:
                    v = self.search(nm, diff, True, depth - 1, alpha, beta)
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break

        if best <= oa:
            flag = 2      # upper bound
        elif best >= ob:
            flag = 1      # lower bound
        else:
            flag = 0      # exact
        self.tt[key] = (depth, best, flag)
        return best

    def root(self, mask, diff, depth):
        """X is to move at the root. Returns (best_slot_index, value)."""
        moves = self.gen(mask)
        alpha = -INF
        best_i = None
        best_v = -INF
        for (i, nm, g) in moves:
            if g > 0:
                v = self.search(nm, diff + g, True, depth, alpha, INF)
            else:
                v = self.search(nm, diff, False, depth - 1, alpha, INF)
            if best_i is None or v > best_v:
                best_v = v
                best_i = i
            if v > alpha:
                alpha = v
        return best_i, best_v


def _parse(board):
    mask = 0
    for i, (r, c) in enumerate(SLOTS):
        if board[r][c] not in ("", None):
            mask |= 1 << i
    diff = 0  # X lands minus Y lands
    for (r, c) in LANDS:
        if board[r][c] == "X":
            diff += 1
        elif board[r][c] == "Y":
            diff -= 1
    return mask, diff


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    mask, diff = _parse(board)
    s = Searcher(NODE_BUDGET)

    # Safe fallback: first move from ordering (enclosing moves first,
    # then moves that create the fewest 3-sided lands for the opponent).
    ordered = s.gen(mask)
    best_i = ordered[0][0]

    empties = N_SLOTS - pc(mask)
    if empties <= ENDGAME_EXACT_FENCES:
        max_d = empties
    else:
        max_d = MAX_SEARCH_DEPTH

    for d in range(1, max_d + 1):
        s.nodes = 0  # budget is per iteration
        try:
            mv, val = s.root(mask, diff, d)
        except _Abort:
            break  # discard incomplete iteration, keep previous result
        if mv is not None:
            best_i = mv
        if val >= WIN:
            break  # forced win found

    r, c = SLOTS[best_i]
    return (int(r), int(c))
