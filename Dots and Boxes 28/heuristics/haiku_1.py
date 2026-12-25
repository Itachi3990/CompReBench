# BhumiDosshu heuristic for player 'X'.
# Iterative-deepening alpha-beta search with a per-depth node budget.
# Score scale: terminal wins/draws/losses are ordered above any margin,
# and leaves cut off by depth use the land-count margin (X - Y).

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 26

ROWS, COLS = 7, 13
INF = 10 ** 9
WIN_BASE = 1000

# Land centres (odd row, odd col).
LANDS = [(r, c) for r in (1, 3, 5) for c in range(1, COLS - 1, 2)]

# Fence slots: (row + col) odd.
SLOTS = [(r, c) for r in range(ROWS) for c in range(COLS) if (r + c) % 2 == 1]


def _land_slots(r, c):
    return [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]


LAND_SLOTS = {L: _land_slots(*L) for L in LANDS}

# For each slot, the lands it borders (1 or 2 of them).
SLOT_LANDS = {s: [] for s in SLOTS}
for _L in LANDS:
    for _s in LAND_SLOTS[_L]:
        SLOT_LANDS[_s].append(_L)


class _Abort(Exception):
    pass


class _Search:
    def __init__(self, planted, cnt, owner):
        self.planted = planted      # set of planted slots
        self.cnt = cnt              # land -> number of planted sides
        self.owner = owner          # land -> 'X' / 'Y' / None
        self.nodes = 0
        self.budget = NODE_BUDGET

    def diff(self):
        x = 0
        y = 0
        for v in self.owner.values():
            if v == 'X':
                x += 1
            elif v == 'Y':
                y += 1
        return x - y

    def terminal(self):
        d = self.diff()
        if d > 0:
            return WIN_BASE + d
        if d < 0:
            return -WIN_BASE + d
        return 0

    def play(self, s, p):
        self.planted.add(s)
        done = []
        for L in SLOT_LANDS[s]:
            self.cnt[L] += 1
            if self.cnt[L] == 4:
                self.owner[L] = p
                done.append(L)
        return done

    def unplay(self, s, done):
        for L in SLOT_LANDS[s]:
            self.cnt[L] -= 1
        for L in done:
            self.owner[L] = None
        self.planted.discard(s)

    def completes(self, s):
        return any(self.cnt[L] == 3 for L in SLOT_LANDS[s])

    def creates_three(self, s):
        return any(self.cnt[L] == 2 for L in SLOT_LANDS[s])

    def search(self, p, depth, alpha, beta):
        self.nodes += 1
        if self.nodes > self.budget:
            raise _Abort()

        unplanted = [s for s in SLOTS if s not in self.planted]
        if not unplanted:
            return self.terminal()

        caps = [s for s in unplanted if self.completes(s)]

        if depth <= 0:
            # Quiescence: only forced land captures are extended.
            stand = self.diff()
            if not caps:
                return stand
            moves = caps
            best = stand
        else:
            safe = [s for s in unplanted
                    if not self.completes(s) and not self.creates_three(s)]
            risky = [s for s in unplanted
                     if not self.completes(s) and self.creates_three(s)]
            moves = caps + safe + risky
            best = -INF if p == 'X' else INF

        maximizing = (p == 'X')
        for s in moves:
            done = self.play(s, p)
            if done:
                # Completing a land grants an extra move, no depth cost.
                v = self.search(p, depth, alpha, beta)
            else:
                v = self.search('Y' if p == 'X' else 'X', depth - 1, alpha, beta)
            self.unplay(s, done)

            if maximizing:
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
            else:
                if v < best:
                    best = v
                if best < beta:
                    beta = best
            if alpha >= beta:
                break
        return best


def _fallback(unplanted, cnt):
    caps = [s for s in unplanted
            if any(cnt[L] == 3 for L in SLOT_LANDS[s])]
    if caps:
        return caps[0]
    safe = [s for s in unplanted
            if not any(cnt[L] == 2 for L in SLOT_LANDS[s])]
    if safe:
        return safe[0]
    return unplanted[0]


def myHeuristic(board):
    planted = set()
    for (r, c) in SLOTS:
        if board[r][c] != '':
            planted.add((r, c))

    owner = {}
    cnt = {}
    for L in LANDS:
        r, c = L
        v = board[r][c]
        owner[L] = v if v in ('X', 'Y') else None
        cnt[L] = sum(1 for s in LAND_SLOTS[L] if s in planted)

    unplanted = [s for s in SLOTS if s not in planted]
    best_move = _fallback(unplanted, cnt)

    remaining = len(unplanted)
    if remaining <= ENDGAME_EXACT_FENCES:
        max_depth = remaining
    else:
        max_depth = MAX_SEARCH_DEPTH

    # Root move ordering: captures, then safe moves, then risky moves.
    caps = [s for s in unplanted if any(cnt[L] == 3 for L in SLOT_LANDS[s])]
    safe = [s for s in unplanted
            if s not in caps and not any(cnt[L] == 2 for L in SLOT_LANDS[s])]
    risky = [s for s in unplanted if s not in caps and s not in safe]
    order = caps + safe + risky

    for d in range(1, max_depth + 1):
        # Fresh copies each depth so an aborted iteration leaves no residue.
        srch = _Search(set(planted), dict(cnt), dict(owner))
        try:
            alpha = -INF
            cur_best = None
            cur_val = -INF
            for s in order:
                done = srch.play(s, 'X')
                if done:
                    v = srch.search('X', d, alpha, INF)
                else:
                    v = srch.search('Y', d - 1, alpha, INF)
                srch.unplay(s, done)
                if cur_best is None or v > cur_val:
                    cur_val = v
                    cur_best = s
                if cur_val > alpha:
                    alpha = cur_val
            if cur_best is not None:
                best_move = cur_best
                order = [best_move] + [s for s in order if s != best_move]
        except _Abort:
            break

    return best_move
