# BhumiDosshu heuristic for player 'X'.
#
# Search: iterative-deepening negamax with alpha-beta pruning.
#   * Value = (X land count - Y land count) from the side-to-move's perspective.
#     Maximising the land difference favours winning, then drawing, then losing.
#   * Completing a land gives the same player an extra move (no depth consumed).
#   * Quiescence: at the depth horizon only capturing moves are searched, so the
#     search never stops in the middle of an enclosure chain.
#   * Move ordering: captures first, then "safe" moves that do not create a
#     3-fenced land for the opponent, then the rest.
#   * Node budget per iterative-deepening depth; an over-budget depth is discarded
#     and the result of the last completed depth is used.
#   * Endgame: when <= 20 fences remain, the depth limit is raised to the number
#     of remaining fences (subject to the same node budget).

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000
ENDGAME_EXACT_FENCES = 20

ROWS, COLS = 9, 11
INF = 10 ** 9


def _build_tables():
    fence_cells = [(r, c) for r in range(ROWS) for c in range(COLS) if (r + c) % 2 == 1]
    fidx = {rc: i for i, rc in enumerate(fence_cells)}
    land_cells = [(r, c) for r in range(1, ROWS, 2) for c in range(1, COLS, 2)]
    land_fences = []
    for (r, c) in land_cells:
        land_fences.append([fidx[(r - 1, c)], fidx[(r + 1, c)],
                            fidx[(r, c - 1)], fidx[(r, c + 1)]])
    fence_lands = [[] for _ in fence_cells]
    for li, fs in enumerate(land_fences):
        for f in fs:
            fence_lands[f].append(li)
    return fence_cells, fidx, land_cells, land_fences, fence_lands


FENCE_CELLS, FIDX, LAND_CELLS, LAND_FENCES, FENCE_LANDS = _build_tables()
N_FENCES = len(FENCE_CELLS)   # 49
N_LANDS = len(LAND_CELLS)     # 20


class _Budget(Exception):
    pass


class _Searcher:
    def __init__(self, planted, cnt, owner, remaining, limit):
        self.planted = planted      # list[bool], per fence
        self.cnt = cnt              # list[int], planted sides per land
        self.owner = owner          # list[int]: 0 none, 1 X, -1 Y
        self.remaining = remaining  # unplanted fence count
        self.limit = limit
        self.nodes = 0

    # ---- state mutation -------------------------------------------------
    def _play(self, f, p):
        self.planted[f] = True
        self.remaining -= 1
        done = []
        for li in FENCE_LANDS[f]:
            self.cnt[li] += 1
            if self.cnt[li] == 4:
                self.owner[li] = p
                done.append(li)
        return done

    def _undo(self, f, p, done):
        for li in done:
            self.owner[li] = 0
        for li in FENCE_LANDS[f]:
            self.cnt[li] -= 1
        self.planted[f] = False
        self.remaining += 1

    # ---- move generation / ordering --------------------------------------
    def _ordered(self):
        out = []
        for f in range(N_FENCES):
            if self.planted[f]:
                continue
            comp = 0
            creates = 0
            for li in FENCE_LANDS[f]:
                if self.cnt[li] == 3:
                    comp += 1
                elif self.cnt[li] == 2:
                    creates += 1
            if comp:
                pri = 0
            elif creates == 0:
                pri = 1
            else:
                pri = 2
            out.append((pri, -comp, f, comp))
        out.sort()
        return out

    # ---- search ---------------------------------------------------------
    def _try(self, f, p, depth, alpha, beta):
        completed = self._play(f, p)
        try:
            k = len(completed)
            if k:
                # Extra move for the same player; depth is not consumed.
                v = k + self.search(p, depth, alpha - k, beta - k)
            else:
                v = -self.search(-p, depth - 1, -beta, -alpha)
        finally:
            self._undo(f, p, completed)
        return v

    def search(self, p, depth, alpha, beta):
        self.nodes += 1
        if self.nodes > self.limit:
            raise _Budget()
        if self.remaining == 0:
            return 0
        moves = self._ordered()
        if depth <= 0:
            # Quiescence: only enclosing moves are considered at the horizon.
            moves = [m for m in moves if m[3] > 0]
            if not moves:
                return 0
        best = -INF
        for _, _, f, _ in moves:
            v = self._try(f, p, depth, alpha, beta)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def root(self, depth):
        """Return the best fence index for X (player +1) at the given depth."""
        best_f = None
        alpha = -INF
        for _, _, f, _ in self._ordered():
            v = self._try(f, 1, depth, alpha, INF)
            if best_f is None or v > alpha:
                alpha = v
                best_f = f
        return best_f


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # ---- parse the board ------------------------------------------------
    planted = [False] * N_FENCES
    for i, (r, c) in enumerate(FENCE_CELLS):
        if board[r][c] in ('w', '3'):
            planted[i] = True

    owner = [0] * N_LANDS
    for li, (r, c) in enumerate(LAND_CELLS):
        if board[r][c] == 'X':
            owner[li] = 1
        elif board[r][c] == 'Y':
            owner[li] = -1

    cnt = [0] * N_LANDS
    for li in range(N_LANDS):
        cnt[li] = sum(1 for f in LAND_FENCES[li] if planted[f])

    remaining = sum(1 for x in planted if not x)

    # Fallback: first unplanted fence (always a legal move).
    first_free = next(i for i in range(N_FENCES) if not planted[i])
    best_f = first_free

    if remaining == 0:
        r, c = FENCE_CELLS[best_f]
        return (r, c)

    max_depth = MAX_SEARCH_DEPTH
    if remaining <= ENDGAME_EXACT_FENCES:
        max_depth = remaining

    searcher = _Searcher(planted, cnt, owner, remaining, NODE_BUDGET)

    for d in range(1, max_depth + 1):
        searcher.nodes = 0
        try:
            res = searcher.root(d)
        except _Budget:
            break  # over-budget iteration is discarded; keep previous result
        if res is not None:
            best_f = res
        if d >= remaining:
            break  # fully searched to the end of the game

    r, c = FENCE_CELLS[best_f]
    return (r, c)
