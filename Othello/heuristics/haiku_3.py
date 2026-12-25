ROWS, COLS = 7, 6
NCELLS = ROWS * COLS
INF = 10 ** 9
WIN_SCORE = 100000
NODE_BUDGET = 25000
MAX_DEPTH = 7
ENDGAME_THRESHOLD = 11

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _build_rays():
    rays = []
    for r in range(ROWS):
        for c in range(COLS):
            lst = []
            for dr, dc in DIRS:
                ray = []
                rr, cc = r + dr, c + dc
                while 0 <= rr < ROWS and 0 <= cc < COLS:
                    ray.append(rr * COLS + cc)
                    rr += dr
                    cc += dc
                lst.append(ray)
            rays.append(lst)
    return rays


RAYS = _build_rays()

WEIGHT = []
for _r in range(ROWS):
    for _c in range(COLS):
        er = _r in (0, ROWS - 1)
        ec = _c in (0, COLS - 1)
        if er and ec:
            WEIGHT.append(4)
        elif er or ec:
            WEIGHT.append(2)
        else:
            WEIGHT.append(1)


class _BudgetExceeded(Exception):
    pass


def _opp(p):
    return 'Y' if p == 'X' else 'X'


def _flips(b, i, p):
    """Return list of opponent cell indices that placing p at i would convert."""
    if b[i] != '':
        return []
    o = _opp(p)
    res = []
    for ray in RAYS[i]:
        line = []
        for j in ray:
            v = b[j]
            if v == o:
                line.append(j)
            elif v == p:
                if line:
                    res.extend(line)
                break
            else:
                break
    return res


class _Search:
    def __init__(self, budget):
        self.nodes = 0
        self.budget = budget

    def _visit(self):
        self.nodes += 1
        if self.nodes > self.budget:
            raise _BudgetExceeded()

    @staticmethod
    def _moves(b, p):
        res = []
        for i in range(NCELLS):
            if b[i] == '':
                fl = _flips(b, i, p)
                if fl:
                    res.append((i, fl))
        # Positional ordering for better alpha-beta pruning
        res.sort(key=lambda m: -WEIGHT[m[0]] * 10 + len(m[1]))
        return res

    @staticmethod
    def _counts(b, p):
        o = _opp(p)
        return b.count(p), b.count(o)

    def _terminal(self, b, p):
        mine, theirs = self._counts(b, p)
        diff = mine - theirs
        if diff > 0:
            return WIN_SCORE + diff
        if diff < 0:
            return -WIN_SCORE + diff
        return 0

    def _leaf(self, b, p):
        mine, theirs = self._counts(b, p)
        return mine - theirs

    def negamax(self, b, p, plies, alpha, beta, passed):
        self._visit()
        if '' not in b:
            return self._terminal(b, p)
        moves = self._moves(b, p)
        if not moves:
            if passed:
                return self._terminal(b, p)
            if plies <= 0:
                return self._leaf(b, p)
            return -self.negamax(b, _opp(p), plies - 1, -beta, -alpha, True)
        if plies <= 0:
            return self._leaf(b, p)

        o = _opp(p)
        best = -INF
        for i, fl in moves:
            b[i] = p
            for j in fl:
                b[j] = p
            v = -self.negamax(b, o, plies - 1, -beta, -alpha, False)
            b[i] = ''
            for j in fl:
                b[j] = o
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def root(self, b, plies):
        moves = self._moves(b, 'X')
        if not moves:
            return None
        best_mv = moves[0][0]
        best = -INF
        alpha = -INF
        for i, fl in moves:
            b[i] = 'X'
            for j in fl:
                b[j] = 'X'
            v = -self.negamax(b, 'Y', plies - 1, -INF, -alpha, False)
            b[i] = ''
            for j in fl:
                b[j] = 'Y'
            if v > best:
                best = v
                best_mv = i
            if best > alpha:
                alpha = best
        return best_mv


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    b = []
    for r in range(ROWS):
        for c in range(COLS):
            v = board[r][c]
            b.append(v if v in ('X', 'Y') else '')

    empties = b.count('')

    # Exact endgame search when few cells remain
    if empties <= ENDGAME_THRESHOLD:
        s = _Search(NODE_BUDGET)
        try:
            mv = s.root(list(b), 2 * empties + 4)
            if mv is not None:
                return divmod(mv, COLS)
        except _BudgetExceeded:
            pass
        max_depth = empties + 2
    else:
        max_depth = MAX_DEPTH

    # Iterative deepening with per-depth node budget
    best = None
    for d in range(1, max_depth + 1):
        s = _Search(NODE_BUDGET)
        try:
            mv = s.root(list(b), d)
        except _BudgetExceeded:
            break
        if mv is not None:
            best = mv

    if best is None:
        moves = _Search._moves(b, 'X')
        best = moves[0][0]
    return divmod(best, COLS)
