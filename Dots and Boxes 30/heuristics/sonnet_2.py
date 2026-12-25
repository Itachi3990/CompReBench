import sys

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50000
ENDGAME_EXACT_FENCES = 20

R, C = 9, 11


class _Budget(Exception):
    pass


def _sides(b, r, c):
    return ((b[r - 1][c] != '') + (b[r + 1][c] != '') +
            (b[r][c - 1] != '') + (b[r][c + 1] != ''))


def _adj(r, c):
    if r % 2 == 0:
        res = []
        if r - 1 >= 1:
            res.append((r - 1, c))
        if r + 1 <= R - 2:
            res.append((r + 1, c))
        return res
    res = []
    if c - 1 >= 1:
        res.append((r, c - 1))
    if c + 1 <= C - 2:
        res.append((r, c + 1))
    return res


_ALL = [(r, c) for r in range(R) for c in range(C) if (r + c) % 2 == 1]
_ADJ = {m: _adj(*m) for m in _ALL}


class _Searcher:
    def __init__(self, board):
        self.b = board
        self.nodes = 0
        self.sc = {'X': 0, 'Y': 0}

    def empties(self):
        b = self.b
        return [m for m in _ALL if b[m[0]][m[1]] == '']

    def ordered(self, moves, captures_only=False):
        b = self.b
        cap, safe, unsafe = [], [], []
        for m in moves:
            mx = 0
            for (lr, lc) in _ADJ[m]:
                s = _sides(b, lr, lc)
                if s > mx:
                    mx = s
            if mx == 3:
                cap.append(m)
            elif mx == 2:
                unsafe.append(m)
            else:
                safe.append(m)
        if captures_only:
            return cap
        return cap + safe + unsafe

    def play(self, m, p):
        b = self.b
        r, c = m
        b[r][c] = 'w' if r % 2 == 0 else '3'
        claimed = []
        for (lr, lc) in _ADJ[m]:
            if b[lr][lc] == '' and _sides(b, lr, lc) == 4:
                b[lr][lc] = p
                claimed.append((lr, lc))
        self.sc[p] += len(claimed)
        return claimed

    def undo(self, m, p, claimed):
        b = self.b
        for (lr, lc) in claimed:
            b[lr][lc] = ''
        self.sc[p] -= len(claimed)
        b[m[0]][m[1]] = ''

    def search(self, depth, alpha, beta, p):
        self.nodes += 1
        if self.nodes > NODE_BUDGET:
            raise _Budget()
        moves = self.empties()
        if not moves:
            return self.sc['X'] - self.sc['Y']
        quiet = depth <= 0
        ms = self.ordered(moves, captures_only=quiet)
        if not ms:
            return self.sc['X'] - self.sc['Y']
        maxi = (p == 'X')
        best = -999 if maxi else 999
        for m in ms:
            cl = self.play(m, p)
            if cl:
                np_, nd = p, depth
            else:
                np_, nd = ('Y' if p == 'X' else 'X'), depth - 1
            v = self.search(nd, alpha, beta, np_)
            self.undo(m, p, cl)
            if maxi:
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


def myHeuristic(board):
    b = [row[:] for row in board]
    s = _Searcher(b)
    for r in range(1, R, 2):
        for c in range(1, C, 2):
            if b[r][c] in ('X', 'Y'):
                s.sc[b[r][c]] += 1
    moves = s.empties()
    n = len(moves)
    if n == 1:
        return moves[0]
    maxd = n if n <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH
    order = s.ordered(moves)
    best_move = order[0]
    base = dict(s.sc)
    for d in range(1, maxd + 1):
        s.nodes = 0
        s.sc = dict(base)
        try:
            alpha, beta = -999, 999
            cur_best, cur_val = None, -999
            for m in order:
                cl = s.play(m, 'X')
                if cl:
                    v = s.search(d, alpha, beta, 'X')
                else:
                    v = s.search(d - 1, alpha, beta, 'Y')
                s.undo(m, 'X', cl)
                if v > cur_val:
                    cur_val, cur_best = v, m
                    if v > alpha:
                        alpha = v
            best_move = cur_best
            order.remove(cur_best)
            order.insert(0, cur_best)
        except _Budget:
            s.sc = dict(base)
            # board may be mid-modification; restore from original
            s.b = b = [row[:] for row in board]
            break
    return best_move
