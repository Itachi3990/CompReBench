import time

R, C = 7, 6
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
CORNERS = {(0,0),(0,5),(6,0),(6,5)}

class Budget(Exception):
    pass

def flips(b, r, c, me):
    op = 'Y' if me == 'X' else 'X'
    res = []
    for dr, dc in DIRS:
        rr, cc = r+dr, c+dc
        line = []
        while 0 <= rr < R and 0 <= cc < C and b[rr][cc] == op:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < R and 0 <= cc < C and b[rr][cc] == me:
            res.extend(line)
    return res

def moves(b, me):
    out = []
    for r in range(R):
        for c in range(C):
            if b[r][c] == '':
                f = flips(b, r, c, me)
                if f:
                    out.append((r, c, f))
    return out

def order(ms):
    ms.sort(key=lambda m: -(len(m[2]) + (10 if (m[0], m[1]) in CORNERS else 0)))
    return ms

def diff(b):
    x = y = 0
    for row in b:
        for v in row:
            if v == 'X': x += 1
            elif v == 'Y': y += 1
    return x - y

def evaluate(b):
    s = diff(b)
    for (r, c) in CORNERS:
        if b[r][c] == 'X': s += 6
        elif b[r][c] == 'Y': s -= 6
    s += 2 * (len(moves(b, 'X')) - len(moves(b, 'Y')))
    return s

def apply(b, m, me):
    r, c, f = m
    b[r][c] = me
    for (a, d) in f:
        b[a][d] = me

def undo(b, m, me):
    r, c, f = m
    op = 'Y' if me == 'X' else 'X'
    b[r][c] = ''
    for (a, d) in f:
        b[a][d] = op

class Searcher:
    def __init__(self, limit):
        self.nodes = 0
        self.limit = limit

    def search(self, b, me, depth, alpha, beta, passed, exact):
        # score from X's perspective; X maximizes, Y minimizes
        self.nodes += 1
        if self.nodes > self.limit:
            raise Budget()
        ms = moves(b, me)
        if not ms:
            if passed:
                d = diff(b)
                return (1000 + d) if d > 0 else (-1000 + d if d < 0 else 0)
            if not exact and depth <= 1:
                return evaluate(b)
            other = 'Y' if me == 'X' else 'X'
            return self.search(b, other, depth-1, alpha, beta, True, exact)
        if not exact and depth <= 0:
            return evaluate(b)
        order(ms)
        other = 'Y' if me == 'X' else 'X'
        if me == 'X':
            best = -10**9
            for m in ms:
                apply(b, m, me)
                try:
                    v = self.search(b, other, depth-1, alpha, beta, False, exact)
                finally:
                    undo(b, m, me)
                if v > best: best = v
                if best > alpha: alpha = best
                if alpha >= beta: break
            return best
        else:
            best = 10**9
            for m in ms:
                apply(b, m, me)
                try:
                    v = self.search(b, other, depth-1, alpha, beta, False, exact)
                finally:
                    undo(b, m, me)
                if v < best: best = v
                if best < beta: beta = best
                if alpha >= beta: break
            return best

def root(b, depth, exact, ms):
    s = Searcher(25000)
    best = None
    bv = -10**9
    alpha = -10**9
    for m in ms:
        apply(b, m, 'X')
        try:
            v = s.search(b, 'Y', depth-1, alpha, 10**9, False, exact)
        finally:
            undo(b, m, 'X')
        if v > bv:
            bv = v
            best = m
        if bv > alpha:
            alpha = bv
    return best, bv

def myHeuristic(board):
    b = [list(row) for row in board]
    ms = moves(b, 'X')
    order(ms)
    if len(ms) == 1:
        return (ms[0][0], ms[0][1])
    empty = sum(1 for row in b for v in row if v == '')
    best = ms[0]

    if empty <= 11:
        try:
            m, v = root(b, empty + 2, True, ms)
            return (m[0], m[1])
        except Budget:
            maxd = empty + 2
    else:
        maxd = 7

    maxd = min(maxd, 7) if empty > 11 else maxd
    for d in range(1, maxd + 1):
        try:
            m, v = root(b, d, False, ms)
        except Budget:
            break
        if m is not None:
            best = m
            # move best to front for next iteration
            ms.remove(m)
            ms.insert(0, m)
    return (best[0], best[1])
