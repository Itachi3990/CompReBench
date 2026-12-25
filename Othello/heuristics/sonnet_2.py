import time

R, C = 7, 6
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

class Budget(Exception):
    pass

def flips(b, r, c, p):
    o = 'Y' if p == 'X' else 'X'
    res = []
    for dr, dc in DIRS:
        rr, cc = r+dr, c+dc
        tmp = []
        while 0 <= rr < R and 0 <= cc < C and b[rr][cc] == o:
            tmp.append((rr, cc))
            rr += dr
            cc += dc
        if tmp and 0 <= rr < R and 0 <= cc < C and b[rr][cc] == p:
            res.extend(tmp)
    return res

WT = [[0]*C for _ in range(R)]
for _r in range(R):
    for _c in range(C):
        e = (_r in (0, R-1)) + (_c in (0, C-1))
        WT[_r][_c] = 30 if e == 2 else (5 if e == 1 else 0)

def moves(b, p):
    out = []
    for r in range(R):
        for c in range(C):
            if b[r][c] == '':
                f = flips(b, r, c, p)
                if f:
                    out.append((r, c, f))
    out.sort(key=lambda m: -WT[m[0]][m[1]])
    return out

def apply(b, m, p):
    r, c, f = m
    b[r][c] = p
    o = 'Y' if p == 'X' else 'X'
    for (a, d) in f:
        b[a][d] = p

def undo(b, m, p):
    r, c, f = m
    b[r][c] = ''
    o = 'Y' if p == 'X' else 'X'
    for (a, d) in f:
        b[a][d] = o

def diff(b):
    x = y = 0
    for row in b:
        for v in row:
            if v == 'X': x += 1
            elif v == 'Y': y += 1
    return x - y

def evaluate(b, mx, my):
    s = 0
    for r in range(R):
        for c in range(C):
            v = b[r][c]
            if v == 'X': s += WT[r][c]
            elif v == 'Y': s -= WT[r][c]
    return diff(b) + s + 3*(mx - my)

class Searcher:
    def __init__(self, limit):
        self.n = 0
        self.limit = limit

    def tick(self):
        self.n += 1
        if self.n > self.limit:
            raise Budget()

    def search(self, b, p, depth, a, bt, passed, exact):
        self.tick()
        ms = moves(b, p)
        if not ms:
            if passed:
                d = diff(b)
                return (10000 + d) if d > 0 else ((-10000 + d) if d < 0 else 0)
            return self.search(b, 'Y' if p == 'X' else 'X', depth-1, a, bt, True, exact)
        if not exact and depth <= 0:
            mx = len(ms) if p == 'X' else len(moves(b, 'X'))
            my = len(ms) if p == 'Y' else len(moves(b, 'Y'))
            return evaluate(b, mx, my)
        q = 'Y' if p == 'X' else 'X'
        if p == 'X':
            best = -10**9
            for m in ms:
                apply(b, m, p)
                try:
                    v = self.search(b, q, depth-1, a, bt, False, exact)
                finally:
                    undo(b, m, p)
                if v > best: best = v
                if best > a: a = best
                if a >= bt: break
            return best
        else:
            best = 10**9
            for m in ms:
                apply(b, m, p)
                try:
                    v = self.search(b, q, depth-1, a, bt, False, exact)
                finally:
                    undo(b, m, p)
                if v < best: best = v
                if best < bt: bt = best
                if a >= bt: break
            return best

def root(b, depth, exact, ms):
    s = Searcher(25000)
    best = None
    bv = -10**9
    a = -10**9
    for m in ms:
        apply(b, m, 'X')
        try:
            v = s.search(b, 'Y', depth-1, a, 10**9, False, exact)
        finally:
            undo(b, m, 'X')
        if v > bv:
            bv = v
            best = m
        if bv > a: a = bv
    return best, bv

def myHeuristic(board):
    b = [row[:] for row in board]
    ms = moves(b, 'X')
    if len(ms) == 1:
        return (ms[0][0], ms[0][1])
    empty = sum(1 for row in b for v in row if v == '')
    best = ms[0]
    if empty <= 11:
        try:
            bm, _ = root(b, 100, True, ms)
            if bm:
                return (bm[0], bm[1])
        except Budget:
            pass
        maxd = empty + 2
    else:
        maxd = 7
    for d in range(1, maxd+1):
        try:
            bm, bv = root(b, d, False, ms)
        except Budget:
            break
        if bm:
            best = bm
            ms = [bm] + [m for m in ms if m is not bm]
    return (best[0], best[1])
