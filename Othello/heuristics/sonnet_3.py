import time

ROWS, COLS = 7, 6
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

class Budget(Exception):
    pass

def flips(b, r, c, me, op):
    res = []
    for dr, dc in DIRS:
        rr, cc = r+dr, c+dc
        tmp = []
        while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == op:
            tmp.append((rr, cc))
            rr += dr
            cc += dc
        if tmp and 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == me:
            res.extend(tmp)
    return res

def moves(b, me):
    op = 'Y' if me == 'X' else 'X'
    out = []
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] == '':
                f = flips(b, r, c, me, op)
                if f:
                    out.append((r, c, f))
    return out

def order_key(m):
    r, c, f = m
    k = len(f)
    if r in (0, ROWS-1) and c in (0, COLS-1):
        k += 100
    elif r in (0, ROWS-1) or c in (0, COLS-1):
        k += 5
    return -k

def apply(b, m, me):
    r, c, f = m
    b[r][c] = me
    for rr, cc in f:
        b[rr][cc] = me

def undo(b, m, op):
    r, c, f = m
    b[r][c] = ''
    for rr, cc in f:
        b[rr][cc] = op

def evaluate(b, me, op, mm=None):
    d = 0
    corner = 0
    edge = 0
    for r in range(ROWS):
        for c in range(COLS):
            v = b[r][c]
            if v == '':
                continue
            s = 1 if v == me else -1
            d += s
            er = r in (0, ROWS-1)
            ec = c in (0, COLS-1)
            if er and ec:
                corner += s
            elif er or ec:
                edge += s
    mob = len(moves(b, me)) - len(moves(b, op))
    return d + 8*mob + 25*corner + 2*edge

def final_score(b, me):
    d = 0
    for row in b:
        for v in row:
            if v == me:
                d += 1
            elif v != '':
                d -= 1
    if d > 0:
        return 10000 + d
    if d < 0:
        return -10000 + d
    return 0

def solve(root, me, depth, exact):
    op = 'Y' if me == 'X' else 'X'
    cnt = [0]
    LIMIT = 25000

    def neg(b, side, other, d, alpha, beta, passed):
        cnt[0] += 1
        if cnt[0] > LIMIT:
            raise Budget()
        ms = moves(b, side)
        if not ms:
            if passed or not moves(b, other):
                s = final_score(b, side)
                return s
            if d <= 0 and not exact:
                return evaluate(b, side, other)
            return -neg(b, other, side, d-1, -beta, -alpha, True)
        if d <= 0 and not exact:
            return evaluate(b, side, other)
        ms.sort(key=order_key)
        best = -10**9
        for m in ms:
            apply(b, m, side)
            v = -neg(b, other, side, d-1, -beta, -alpha, False)
            undo(b, m, other)
            # restore flipped tokens correctly
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    ms = moves(root, me)
    ms.sort(key=order_key)
    best = None
    bv = -10**9
    alpha = -10**9
    for m in ms:
        apply(root, m, me)
        try:
            v = -neg(root, op, me, depth-1, -10**9, -alpha, False)
        finally:
            undo(root, m, op)
        if v > bv:
            bv = v
            best = m
        if bv > alpha:
            alpha = bv
    return best, bv

def myHeuristic(board):
    b = [list(r) for r in board]
    me = 'X'
    ms = moves(b, me)
    if not ms:
        for r in range(ROWS):
            for c in range(COLS):
                if b[r][c] == '':
                    return (r, c)
    ms.sort(key=order_key)
    best = (ms[0][0], ms[0][1])
    empty = sum(1 for r in b for v in r if v == '')
    start = time.time()

    def run(depth, exact):
        nonlocal best
        try:
            m, v = solve(b, me, depth, exact)
            if m:
                best = (m[0], m[1])
            return True
        except Budget:
            return False

    if empty <= 11:
        if run(empty + 2, True):
            return best
    for d in range(1, 8):
        if not run(d, False):
            break
        if time.time() - start > 8:
            break
    return best
