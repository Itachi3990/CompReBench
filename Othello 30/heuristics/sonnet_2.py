import time

ROWS, COLS = 5, 6
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

class _Budget(Exception):
    pass

def _flips(b, r, c, me):
    op = 'Y' if me == 'X' else 'X'
    res = []
    for dr, dc in DIRS:
        rr, cc = r+dr, c+dc
        line = []
        while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == op:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == me:
            res.extend(line)
    return res

def _moves(b, me):
    out = []
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] == '':
                f = _flips(b, r, c, me)
                if f:
                    out.append((r, c, f))
    return out

W = [[3,1,1,1,1,3],
     [1,0,0,0,0,1],
     [1,0,0,0,0,1],
     [1,0,0,0,0,1],
     [3,1,1,1,1,3]]

def _eval(b, mx, my):
    x = y = 0
    pos = 0
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] == 'X':
                x += 1
                pos += W[r][c]
            elif b[r][c] == 'Y':
                y += 1
                pos -= W[r][c]
    return (x - y) * 10 + pos + (mx - my) * 2

def _final(b):
    x = sum(row.count('X') for row in b)
    y = sum(row.count('Y') for row in b)
    if x > y:
        return 1000 + (x - y)
    if x < y:
        return -1000 - (y - x)
    return 0

def myHeuristic(board):
    b = [row[:] for row in board]
    empties = sum(row.count('') for row in b)
    maxd = empties + 2 if empties <= 5 else 5
    state = {'n': 0, 'limit': 8000}

    def search(depth, turn, alpha, beta, passed):
        state['n'] += 1
        if state['n'] > state['limit']:
            raise _Budget()
        mv = _moves(b, turn)
        if not mv:
            if passed:
                return _final(b)
            if depth <= 1:
                opp = 'Y' if turn == 'X' else 'X'
                return _eval(b, 0, len(_moves(b, opp)))
            return search(depth-1, 'Y' if turn == 'X' else 'X', alpha, beta, True)
        if depth <= 0:
            nx = len(_moves(b, 'X')) if turn == 'X' else 0
            ny = len(mv) if turn == 'Y' else len(_moves(b, 'Y'))
            if turn == 'X':
                nx = len(mv)
            return _eval(b, nx, ny)
        opp = 'Y' if turn == 'X' else 'X'
        if turn == 'X':
            best = -10**9
            for r, c, f in mv:
                b[r][c] = 'X'
                for fr, fc in f:
                    b[fr][fc] = 'X'
                try:
                    v = search(depth-1, opp, alpha, beta, False)
                finally:
                    for fr, fc in f:
                        b[fr][fc] = 'Y'
                    b[r][c] = ''
                if v > best:
                    best = v
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        else:
            best = 10**9
            for r, c, f in mv:
                b[r][c] = 'Y'
                for fr, fc in f:
                    b[fr][fc] = 'Y'
                try:
                    v = search(depth-1, opp, alpha, beta, False)
                finally:
                    for fr, fc in f:
                        b[fr][fc] = 'X'
                    b[r][c] = ''
                if v < best:
                    best = v
                beta = min(beta, best)
                if alpha >= beta:
                    break
            return best

    root = _moves(b, 'X')
    best_move = (root[0][0], root[0][1])
    prev = None
    for d in range(1, maxd + 1):
        state['n'] = 0
        order = list(root)
        if prev is not None:
            order.sort(key=lambda m: 0 if (m[0], m[1]) == prev else 1)
        bv = -10**9
        bm = None
        alpha = -10**9
        try:
            for r, c, f in order:
                b[r][c] = 'X'
                for fr, fc in f:
                    b[fr][fc] = 'X'
                try:
                    v = search(d-1, 'Y', alpha, 10**9, False)
                finally:
                    for fr, fc in f:
                        b[fr][fc] = 'Y'
                    b[r][c] = ''
                if v > bv:
                    bv = v
                    bm = (r, c)
                alpha = max(alpha, bv)
        except _Budget:
            break
        if bm is not None:
            best_move = bm
            prev = bm
    return best_move
