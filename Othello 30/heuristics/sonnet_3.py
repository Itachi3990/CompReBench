import time

R, C = 5, 6
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


class _Abort(Exception):
    pass


def _flips(b, r, c, me):
    op = 'Y' if me == 'X' else 'X'
    res = []
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        run = []
        while 0 <= rr < R and 0 <= cc < C and b[rr][cc] == op:
            run.append((rr, cc))
            rr += dr
            cc += dc
        if run and 0 <= rr < R and 0 <= cc < C and b[rr][cc] == me:
            res.extend(run)
    return res


def _moves(b, me):
    out = []
    for r in range(R):
        for c in range(C):
            if b[r][c] == '':
                f = _flips(b, r, c, me)
                if f:
                    out.append((len(f), r, c, f))
    out.sort(key=lambda t: -t[0])
    return out


def _diff(b):
    x = y = 0
    for row in b:
        for v in row:
            if v == 'X':
                x += 1
            elif v == 'Y':
                y += 1
    return x - y


def _term(b):
    d = _diff(b)
    if d > 0:
        return 1000 + d
    if d < 0:
        return -1000 + d
    return 0


def myHeuristic(board):
    b = [row[:] for row in board]
    empties = sum(1 for r in range(R) for c in range(C) if b[r][c] == '')
    maxd = empties + 2 if empties <= 5 else 5

    root = _moves(b, 'X')
    if not root:
        for r in range(R):
            for c in range(C):
                if b[r][c] == '':
                    return (r, c)
    best = (root[0][1], root[0][2])

    for depth in range(1, maxd + 1):
        cnt = [0]

        def search(turn, d, alpha, beta, passed):
            cnt[0] += 1
            if cnt[0] > 8000:
                raise _Abort()
            mv = _moves(b, turn)
            other = 'Y' if turn == 'X' else 'X'
            if not mv:
                if passed:
                    return _term(b)
                if d <= 1:
                    return _diff(b)
                return search(other, d - 1, alpha, beta, True)
            if d <= 0:
                return _diff(b)
            if turn == 'X':
                v = -10**9
                for _, r, c, f in mv:
                    b[r][c] = 'X'
                    for fr, fc in f:
                        b[fr][fc] = 'X'
                    try:
                        s = search('Y', d - 1, alpha, beta, False)
                    finally:
                        b[r][c] = ''
                        for fr, fc in f:
                            b[fr][fc] = 'Y'
                    if s > v:
                        v = s
                    alpha = max(alpha, v)
                    if alpha >= beta:
                        break
                return v
            else:
                v = 10**9
                for _, r, c, f in mv:
                    b[r][c] = 'Y'
                    for fr, fc in f:
                        b[fr][fc] = 'Y'
                    try:
                        s = search('X', d - 1, alpha, beta, False)
                    finally:
                        b[r][c] = ''
                        for fr, fc in f:
                            b[fr][fc] = 'X'
                    if s < v:
                        v = s
                    beta = min(beta, v)
                    if alpha >= beta:
                        break
                return v

        try:
            cnt[0] += 1
            bv = -10**9
            bm = None
            alpha = -10**9
            for _, r, c, f in root:
                b[r][c] = 'X'
                for fr, fc in f:
                    b[fr][fc] = 'X'
                try:
                    s = search('Y', depth - 1, alpha, 10**9, False)
                finally:
                    b[r][c] = ''
                    for fr, fc in f:
                        b[fr][fc] = 'Y'
                if s > bv:
                    bv = s
                    bm = (r, c)
                alpha = max(alpha, bv)
            if bm:
                best = bm
                # move best to front for next iteration
                root.sort(key=lambda t: 0 if (t[1], t[2]) == bm else 1)
        except _Abort:
            break
    return best
