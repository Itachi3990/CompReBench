import time

ROWS, COLS = 5, 6
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def _flips(board, r, c, me):
    opp = 'Y' if me == 'X' else 'X'
    res = []
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        line = []
        while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == opp:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == me:
            res.extend(line)
    return res


def _moves(board, me):
    out = []
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == '':
                f = _flips(board, r, c, me)
                if f:
                    out.append((r, c, f))
    return out


def _order(moves):
    def key(m):
        r, c, f = m
        corner = (r in (0, ROWS-1)) and (c in (0, COLS-1))
        edge = r in (0, ROWS-1) or c in (0, COLS-1)
        return -(len(f) + (3 if corner else 0) + (1 if edge else 0))
    moves.sort(key=key)
    return moves


class _Budget(Exception):
    pass


def _score(board):
    x = sum(row.count('X') for row in board)
    y = sum(row.count('Y') for row in board)
    return x - y


def _final(board):
    d = _score(board)
    if d > 0:
        return 1000 + d
    if d < 0:
        return -1000 + d
    return 0


def myHeuristic(board):
    board = [row[:] for row in board]
    empties = sum(row.count('') for row in board)
    maxd = 5 if empties > 5 else empties + 2
    state = {'n': 0}
    BUD = 8000

    def search(b, me, depth, alpha, beta, passed):
        state['n'] += 1
        if state['n'] > BUD:
            raise _Budget()
        if not any('' in row for row in b):
            return _final(b)
        mv = _moves(b, me)
        if not mv:
            if passed:
                return _final(b)
            if depth <= 1:
                return _score(b)
            return search(b, 'Y' if me == 'X' else 'X', depth - 1, alpha, beta, True)
        if depth <= 0:
            return _score(b)
        _order(mv)
        nxt = 'Y' if me == 'X' else 'X'
        if me == 'X':
            best = -10**9
            for r, c, f in mv:
                b[r][c] = me
                for fr, fc in f:
                    b[fr][fc] = me
                try:
                    v = search(b, nxt, depth - 1, alpha, beta, False)
                finally:
                    b[r][c] = ''
                    for fr, fc in f:
                        b[fr][fc] = nxt
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = 10**9
            for r, c, f in mv:
                b[r][c] = me
                for fr, fc in f:
                    b[fr][fc] = me
                try:
                    v = search(b, nxt, depth - 1, alpha, beta, False)
                finally:
                    b[r][c] = ''
                    for fr, fc in f:
                        b[fr][fc] = nxt
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    root = _order(_moves(board, 'X'))
    if not root:
        for r in range(ROWS):
            for c in range(COLS):
                if board[r][c] == '':
                    return (r, c)
    bestmove = (root[0][0], root[0][1])

    for d in range(1, maxd + 1):
        state['n'] = 0
        try:
            bv = -10**9
            bm = None
            alpha = -10**9
            for r, c, f in root:
                board[r][c] = 'X'
                for fr, fc in f:
                    board[fr][fc] = 'X'
                try:
                    v = search(board, 'Y', d - 1, alpha, 10**9, False)
                finally:
                    board[r][c] = ''
                    for fr, fc in f:
                        board[fr][fc] = 'Y'
                if v > bv:
                    bv = v
                    bm = (r, c)
                if bv > alpha:
                    alpha = bv
            if bm is not None:
                bestmove = bm
                # reorder root so best move first next iteration
                root.sort(key=lambda m: 0 if (m[0], m[1]) == bm else 1)
        except _Budget:
            break
    return bestmove
