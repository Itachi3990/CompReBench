import time

ROWS, COLS = 6, 7
ORDER = [3, 2, 4, 1, 5, 0, 6]
MAXD = 6
BUDGET = 150000


class _Budget(Exception):
    pass


def _wins(b, r, c, p):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            rr, cc = r + dr * s, c + dc * s
            while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == p:
                n += 1
                rr += dr * s
                cc += dc * s
        if n >= 4:
            return True
    return False


def _drop(b, c, p):
    for r in range(ROWS - 1, -1, -1):
        if b[r][c] == '':
            b[r][c] = p
            return r
    return -1


def _eval(b):
    # score from X's perspective
    score = 0
    for r in range(ROWS):
        if b[r][3] == 'X':
            score += 3
        elif b[r][3] == 'Y':
            score -= 3
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er, ec = r + 3 * dr, c + 3 * dc
                if not (0 <= er < ROWS and 0 <= ec < COLS):
                    continue
                x = y = 0
                for k in range(4):
                    v = b[r + dr * k][c + dc * k]
                    if v == 'X':
                        x += 1
                    elif v == 'Y':
                        y += 1
                if x and y:
                    continue
                if x == 3:
                    score += 5
                elif x == 2:
                    score += 2
                if y == 3:
                    score -= 6
                elif y == 2:
                    score -= 2
    return score


def myHeuristic(board):
    b = [row[:] for row in board]
    valid = [c for c in ORDER if b[0][c] == '']
    if len(valid) == 1:
        return valid[0]
    # immediate win
    for c in valid:
        r = _drop(b, c, 'X')
        w = _wins(b, r, c, 'X')
        b[r][c] = ''
        if w:
            return c
    # block
    for c in valid:
        r = _drop(b, c, 'Y')
        w = _wins(b, r, c, 'Y')
        b[r][c] = ''
        if w:
            return c

    cnt = [0]

    def neg(p, depth, alpha, beta):
        # returns value for player p to move
        cnt[0] += 1
        if cnt[0] > BUDGET:
            raise _Budget()
        o = 'Y' if p == 'X' else 'X'
        moves = [c for c in ORDER if b[0][c] == '']
        if not moves:
            return 0
        for c in moves:
            r = _drop(b, c, p)
            w = _wins(b, r, c, p)
            b[r][c] = ''
            if w:
                return 100000 + depth
        if depth == 0:
            e = _eval(b)
            return e if p == 'X' else -e
        best = -10 ** 9
        for c in moves:
            r = _drop(b, c, p)
            v = -neg(o, depth - 1, -beta, -alpha)
            b[r][c] = ''
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    best_move = valid[0]
    # fallback: avoid moves enabling immediate opponent win
    safe = []
    for c in valid:
        r = _drop(b, c, 'X')
        ok = True
        if r - 1 >= 0:
            b[r - 1][c] = 'Y'
            if _wins(b, r - 1, c, 'Y'):
                ok = False
            b[r - 1][c] = ''
        b[r][c] = ''
        if ok:
            safe.append(c)
    cands = safe if safe else valid
    best_move = cands[0]

    for d in range(1, MAXD + 1):
        cnt[0] = 0
        try:
            bv = -10 ** 9
            bm = None
            alpha = -10 ** 9
            for c in cands:
                r = _drop(b, c, 'X')
                try:
                    v = -neg('Y', d - 1, -10 ** 9, -alpha)
                finally:
                    b[r][c] = ''
                if v > bv:
                    bv = v
                    bm = c
                if bv > alpha:
                    alpha = bv
            if bm is not None:
                best_move = bm
                # reorder to search best first next depth
                cands = [bm] + [c for c in cands if c != bm]
            if bv >= 100000:
                break
        except _Budget:
            # clean up board state in case of exception
            b = [row[:] for row in board]
            break
    return best_move
