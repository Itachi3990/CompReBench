def myHeuristic(board):
    ROWS, COLS = 6, 7
    ME, OPP = 'X', 'Y'
    order = [3, 2, 4, 1, 5, 0, 6]
    MAXD = 6
    BUDGET = 150000
    WIN = 1000000

    b = [row[:] for row in board]

    def legal():
        return [c for c in order if b[0][c] == '']

    def drop(c, s):
        for r in range(ROWS - 1, -1, -1):
            if b[r][c] == '':
                b[r][c] = s
                return r
        return -1

    def undo(r, c):
        b[r][c] = ''

    def wins(r, c, s):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for sg in (1, -1):
                rr, cc = r + dr * sg, c + dc * sg
                while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == s:
                    n += 1
                    rr += dr * sg
                    cc += dc * sg
            if n >= 4:
                return True
        return False

    def evaluate():
        # score from X's perspective
        sc = 0
        for r in range(ROWS):
            if b[r][3] == ME:
                sc += 3
            elif b[r][3] == OPP:
                sc -= 3
        for r in range(ROWS):
            for c in range(COLS):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er, ec = r + 3 * dr, c + 3 * dc
                    if not (0 <= er < ROWS and 0 <= ec < COLS):
                        continue
                    m = o = 0
                    for k in range(4):
                        v = b[r + k * dr][c + k * dc]
                        if v == ME:
                            m += 1
                        elif v == OPP:
                            o += 1
                    if m and o:
                        continue
                    if m == 3:
                        sc += 5
                    elif m == 2:
                        sc += 2
                    if o == 3:
                        sc -= 6
                    elif o == 2:
                        sc -= 2
        return sc

    class Out(Exception):
        pass

    cnt = [0]

    def nega(d, alpha, beta, side):
        cnt[0] += 1
        if cnt[0] > BUDGET:
            raise Out()
        moves = legal()
        if not moves:
            return 0
        # immediate win check
        for c in moves:
            r = drop(c, side)
            w = wins(r, c, side)
            undo(r, c)
            if w:
                return WIN + d
        if d == 0:
            e = evaluate()
            return e if side == ME else -e
        best = -10 * WIN
        other = OPP if side == ME else ME
        for c in moves:
            r = drop(c, side)
            v = -nega(d - 1, -beta, -alpha, other)
            undo(r, c)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    moves = legal()
    # immediate win
    for c in moves:
        r = drop(c, ME)
        w = wins(r, c, ME)
        undo(r, c)
        if w:
            return c
    # immediate block
    for c in moves:
        r = drop(c, OPP)
        w = wins(r, c, OPP)
        undo(r, c)
        if w:
            return c

    best_move = moves[0]
    for depth in range(1, MAXD + 1):
        cnt[0] = 0
        try:
            bm = None
            bv = -10 * WIN
            alpha = -10 * WIN
            for c in moves:
                r = drop(c, ME)
                try:
                    v = -nega(depth - 1, -10 * WIN, -alpha, OPP)
                finally:
                    undo(r, c)
                if v > bv:
                    bv = v
                    bm = c
                if bv > alpha:
                    alpha = bv
            if bm is not None:
                best_move = bm
            if bv >= WIN:
                break
        except Out:
            break
    return best_move
