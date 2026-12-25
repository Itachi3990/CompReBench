def myHeuristic(board):
    import time
    N = 5
    ME, OP = 'X', 'Y'
    order = [2, 1, 3, 0, 4]
    DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]
    MAXD = 8
    BUDGET = 150000

    b = [row[:] for row in board]

    def legal():
        return [c for c in order if b[0][c] == '']

    def drop(c, s):
        for r in range(N - 1, -1, -1):
            if b[r][c] == '':
                b[r][c] = s
                return r
        return -1

    def wins(r, c, s):
        for dr, dc in DIRS:
            n = 1
            rr, cc = r + dr, c + dc
            while 0 <= rr < N and 0 <= cc < N and b[rr][cc] == s:
                n += 1
                rr += dr
                cc += dc
            rr, cc = r - dr, c - dc
            while 0 <= rr < N and 0 <= cc < N and b[rr][cc] == s:
                n += 1
                rr -= dr
                cc -= dc
            if n >= 3:
                return True
        return False

    # precompute windows of 3
    wins_list = []
    for r in range(N):
        for c in range(N):
            for dr, dc in DIRS:
                er, ec = r + 2 * dr, c + 2 * dc
                if 0 <= er < N and 0 <= ec < N:
                    wins_list.append(((r, c), (r + dr, c + dc), (er, ec)))

    def evaluate():
        # from X's perspective
        sc = 0
        for w in wins_list:
            x = y = 0
            for (r, c) in w:
                v = b[r][c]
                if v == 'X':
                    x += 1
                elif v == 'Y':
                    y += 1
            if x and y:
                continue
            if x == 2:
                sc += 10
            elif x == 1:
                sc += 1
            elif y == 2:
                sc -= 12
            elif y == 1:
                sc -= 1
        for r in range(N):
            if b[r][2] == 'X':
                sc += 1
            elif b[r][2] == 'Y':
                sc -= 1
        return sc

    class Out(Exception):
        pass

    cnt = [0]

    def search(depth, alpha, beta, turn, ply):
        # returns score from X's perspective
        cnt[0] += 1
        if cnt[0] > BUDGET:
            raise Out()
        moves = legal()
        if not moves:
            return 0
        other = OP if turn == ME else ME
        # immediate win check
        for c in moves:
            r = drop(c, turn)
            w = wins(r, c, turn)
            b[r][c] = ''
            if w:
                v = 100000 - ply
                return v if turn == ME else -v
        if depth == 0:
            return evaluate()
        if turn == ME:
            best = -10**9
            for c in moves:
                r = drop(c, turn)
                v = search(depth - 1, alpha, beta, other, ply + 1)
                b[r][c] = ''
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = 10**9
            for c in moves:
                r = drop(c, turn)
                v = search(depth - 1, alpha, beta, other, ply + 1)
                b[r][c] = ''
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    moves = legal()
    best_move = moves[0]

    # immediate win / forced block
    for c in moves:
        r = drop(c, ME)
        w = wins(r, c, ME)
        b[r][c] = ''
        if w:
            return c
    for c in moves:
        r = drop(c, OP)
        w = wins(r, c, OP)
        b[r][c] = ''
        if w:
            best_move = c
            break

    for d in range(1, MAXD + 1):
        cnt[0] = 0
        try:
            cur_best = None
            cur_val = -10**9
            alpha = -10**9
            for c in moves:
                r = drop(c, ME)
                if wins(r, c, ME):
                    v = 100000
                else:
                    try:
                        v = search(d - 1, alpha, 10**9, OP, 1)
                    except Out:
                        b[r][c] = ''
                        raise
                b[r][c] = ''
                if cur_best is None or v > cur_val:
                    cur_val = v
                    cur_best = c
                if v > alpha:
                    alpha = v
            if cur_best is not None:
                best_move = cur_best
            if abs(cur_val) >= 90000:
                break
        except Out:
            break
    return best_move
