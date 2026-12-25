def myHeuristic(board):
    N = 5
    ME, OP = 'X', 'Y'
    b = [row[:] for row in board]
    order = [2, 1, 3, 0, 4]

    def moves():
        return [c for c in order if b[0][c] == '']

    def drop(c, s):
        r = N - 1
        while b[r][c] != '':
            r -= 1
        b[r][c] = s
        return r

    def wins(r, c, s):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for sg in (1, -1):
                rr, cc = r + dr * sg, c + dc * sg
                while 0 <= rr < N and 0 <= cc < N and b[rr][cc] == s:
                    n += 1
                    rr += dr * sg
                    cc += dc * sg
            if n >= 3:
                return True
        return False

    # all windows of 3
    wins_list = []
    for r in range(N):
        for c in range(N):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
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
            if x and not y:
                sc += 1 if x == 1 else 6
            elif y and not x:
                sc -= 1 if y == 1 else 6
        return sc

    class Over(Exception):
        pass

    cnt = [0]
    LIMIT = 150000

    def neg(depth, alpha, beta, player, ply):
        # player to move; returns score from player's perspective
        cnt[0] += 1
        if cnt[0] > LIMIT:
            raise Over()
        ms = moves()
        if not ms:
            return 0
        opp = OP if player == ME else ME
        # immediate win
        for c in ms:
            r = drop(c, player)
            w = wins(r, c, player)
            b[r][c] = ''
            if w:
                return 1000 - ply
        if depth <= 0:
            e = evaluate()
            return e if player == ME else -e
        best = -10**9
        for c in ms:
            r = drop(c, player)
            v = -neg(depth - 1, -beta, -alpha, opp, ply + 1)
            b[r][c] = ''
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    ms = moves()
    # immediate win
    for c in ms:
        r = drop(c, ME)
        w = wins(r, c, ME)
        b[r][c] = ''
        if w:
            return c
    # immediate block
    blocks = []
    for c in ms:
        r = drop(c, OP)
        w = wins(r, c, OP)
        b[r][c] = ''
        if w:
            blocks.append(c)
    if len(blocks) == 1:
        return blocks[0]

    best_move = ms[0]
    for depth in range(1, 9):
        cnt[0] = 0
        try:
            alpha, beta = -10**9, 10**9
            cur_best, cur_move = -10**9, None
            cand = ms
            if cur_move is None and best_move in ms:
                cand = [best_move] + [c for c in ms if c != best_move]
            for c in cand:
                r = drop(c, ME)
                if wins(r, c, ME):
                    v = 1000
                else:
                    v = -neg(depth - 1, -beta, -alpha, OP, 1)
                b[r][c] = ''
                if v > cur_best:
                    cur_best, cur_move = v, c
                if cur_best > alpha:
                    alpha = cur_best
            best_move = cur_move
            if cur_best >= 900:
                break
        except Over:
            # restore board
            b = [row[:] for row in board]
            break
    return best_move
