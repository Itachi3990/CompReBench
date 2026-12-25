def myHeuristic(board):
    N = 4
    lines = []
    for i in range(N):
        lines.append([(i, j) for j in range(N)])
        lines.append([(j, i) for j in range(N)])
    lines.append([(i, i) for i in range(N)])
    lines.append([(i, N - 1 - i) for i in range(N)])

    def winner(b):
        for l in lines:
            v = b[l[0][0]][l[0][1]]
            if v != '' and all(b[r][c] == v for r, c in l):
                return v
        return None

    def evaluate(b):
        s = 0
        w = [0, 1, 6, 40, 0]
        for l in lines:
            x = sum(1 for r, c in l if b[r][c] == 'X')
            y = sum(1 for r, c in l if b[r][c] == 'Y')
            if x and y:
                continue
            if x:
                s += w[x]
            elif y:
                s -= w[y] * (2 if y == 3 else 1)
        return s

    cen = {(1, 1), (1, 2), (2, 1), (2, 2)}

    def moves(b):
        return [(r, c) for r in range(N) for c in range(N) if b[r][c] == '']

    def order(b, ms, p):
        o = 'Y' if p == 'X' else 'X'
        def key(m):
            r, c = m
            b[r][c] = p
            win = winner(b) == p
            b[r][c] = o
            blk = winner(b) == o
            b[r][c] = ''
            return (0 if win else 1 if blk else 2, 0 if m in cen else 1)
        return sorted(ms, key=key)

    def search(b, p, depth, alpha, beta, empties):
        ms = moves(b)
        if not ms:
            return 0
        if depth == 0:
            return evaluate(b)
        ms = order(b, ms, p)
        if p == 'X':
            best = -10**9
            for r, c in ms:
                b[r][c] = 'X'
                if winner(b) == 'X':
                    v = 1000 + empties - 1
                else:
                    v = search(b, 'Y', depth - 1, alpha, beta, empties - 1)
                b[r][c] = ''
                if v > best:
                    best = v
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        else:
            best = 10**9
            for r, c in ms:
                b[r][c] = 'Y'
                if winner(b) == 'Y':
                    v = -1000 - (empties - 1)
                else:
                    v = search(b, 'X', depth - 1, alpha, beta, empties - 1)
                b[r][c] = ''
                if v < best:
                    best = v
                beta = min(beta, best)
                if alpha >= beta:
                    break
            return best

    b = [row[:] for row in board]
    ms = moves(b)
    e = len(ms)
    depth = 4 if e > 8 else e
    best = None
    bv = -10**9
    alpha = -10**9
    for r, c in order(b, ms, 'X'):
        b[r][c] = 'X'
        if winner(b) == 'X':
            v = 1000 + e - 1
        else:
            v = search(b, 'Y', depth - 1, alpha, 10**9, e - 1)
        b[r][c] = ''
        if v > bv:
            bv = v
            best = (r, c)
        alpha = max(alpha, bv)
    return best
