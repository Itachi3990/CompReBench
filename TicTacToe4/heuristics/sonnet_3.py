def myHeuristic(board):
    import math
    N = 4
    lines = []
    for i in range(N):
        lines.append([(i, j) for j in range(N)])
        lines.append([(j, i) for j in range(N)])
    lines.append([(i, i) for i in range(N)])
    lines.append([(i, N - 1 - i) for i in range(N)])

    b = [row[:] for row in board]
    W = [0, 1, 5, 30, 0]

    def winner():
        for ln in lines:
            v = b[ln[0][0]][ln[0][1]]
            if v != '' and all(b[r][c] == v for r, c in ln):
                return v
        return None

    def evaluate():
        s = 0
        for ln in lines:
            x = y = 0
            for r, c in ln:
                if b[r][c] == 'X':
                    x += 1
                elif b[r][c] == 'Y':
                    y += 1
            if x and not y:
                s += W[x]
            elif y and not x:
                s -= W[y]
        return s

    order = sorted([(r, c) for r in range(N) for c in range(N)],
                   key=lambda p: abs(p[0] - 1.5) + abs(p[1] - 1.5))

    def search(player, depth, alpha, beta, empties):
        w = winner()
        if w == 'X':
            return 1000 + empties
        if w == 'Y':
            return -1000 - empties
        if empties == 0:
            return 0
        if depth == 0:
            return evaluate()
        if player == 'X':
            best = -math.inf
            for r, c in order:
                if b[r][c] == '':
                    b[r][c] = 'X'
                    v = search('Y', depth - 1, alpha, beta, empties - 1)
                    b[r][c] = ''
                    if v > best:
                        best = v
                    if best > alpha:
                        alpha = best
                    if alpha >= beta:
                        break
            return best
        else:
            best = math.inf
            for r, c in order:
                if b[r][c] == '':
                    b[r][c] = 'Y'
                    v = search('X', depth - 1, alpha, beta, empties - 1)
                    b[r][c] = ''
                    if v < best:
                        best = v
                    if best < beta:
                        beta = best
                    if alpha >= beta:
                        break
            return best

    empties = sum(1 for r in range(N) for c in range(N) if b[r][c] == '')
    depth = 4 if empties > 8 else 100

    best_move = None
    best_val = -math.inf
    alpha = -math.inf
    for r, c in order:
        if b[r][c] == '':
            b[r][c] = 'X'
            v = search('Y', depth - 1, alpha, math.inf, empties - 1)
            b[r][c] = ''
            if best_move is None or v > best_val:
                best_val = v
                best_move = (r, c)
            if best_val > alpha:
                alpha = best_val
    return best_move
