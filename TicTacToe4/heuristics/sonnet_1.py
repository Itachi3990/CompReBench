def myHeuristic(board):
    lines = []
    for i in range(4):
        lines.append([(i, j) for j in range(4)])
        lines.append([(j, i) for j in range(4)])
    lines.append([(i, i) for i in range(4)])
    lines.append([(i, 3 - i) for i in range(4)])

    def winner(b):
        for l in lines:
            v = b[l[0][0]][l[0][1]]
            if v != '' and all(b[r][c] == v for r, c in l):
                return v
        return None

    def evaluate(b):
        s = 0
        for l in lines:
            x = sum(1 for r, c in l if b[r][c] == 'X')
            y = sum(1 for r, c in l if b[r][c] == 'Y')
            if x and not y:
                s += 10 ** x
            elif y and not x:
                s -= 10 ** y
        return s

    order = [(1, 1), (1, 2), (2, 1), (2, 2), (0, 0), (0, 3), (3, 0), (3, 3),
             (0, 1), (0, 2), (1, 0), (1, 3), (2, 0), (2, 3), (3, 1), (3, 2)]

    def search(b, player, depth, alpha, beta, empties):
        w = winner(b)
        if w == 'X':
            return 10000 + empties
        if w == 'Y':
            return -10000 - empties
        if empties == 0:
            return 0
        if depth == 0:
            return evaluate(b)
        if player == 'X':
            best = -10**9
            for r, c in order:
                if b[r][c] == '':
                    b[r][c] = 'X'
                    v = search(b, 'Y', depth - 1, alpha, beta, empties - 1)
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
            for r, c in order:
                if b[r][c] == '':
                    b[r][c] = 'Y'
                    v = search(b, 'X', depth - 1, alpha, beta, empties - 1)
                    b[r][c] = ''
                    if v < best:
                        best = v
                    if best < beta:
                        beta = best
                    if alpha >= beta:
                        break
            return best

    empties = sum(1 for r in range(4) for c in range(4) if board[r][c] == '')
    depth = 4 if empties > 8 else 100
    best = None
    bestv = -10**9
    alpha = -10**9
    for r, c in order:
        if board[r][c] == '':
            board[r][c] = 'X'
            v = search(board, 'Y', depth - 1, alpha, 10**9, empties - 1)
            board[r][c] = ''
            if v > bestv:
                bestv = v
                best = (r, c)
            if bestv > alpha:
                alpha = bestv
    return best
