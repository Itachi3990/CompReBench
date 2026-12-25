def myHeuristic(board):
    lines = [((0,0),(0,1),(0,2)),((1,0),(1,1),(1,2)),((2,0),(2,1),(2,2)),
             ((0,0),(1,0),(2,0)),((0,1),(1,1),(2,1)),((0,2),(1,2),(2,2)),
             ((0,0),(1,1),(2,2)),((0,2),(1,1),(2,0))]

    def winner(b):
        for l in lines:
            a, c, d = (b[r][k] for r, k in l)
            if a != '' and a == c == d:
                return a
        return None

    def empties(b):
        return [(r, c) for r in range(3) for c in range(3) if b[r][c] == '']

    def search(b, turn, depth, alpha, beta):
        w = winner(b)
        if w == 'X':
            return 10 - depth
        if w == 'Y':
            return depth - 10
        em = empties(b)
        if not em:
            return 0
        if turn == 'X':
            best = -100
            for r, c in em:
                b[r][c] = 'X'
                v = search(b, 'Y', depth + 1, alpha, beta)
                b[r][c] = ''
                best = max(best, v)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        else:
            best = 100
            for r, c in em:
                b[r][c] = 'Y'
                v = search(b, 'X', depth + 1, alpha, beta)
                b[r][c] = ''
                best = min(best, v)
                beta = min(beta, best)
                if alpha >= beta:
                    break
            return best

    b = [row[:] for row in board]
    pref = {(1,1): 3, (0,0): 2, (0,2): 2, (2,0): 2, (2,2): 2}
    moves = sorted(empties(b), key=lambda m: -pref.get(m, 1))
    best_move = moves[0]
    best_val = -1000
    for r, c in moves:
        b[r][c] = 'X'
        v = search(b, 'Y', 1, -100, 100)
        b[r][c] = ''
        if v > best_val:
            best_val = v
            best_move = (r, c)
    return best_move
