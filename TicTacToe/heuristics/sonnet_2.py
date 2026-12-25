def myHeuristic(board):
    lines = [
        [(0,0),(0,1),(0,2)],
        [(1,0),(1,1),(1,2)],
        [(2,0),(2,1),(2,2)],
        [(0,0),(1,0),(2,0)],
        [(0,1),(1,1),(2,1)],
        [(0,2),(1,2),(2,2)],
        [(0,0),(1,1),(2,2)],
        [(0,2),(1,1),(2,0)],
    ]
    order = [(1,1),(0,0),(0,2),(2,0),(2,2),(0,1),(1,0),(1,2),(2,1)]

    def winner(b):
        for l in lines:
            a, c, d = (b[r][k] for r, k in l)
            if a != '' and a == c == d:
                return a
        return None

    def moves(b):
        return [(r, c) for r, c in order if b[r][c] == '']

    def search(b, player, depth, alpha, beta):
        w = winner(b)
        if w == 'X':
            return 10 - depth
        if w == 'Y':
            return depth - 10
        ms = moves(b)
        if not ms:
            return 0
        if player == 'X':
            best = -100
            for r, c in ms:
                b[r][c] = 'X'
                v = search(b, 'Y', depth + 1, alpha, beta)
                b[r][c] = ''
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = 100
            for r, c in ms:
                b[r][c] = 'Y'
                v = search(b, 'X', depth + 1, alpha, beta)
                b[r][c] = ''
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    b = [row[:] for row in board]
    best_move = None
    best_val = -1000
    for r, c in moves(b):
        b[r][c] = 'X'
        v = search(b, 'Y', 1, -100, 100)
        b[r][c] = ''
        if v > best_val:
            best_val = v
            best_move = (r, c)
    if best_move is None:
        for r in range(3):
            for c in range(3):
                if board[r][c] == '':
                    return (r, c)
    return best_move
