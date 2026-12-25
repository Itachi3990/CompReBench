import time

N = 5
WINS = 100000

def _legal(board):
    return [c for c in (2, 1, 3, 0, 4) if board[0][c] == '']

def _drop(board, c, s):
    for r in range(N - 1, -1, -1):
        if board[r][c] == '':
            board[r][c] = s
            return r
    return -1

def _wins_at(board, r, c, s):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for sg in (1, -1):
            rr, cc = r + dr * sg, c + dc * sg
            while 0 <= rr < N and 0 <= cc < N and board[rr][cc] == s:
                cnt += 1
                rr += dr * sg
                cc += dc * sg
        if cnt >= 3:
            return True
    return False

_WINDOWS = []
for _r in range(N):
    for _c in range(N):
        for _dr, _dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            _er, _ec = _r + 2 * _dr, _c + 2 * _dc
            if 0 <= _er < N and 0 <= _ec < N:
                _WINDOWS.append([(_r + k * _dr, _c + k * _dc) for k in range(3)])

def _eval(board):
    sc = 0
    for w in _WINDOWS:
        x = y = 0
        for (r, c) in w:
            v = board[r][c]
            if v == 'X':
                x += 1
            elif v == 'Y':
                y += 1
        if x and not y:
            sc += 10 if x == 2 else 1
        elif y and not x:
            sc -= 10 if y == 2 else 1
    for r in range(N):
        if board[r][2] == 'X':
            sc += 2
        elif board[r][2] == 'Y':
            sc -= 2
    return sc

class _Budget(Exception):
    pass

def myHeuristic(board):
    board = [row[:] for row in board]
    moves = _legal(board)
    if len(moves) == 1:
        return moves[0]

    # immediate win
    for c in moves:
        r = _drop(board, c, 'X')
        w = _wins_at(board, r, c, 'X')
        board[r][c] = ''
        if w:
            return c
    # immediate block
    for c in moves:
        r = _drop(board, c, 'Y')
        w = _wins_at(board, r, c, 'Y')
        board[r][c] = ''
        if w:
            return c

    state = {'n': 0}
    LIMIT = 150000

    def search(depth, alpha, beta, player, ply):
        # returns score from X's perspective
        state['n'] += 1
        if state['n'] > LIMIT:
            raise _Budget()
        mv = _legal(board)
        if not mv:
            return 0
        opp = 'Y' if player == 'X' else 'X'
        # immediate win check
        for c in mv:
            r = _drop(board, c, player)
            w = _wins_at(board, r, c, player)
            board[r][c] = ''
            if w:
                return (WINS - ply) if player == 'X' else -(WINS - ply)
        if depth == 0:
            return _eval(board)
        if player == 'X':
            best = -10**9
            for c in mv:
                r = _drop(board, c, 'X')
                v = search(depth - 1, alpha, beta, 'Y', ply + 1)
                board[r][c] = ''
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = 10**9
            for c in mv:
                r = _drop(board, c, 'Y')
                v = search(depth - 1, alpha, beta, 'X', ply + 1)
                board[r][c] = ''
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    best_move = moves[0]
    for depth in range(1, 9):
        state['n'] = 0
        try:
            cur_best, cur_move = -10**9, None
            alpha = -10**9
            for c in moves:
                r = _drop(board, c, 'X')
                try:
                    v = search(depth - 1, alpha, 10**9, 'Y', 1)
                finally:
                    board[r][c] = ''
                if v > cur_best:
                    cur_best, cur_move = v, c
                if cur_best > alpha:
                    alpha = cur_best
            best_move = cur_move
            if cur_best >= WINS - 50 or cur_best <= -(WINS - 50):
                break
        except _Budget:
            break
    return best_move
