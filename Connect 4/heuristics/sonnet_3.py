import time

ROWS, COLS = 6, 7
MAX_DEPTH = 6
NODE_BUDGET = 150000
ORDER = [3, 2, 4, 1, 5, 0, 6]
DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]


class _Budget(Exception):
    pass


def _valid(board):
    return [c for c in ORDER if board[0][c] == '']


def _drop(board, c, s):
    for r in range(ROWS - 1, -1, -1):
        if board[r][c] == '':
            board[r][c] = s
            return r
    return -1


def _wins(board, r, c, s):
    for dr, dc in DIRS:
        n = 1
        for sg in (1, -1):
            rr, cc = r + dr * sg, c + dc * sg
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == s:
                n += 1
                rr += dr * sg
                cc += dc * sg
        if n >= 4:
            return True
    return False


def _eval(board):
    score = 0
    for r in range(ROWS):
        if board[r][3] == 'X':
            score += 3
        elif board[r][3] == 'Y':
            score -= 3
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in DIRS:
                er, ec = r + 3 * dr, c + 3 * dc
                if not (0 <= er < ROWS and 0 <= ec < COLS):
                    continue
                x = y = 0
                for k in range(4):
                    v = board[r + k * dr][c + k * dc]
                    if v == 'X':
                        x += 1
                    elif v == 'Y':
                        y += 1
                if x and y:
                    continue
                if x:
                    score += (0, 1, 5, 30, 0)[x]
                elif y:
                    score -= (0, 1, 5, 40, 0)[y]
    return score


WIN = 1000000


def _search(board, depth, alpha, beta, player, cnt):
    cnt[0] += 1
    if cnt[0] > NODE_BUDGET:
        raise _Budget()
    moves = _valid(board)
    if not moves:
        return 0
    # immediate win check
    for c in moves:
        r = _drop(board, c, player)
        w = _wins(board, r, c, player)
        board[r][c] = ''
        if w:
            return (WIN + depth) if player == 'X' else -(WIN + depth)
    if depth == 0:
        return _eval(board)
    if player == 'X':
        best = -10 * WIN
        for c in moves:
            r = _drop(board, c, 'X')
            v = _search(board, depth - 1, alpha, beta, 'Y', cnt)
            board[r][c] = ''
            if v > best:
                best = v
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    else:
        best = 10 * WIN
        for c in moves:
            r = _drop(board, c, 'Y')
            v = _search(board, depth - 1, alpha, beta, 'X', cnt)
            board[r][c] = ''
            if v < best:
                best = v
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best


def myHeuristic(board):
    board = [row[:] for row in board]
    moves = _valid(board)
    if not moves:
        return 0
    # immediate win
    for c in moves:
        r = _drop(board, c, 'X')
        w = _wins(board, r, c, 'X')
        board[r][c] = ''
        if w:
            return c
    # block opponent win
    blocks = []
    for c in moves:
        r = _drop(board, c, 'Y')
        w = _wins(board, r, c, 'Y')
        board[r][c] = ''
        if w:
            blocks.append(c)
    if len(blocks) == 1:
        return blocks[0]
    best_move = blocks[0] if blocks else moves[0]
    if blocks:
        return best_move
    for depth in range(1, MAX_DEPTH + 1):
        cnt = [0]
        cur_best, cur_val = None, -10 * WIN
        alpha = -10 * WIN
        try:
            for c in moves:
                r = _drop(board, c, 'X')
                v = _search(board, depth - 1, alpha, 10 * WIN, 'Y', cnt)
                board[r][c] = ''
                if v > cur_val:
                    cur_val, cur_best = v, c
                alpha = max(alpha, cur_val)
        except _Budget:
            # restore board
            board = [row[:] for row in board]
            break
        if cur_best is not None:
            best_move = cur_best
            if cur_val >= WIN:
                break
    # make sure the move is valid
    if board[0][best_move] != '':
        best_move = moves[0]
    return best_move
