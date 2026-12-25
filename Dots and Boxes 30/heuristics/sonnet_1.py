import sys

ROWS, COLS = 9, 11
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50000
ENDGAME_EXACT_FENCES = 20


class _Budget(Exception):
    pass


def _adj(r, c):
    res = []
    if r % 2 == 0:
        if r > 0:
            res.append((r - 1, c))
        if r < ROWS - 1:
            res.append((r + 1, c))
    else:
        if c > 0:
            res.append((r, c - 1))
        if c < COLS - 1:
            res.append((r, c + 1))
    return res


ADJ = {}
for _r in range(ROWS):
    for _c in range(COLS):
        if (_r + _c) % 2 == 1:
            ADJ[(_r, _c)] = _adj(_r, _c)


def myHeuristic(board):
    sys.setrecursionlimit(10000)
    b = [row[:] for row in board]
    cnt = {}
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            n = 0
            for (rr, cc) in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if b[rr][cc] != '':
                    n += 1
            cnt[(r, c)] = n
    moves = [m for m in ADJ if b[m[0]][m[1]] == '']
    score = [0]  # X - Y
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            if b[r][c] == 'X':
                score[0] += 1
            elif b[r][c] == 'Y':
                score[0] -= 1

    def play(m, p):
        r, c = m
        b[r][c] = 'w' if r % 2 == 0 else '3'
        claimed = []
        for l in ADJ[m]:
            cnt[l] += 1
            if cnt[l] == 4:
                b[l[0]][l[1]] = p
                claimed.append(l)
        score[0] += len(claimed) if p == 'X' else -len(claimed)
        return claimed

    def undo(m, p, claimed):
        r, c = m
        for l in claimed:
            b[l[0]][l[1]] = ''
        for l in ADJ[m]:
            cnt[l] -= 1
        b[r][c] = ''
        score[0] -= len(claimed) if p == 'X' else -len(claimed)

    def ordered(ms):
        caps, safe, bad = [], [], []
        for m in ms:
            ls = ADJ[m]
            if any(cnt[l] == 3 for l in ls):
                caps.append(m)
            elif any(cnt[l] == 2 for l in ls):
                bad.append(m)
            else:
                safe.append(m)
        return caps + safe + bad

    nodes = [0]

    def search(ms, depth, p, alpha, beta):
        nodes[0] += 1
        if nodes[0] > NODE_BUDGET:
            raise _Budget()
        if not ms:
            return score[0]
        if depth <= 0:
            threes = sum(1 for l in cnt if cnt[l] == 3 and b[l[0]][l[1]] == '')
            return score[0] + (threes if p == 'X' else -threes)
        order = ordered(ms)
        if p == 'X':
            best = -10 ** 9
            for m in order:
                rest = [x for x in ms if x != m]
                cl = play(m, 'X')
                if cl:
                    v = search(rest, depth, 'X', alpha, beta)
                else:
                    v = search(rest, depth - 1, 'Y', alpha, beta)
                undo(m, 'X', cl)
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = 10 ** 9
            for m in order:
                rest = [x for x in ms if x != m]
                cl = play(m, 'Y')
                if cl:
                    v = search(rest, depth, 'Y', alpha, beta)
                else:
                    v = search(rest, depth - 1, 'X', alpha, beta)
                undo(m, 'Y', cl)
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    root_order = ordered(moves)
    best_move = root_order[0]
    limit = MAX_SEARCH_DEPTH
    if len(moves) <= ENDGAME_EXACT_FENCES:
        limit = len(moves)
    limit = max(1, limit)

    for d in range(1, limit + 1):
        nodes[0] = 0
        try:
            cur_best, cur_val = None, -10 ** 9
            alpha = -10 ** 9
            for m in root_order:
                rest = [x for x in moves if x != m]
                cl = play(m, 'X')
                try:
                    if cl:
                        v = search(rest, d, 'X', alpha, 10 ** 9)
                    else:
                        v = search(rest, d - 1, 'Y', alpha, 10 ** 9)
                finally:
                    undo(m, 'X', cl)
                if v > cur_val:
                    cur_val, cur_best = v, m
                if cur_val > alpha:
                    alpha = cur_val
            if cur_best is not None:
                best_move = cur_best
                # search best move first next iteration
                root_order = [best_move] + [x for x in root_order if x != best_move]
        except _Budget:
            break
    return best_move
