import sys

ROWS, COLS = 7, 13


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


_ADJ = {}
for _r in range(ROWS):
    for _c in range(COLS):
        if (_r + _c) % 2 == 1:
            _ADJ[(_r, _c)] = _adj(_r, _c)


def _cnt(b, lr, lc):
    n = 0
    if b[lr - 1][lc]: n += 1
    if b[lr + 1][lc]: n += 1
    if b[lr][lc - 1]: n += 1
    if b[lr][lc + 1]: n += 1
    return n


def myHeuristic(board):
    b = [row[:] for row in board]
    slots = list(_ADJ.keys())
    score = [0, 0]  # X, Y
    for r in range(1, ROWS, 2):
        for c in range(1, COLS, 2):
            if b[r][c] == 'X': score[0] += 1
            elif b[r][c] == 'Y': score[1] += 1

    def empties():
        return [s for s in slots if b[s[0]][s[1]] == '']

    def classify(moves):
        caps, safe, sac = [], [], []
        for (r, c) in moves:
            cap = False
            bad = False
            for (lr, lc) in _ADJ[(r, c)]:
                if b[lr][lc] == '':
                    n = _cnt(b, lr, lc)
                    if n == 3: cap = True
                    elif n == 2: bad = True
            if cap: caps.append((r, c))
            elif bad: sac.append((r, c))
            else: safe.append((r, c))
        return caps, safe, sac

    def play(r, c, p):
        ch = 'w' if r % 2 == 0 else '3'
        b[r][c] = ch
        claimed = []
        for (lr, lc) in _ADJ[(r, c)]:
            if b[lr][lc] == '' and _cnt(b, lr, lc) == 4:
                b[lr][lc] = 'X' if p == 0 else 'Y'
                score[p] += 1
                claimed.append((lr, lc))
        return claimed

    def undo(r, c, p, claimed):
        for (lr, lc) in claimed:
            b[lr][lc] = ''
            score[p] -= 1
        b[r][c] = ''

    state = {'n': 0, 'limit': 50000}

    def search(p, depth, alpha, beta):
        state['n'] += 1
        if state['n'] > state['limit']:
            raise _Budget()
        moves = empties()
        diff = score[0] - score[1]
        if not moves:
            return diff
        caps, safe, sac = classify(moves)
        if depth <= 0:
            if not caps:
                return diff
            order = caps
            # stand pat
            if p == 0:
                best = diff
                if best >= beta: return best
                alpha = max(alpha, best)
            else:
                best = diff
                if best <= alpha: return best
                beta = min(beta, best)
        else:
            order = caps + safe + sac
            best = -10**9 if p == 0 else 10**9
        capset = set(caps)
        for (r, c) in order:
            cl = play(r, c, p)
            if cl:
                v = search(p, depth, alpha, beta)
            else:
                v = search(1 - p, depth - 1, alpha, beta)
            undo(r, c, p, cl)
            if p == 0:
                if v > best: best = v
                if best > alpha: alpha = best
            else:
                if v < best: best = v
                if best < beta: beta = best
            if alpha >= beta:
                break
        return best

    moves = empties()
    caps, safe, sac = classify(moves)
    ordered = caps + safe + sac
    best_move = ordered[0]
    if len(ordered) == 1:
        return best_move

    remaining = len(moves)
    max_depth = remaining if remaining <= 26 else 10

    for d in range(1, max_depth + 1):
        state['n'] = 0
        try:
            alpha, beta = -10**9, 10**9
            cur_best, cur_move = -10**9, None
            for (r, c) in ordered:
                cl = play(r, c, 0)
                try:
                    if cl:
                        v = search(0, d, alpha, beta)
                    else:
                        v = search(1, d - 1, alpha, beta)
                finally:
                    undo(r, c, 0, cl)
                if v > cur_best:
                    cur_best, cur_move = v, (r, c)
                if cur_best > alpha:
                    alpha = cur_best
            if cur_move is not None:
                best_move = cur_move
                # put best first for next iteration
                ordered.remove(cur_move)
                ordered.insert(0, cur_move)
        except _Budget:
            break
    return best_move
