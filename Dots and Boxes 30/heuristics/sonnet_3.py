import random

ROWS, COLS = 9, 11
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50000
ENDGAME_EXACT_FENCES = 20


class _Budget(Exception):
    pass


def _adj(r, c):
    res = []
    if r % 2 == 0:
        if r - 1 >= 1:
            res.append((r - 1, c))
        if r + 1 <= 7:
            res.append((r + 1, c))
    else:
        if c - 1 >= 1:
            res.append((r, c - 1))
        if c + 1 <= 9:
            res.append((r, c + 1))
    return res


def _sides(b, r, c):
    return ((b[r - 1][c] != '') + (b[r + 1][c] != '') +
            (b[r][c - 1] != '') + (b[r][c + 1] != ''))


def _empty_moves(b):
    return [(r, c) for r in range(ROWS) for c in range(COLS)
            if (r + c) % 2 == 1 and b[r][c] == '']


def _apply(b, mv, p):
    r, c = mv
    b[r][c] = 'w' if r % 2 == 0 else '3'
    claimed = []
    for (lr, lc) in _adj(r, c):
        if b[lr][lc] == '' and _sides(b, lr, lc) == 4:
            b[lr][lc] = p
            claimed.append((lr, lc))
    return claimed


def _undo(b, mv, claimed):
    for (lr, lc) in claimed:
        b[lr][lc] = ''
    b[mv[0]][mv[1]] = ''


def _captures(b, mv):
    for (lr, lc) in _adj(*mv):
        if b[lr][lc] == '' and _sides(b, lr, lc) == 3:
            return True
    return False


def _gives(b, mv):
    # would planting create a 3-sided land (gift to opponent)
    for (lr, lc) in _adj(*mv):
        if b[lr][lc] == '' and _sides(b, lr, lc) == 2:
            return True
    return False


def _ordered(b, moves):
    caps, safe, bad = [], [], []
    for m in moves:
        if _captures(b, m):
            caps.append(m)
        elif _gives(b, m):
            bad.append(m)
        else:
            safe.append(m)
    return caps, safe, bad


def myHeuristic(board):
    b = [row[:] for row in board]
    moves = _empty_moves(b)
    if len(moves) == 1:
        return moves[0]
    score = [0, 0]
    for r in range(1, 8, 2):
        for c in range(1, 10, 2):
            if b[r][c] == 'X':
                score[0] += 1
            elif b[r][c] == 'Y':
                score[1] += 1
    state = {'diff': score[0] - score[1], 'nodes': 0}

    def ab(isX, depth, alpha, beta):
        state['nodes'] += 1
        if state['nodes'] > NODE_BUDGET:
            raise _Budget()
        ms = _empty_moves(b)
        if not ms:
            return state['diff']
        caps, safe, bad = _ordered(b, ms)
        if depth <= 0:
            if not caps:
                return state['diff']
            cand = caps
            best = state['diff']  # stand pat
            if isX:
                alpha = max(alpha, best)
            else:
                beta = min(beta, best)
            if alpha >= beta:
                return best
        else:
            cand = caps + safe + bad
            best = -10**9 if isX else 10**9
        p = 'X' if isX else 'Y'
        sgn = 1 if isX else -1
        for m in cand:
            cl = _apply(b, m, p)
            state['diff'] += sgn * len(cl)
            try:
                if cl:
                    v = ab(isX, depth, alpha, beta)
                else:
                    v = ab(not isX, depth - 1, alpha, beta)
            finally:
                state['diff'] -= sgn * len(cl)
                _undo(b, m, cl)
            if isX:
                if v > best:
                    best = v
                alpha = max(alpha, best)
            else:
                if v < best:
                    best = v
                beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    # fallback greedy move
    caps, safe, bad = _ordered(b, moves)
    if caps:
        best_move = caps[0]
    elif safe:
        best_move = random.choice(safe)
    else:
        best_move = bad[0]

    n = len(moves)
    limit = n if n <= ENDGAME_EXACT_FENCES else MAX_SEARCH_DEPTH
    prev_best = None
    for d in range(1, limit + 1):
        state['nodes'] = 0
        try:
            c2, s2, b2 = _ordered(b, moves)
            order = c2 + s2 + b2
            if prev_best in order:
                order.remove(prev_best)
                order.insert(0, prev_best)
            bv, bm = -10**9, None
            alpha = -10**9
            for m in order:
                cl = _apply(b, m, 'X')
                state['diff'] += len(cl)
                try:
                    if cl:
                        v = ab(True, d, alpha, 10**9)
                    else:
                        v = ab(False, d - 1, alpha, 10**9)
                finally:
                    state['diff'] -= len(cl)
                    _undo(b, m, cl)
                if v > bv:
                    bv, bm = v, m
                alpha = max(alpha, bv)
            if bm is not None:
                best_move = bm
                prev_best = bm
        except _Budget:
            break
    return best_move
