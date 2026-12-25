import sys

ROWS, COLS = 7, 13
MAX_DEPTH = 10
NODE_BUDGET = 50000
ENDGAME = 26


class _Budget(Exception):
    pass


def _lands_of(r, c):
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


def _cnt(b, lr, lc):
    n = 0
    if b[lr - 1][lc] != '': n += 1
    if b[lr + 1][lc] != '': n += 1
    if b[lr][lc - 1] != '': n += 1
    if b[lr][lc + 1] != '': n += 1
    return n


def _empty_slots(b):
    return [(r, c) for r in range(ROWS) for c in range(COLS)
            if (r + c) % 2 == 1 and b[r][c] == '']


def _captures(b, r, c):
    return [l for l in _lands_of(r, c) if b[l[0]][l[1]] == '' and _cnt(b, l[0], l[1]) == 3]


def _ordered(b, slots, only_captures=False):
    caps, safe, bad = [], [], []
    for (r, c) in slots:
        k = len(_captures(b, r, c))
        if k:
            caps.append((-k, r, c))
        elif not only_captures:
            ok = True
            for l in _lands_of(r, c):
                if b[l[0]][l[1]] == '' and _cnt(b, l[0], l[1]) == 2:
                    ok = False
                    break
            (safe if ok else bad).append((0, r, c))
    caps.sort()
    out = [(r, c) for _, r, c in caps]
    out += [(r, c) for _, r, c in safe]
    if bad:
        # least damaging: fewer lands made 3-fenced
        def dmg(m):
            return sum(1 for l in _lands_of(*m)
                       if b[l[0]][l[1]] == '' and _cnt(b, l[0], l[1]) == 2)
        bad2 = sorted([(r, c) for _, r, c in bad], key=dmg)
        out += bad2
    return out


def _play(b, r, c, who):
    caps = _captures(b, r, c)
    b[r][c] = 'w' if r % 2 == 0 else '3'
    for (lr, lc) in caps:
        b[lr][lc] = who
    return caps


def _undo(b, r, c, caps):
    b[r][c] = ''
    for (lr, lc) in caps:
        b[lr][lc] = ''


def _search(b, depth, alpha, beta, maxing, diff, ctr):
    ctr[0] += 1
    if ctr[0] > NODE_BUDGET:
        raise _Budget()
    slots = _empty_slots(b)
    if not slots:
        return diff
    who = 'X' if maxing else 'Y'
    sign = 1 if maxing else -1
    if depth <= 0:
        moves = _ordered(b, slots, True)
        if not moves:
            return diff
        best = diff  # stand-pat (mover may stop capturing)
        # stand-pat is an approximation: mover may concede rest
        if maxing:
            if best >= beta:
                return best
            alpha = max(alpha, best)
        else:
            if best <= alpha:
                return best
            beta = min(beta, best)
    else:
        moves = _ordered(b, slots)
        best = -10**9 if maxing else 10**9
    for (r, c) in moves:
        caps = _play(b, r, c, who)
        nd = diff + sign * len(caps)
        if caps:
            v = _search(b, depth, alpha, beta, maxing, nd, ctr)
        else:
            v = _search(b, depth - 1, alpha, beta, not maxing, nd, ctr)
        _undo(b, r, c, caps)
        if maxing:
            if v > best:
                best = v
            if best > alpha:
                alpha = best
        else:
            if v < best:
                best = v
            if best < beta:
                beta = best
        if alpha >= beta:
            break
    return best


def myHeuristic(board):
    b = [row[:] for row in board]
    slots = _empty_slots(b)
    if not slots:
        return (0, 1)
    diff = sum(1 for r in range(1, ROWS, 2) for c in range(1, COLS, 2) if b[r][c] == 'X') - \
           sum(1 for r in range(1, ROWS, 2) for c in range(1, COLS, 2) if b[r][c] == 'Y')
    rem = len(slots)
    max_depth = rem if rem <= ENDGAME else MAX_DEPTH
    root_moves = _ordered(b, slots)
    best_move = root_moves[0]
    for d in range(1, max_depth + 1):
        ctr = [0]
        try:
            cur_best, cur_val = None, -10**9
            alpha = -10**9
            for (r, c) in root_moves:
                caps = _play(b, r, c, 'X')
                nd = diff + len(caps)
                if caps:
                    v = _search(b, d, alpha, 10**9, True, nd, ctr)
                else:
                    v = _search(b, d - 1, alpha, 10**9, False, nd, ctr)
                _undo(b, r, c, caps)
                if v > cur_val:
                    cur_val, cur_best = v, (r, c)
                    alpha = max(alpha, v)
            if cur_best is not None:
                best_move = cur_best
                # search best move first next iteration
                root_moves = [best_move] + [m for m in root_moves if m != best_move]
        except _Budget:
            # restore board state (copy was mutated mid-search)
            b = [row[:] for row in board]
            break
    return best_move
