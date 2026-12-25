import sys

def myHeuristic(board):
    sys.setrecursionlimit(10000)
    R, C = 7, 13
    slots = []
    sid = {}
    for r in range(R):
        for c in range(C):
            if (r + c) % 2 == 1:
                sid[(r, c)] = len(slots)
                slots.append((r, c))
    N = len(slots)
    adj = [[] for _ in range(N)]  # land indices adjacent to slot
    lands = []
    for r in range(1, R, 2):
        for c in range(1, C, 2):
            li = len(lands)
            sl = [sid[(r - 1, c)], sid[(r + 1, c)], sid[(r, c - 1)], sid[(r, c + 1)]]
            lands.append((r, c, sl))
            for s in sl:
                adj[s].append(li)
    planted = [board[r][c] != '' for (r, c) in slots]
    cnt = [0] * len(lands)
    diff = 0
    for li, (r, c, sl) in enumerate(lands):
        cnt[li] = sum(1 for s in sl if planted[s])
        if board[r][c] == 'X':
            diff += 1
        elif board[r][c] == 'Y':
            diff -= 1
    remaining = sum(1 for p in planted if not p)
    n3 = [sum(1 for x in cnt if x == 3)]
    st = {'nodes': 0, 'diff': diff, 'rem': remaining}

    class Budget(Exception):
        pass

    BUDGET = 50000

    def plant(s):
        planted[s] = True
        caps = 0
        for li in adj[s]:
            if cnt[li] == 3:
                n3[0] -= 1
                caps += 1
            cnt[li] += 1
            if cnt[li] == 3:
                n3[0] += 1
        st['rem'] -= 1
        return caps

    def unplant(s):
        planted[s] = False
        for li in adj[s]:
            if cnt[li] == 3:
                n3[0] -= 1
            cnt[li] -= 1
            if cnt[li] == 3:
                n3[0] += 1
        st['rem'] += 1

    def ordered():
        caps, safe, unsafe = [], [], []
        for s in range(N):
            if planted[s]:
                continue
            a = adj[s]
            if any(cnt[li] == 3 for li in a):
                caps.append(s)
            elif any(cnt[li] == 2 for li in a):
                unsafe.append((sum(1 for li in a if cnt[li] == 2), s))
            else:
                safe.append(s)
        unsafe.sort()
        return caps + safe + [s for _, s in unsafe]

    def ab(depth, isX, alpha, beta):
        st['nodes'] += 1
        if st['nodes'] > BUDGET:
            raise Budget()
        if st['rem'] == 0:
            return st['diff']
        if depth <= 0 and n3[0] == 0:
            return st['diff']
        moves = ordered()
        if isX:
            best = -10 ** 9
            for s in moves:
                caps = plant(s)
                if caps:
                    st['diff'] += caps
                    v = ab(depth, True, alpha, beta)
                    st['diff'] -= caps
                else:
                    v = ab(depth - 1, False, alpha, beta)
                unplant(s)
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = 10 ** 9
            for s in moves:
                caps = plant(s)
                if caps:
                    st['diff'] -= caps
                    v = ab(depth, False, alpha, beta)
                    st['diff'] += caps
                else:
                    v = ab(depth - 1, True, alpha, beta)
                unplant(s)
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    root_moves = ordered()
    best_move = root_moves[0]
    limit = remaining if remaining <= 26 else 10
    for d in range(1, limit + 1):
        st['nodes'] = 0
        try:
            cur_best = None
            cur_val = -10 ** 9
            alpha = -10 ** 9
            for s in root_moves:
                caps = plant(s)
                if caps:
                    st['diff'] += caps
                    v = ab(d, True, alpha, 10 ** 9)
                    st['diff'] -= caps
                else:
                    v = ab(d - 1, False, alpha, 10 ** 9)
                unplant(s)
                if v > cur_val:
                    cur_val = v
                    cur_best = s
                if cur_val > alpha:
                    alpha = cur_val
            best_move = cur_best
            # put best first for next iteration
            root_moves.remove(best_move)
            root_moves.insert(0, best_move)
        except Budget:
            # restore state after aborted search
            for s in range(N):
                planted[s] = (board[slots[s][0]][slots[s][1]] != '')
            for li, (r, c, sl) in enumerate(lands):
                cnt[li] = sum(1 for s in sl if planted[s])
            n3[0] = sum(1 for x in cnt if x == 3)
            st['rem'] = remaining
            st['diff'] = diff
            break
    return slots[best_move]
