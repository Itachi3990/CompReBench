import math

ROWS = 7
COLS = 6
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
INF = math.inf
WIN_SCORE = 1_000_000
NODE_BUDGET = 25_000
MAX_DEPTH = 7
EXACT_THRESHOLD = 11

# Positional weights: corners > edges > interior
W = [[0] * COLS for _ in range(ROWS)]
for _r in range(ROWS):
    for _c in range(COLS):
        on_row_edge = _r in (0, ROWS - 1)
        on_col_edge = _c in (0, COLS - 1)
        if on_row_edge and on_col_edge:
            W[_r][_c] = 5
        elif on_row_edge or on_col_edge:
            W[_r][_c] = 3
        else:
            W[_r][_c] = 1


class _BudgetExceeded(Exception):
    pass


def _flips(b, r, c, s):
    """Return list of opponent cells that would be converted if s plays at (r,c)."""
    if b[r][c] != '':
        return []
    opp = 'Y' if s == 'X' else 'X'
    out = []
    for dr, dc in DIRS:
        line = []
        rr, cc = r + dr, c + dc
        while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == opp:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < ROWS and 0 <= cc < COLS and b[rr][cc] == s:
            out.extend(line)
    return out


def _legal(b, s):
    """List of legal moves for s as ((r,c), flips)."""
    res = []
    for r in range(ROWS):
        for c in range(COLS):
            if b[r][c] == '':
                f = _flips(b, r, c, s)
                if f:
                    res.append(((r, c), f))
    return res


def _apply(b, s, move):
    (r, c), flips = move
    nb = [row[:] for row in b]
    nb[r][c] = s
    for rr, cc in flips:
        nb[rr][cc] = s
    return nb


def _order(moves):
    # Prefer high positional value cells, then more flips
    return sorted(moves, key=lambda m: -(W[m[0][0]][m[0][1]] * 10 + len(m[1])))


def _terminal_score(b):
    x = sum(row.count('X') for row in b)
    y = sum(row.count('Y') for row in b)
    diff = x - y
    if diff > 0:
        return WIN_SCORE + diff
    if diff < 0:
        return -WIN_SCORE + diff
    return 0  # draw


def _evaluate(b):
    """Heuristic evaluation from X's perspective (non-terminal leaves)."""
    mat = 0
    pos = 0
    for r in range(ROWS):
        for c in range(COLS):
            v = b[r][c]
            if v == 'X':
                mat += 1
                pos += W[r][c]
            elif v == 'Y':
                mat -= 1
                pos -= W[r][c]
    mob = len(_legal(b, 'X')) - len(_legal(b, 'Y'))
    return mat * 2 + pos + mob * 3


class _Searcher:
    def __init__(self, budget):
        self.nodes = 0
        self.budget = budget

    def _visit(self):
        self.nodes += 1
        if self.nodes > self.budget:
            raise _BudgetExceeded()

    def alphabeta(self, b, side, depth, alpha, beta, exact):
        self._visit()
        other = 'Y' if side == 'X' else 'X'
        moves = _legal(b, side)

        if not moves:
            if not _legal(b, other):
                return _terminal_score(b)  # game over: neither side can move
            if not exact and depth <= 0:
                return _evaluate(b)
            # Forced pass counts as one ply / one node
            return self.alphabeta(b, other, depth - 1, alpha, beta, exact)

        if not exact and depth <= 0:
            return _evaluate(b)

        moves = _order(moves)
        if side == 'X':
            value = -INF
            for mv in moves:
                child = _apply(b, 'X', mv)
                v = self.alphabeta(child, 'Y', depth - 1, alpha, beta, exact)
                if v > value:
                    value = v
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break
            return value
        else:
            value = INF
            for mv in moves:
                child = _apply(b, 'Y', mv)
                v = self.alphabeta(child, 'X', depth - 1, alpha, beta, exact)
                if v < value:
                    value = v
                if value < beta:
                    beta = value
                if alpha >= beta:
                    break
            return value


def _search_root(board, moves, depth, exact):
    """Returns (best_move, value) or None if the node budget was exceeded."""
    searcher = _Searcher(NODE_BUDGET)
    best_move = None
    best_val = -INF
    alpha = -INF
    try:
        for mv in moves:
            child = _apply(board, 'X', mv)
            v = searcher.alphabeta(child, 'Y', depth - 1, alpha, INF, exact)
            if best_move is None or v > best_val:
                best_val = v
                best_move = mv
            if v > alpha:
                alpha = v
    except _BudgetExceeded:
        return None
    return best_move, best_val


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    b = [[(c if c in ('X', 'Y') else '') for c in row] for row in board]
    empties = sum(row.count('') for row in b)

    root_moves = _legal(b, 'X')
    if not root_moves:
        return (0, 0)  # should not happen per the harness contract
    if len(root_moves) == 1:
        return root_moves[0][0]

    root_moves = _order(root_moves)

    if empties <= EXACT_THRESHOLD:
        # Exact endgame search to completion, within the node budget
        res = _search_root(b, root_moves, 10 ** 6, True)
        if res is not None:
            return tuple(res[0][0])
        depth_limit = empties + 2  # fallback to iterative deepening
    else:
        depth_limit = MAX_DEPTH

    best = root_moves[0][0]
    for d in range(1, depth_limit + 1):
        res = _search_root(b, root_moves, d, False)
        if res is None:
            break  # budget exceeded at this depth; keep previous result
        best_move, _ = res
        best = best_move[0] if isinstance(best_move, tuple) and isinstance(best_move[0], tuple) else best_move
        best = best_move[0]
        # Put the best move first for the next iteration
        root_moves = [best_move] + [m for m in root_moves if m[0] != best_move[0]]

    return (int(best[0]), int(best[1]))
