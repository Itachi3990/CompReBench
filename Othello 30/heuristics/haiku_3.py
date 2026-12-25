import copy

ROWS, COLS = 5, 6
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
WIN = 100000
NODE_BUDGET = 8000
MAX_DEPTH = 5

# Positional weights used by the static evaluation (corners/edges valued more).
W = [
    [4, 1, 2, 2, 1, 4],
    [1, 0, 1, 1, 0, 1],
    [2, 1, 3, 3, 1, 2],
    [2, 1, 3, 3, 1, 2],
    [1, 0, 1, 1, 0, 1],
]

_nodes = 0


def _opp(p):
    return 'Y' if p == 'X' else 'X'


def _count(board, p):
    return sum(row.count(p) for row in board)


def _empties(board):
    return [(r, c) for r in range(ROWS) for c in range(COLS) if board[r][c] == ''] 


def _legal(board, p):
    """Return dict {(r,c): [flipped cells]} of all legal moves for player p."""
    o = _opp(p)
    moves = {}
    for r, c in _empties(board):
        flips = []
        for dr, dc in DIRS:
            line = []
            rr, cc = r + dr, c + dc
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == o:
                line.append((rr, cc))
                rr += dr
                cc += dc
            if line and 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == p:
                flips.extend(line)
        if flips:
            moves[(r, c)] = flips
    return moves


def _apply(board, p, move, flips):
    nb = [row[:] for row in board]
    r, c = move
    nb[r][c] = p
    for fr, fc in flips:
        nb[fr][fc] = p
    return nb


def _static(board, p):
    """Static evaluation from p's perspective (positional + mobility)."""
    s = 0
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == 'X':
                s += W[r][c]
            elif board[r][c] == 'Y':
                s -= W[r][c]
    mob = len(_legal(board, 'X')) - len(_legal(board, 'Y'))
    s = s + 3 * mob
    return s if p == 'X' else -s


def _terminal(board, p):
    """Exact outcome from p's perspective: win > draw > loss."""
    diff = _count(board, p) - _count(board, _opp(p))
    if diff > 0:
        return WIN + diff
    if diff < 0:
        return -WIN + diff
    return 0


def _search(board, p, depth, alpha, beta, passed):
    global _nodes
    _nodes += 1
    o = _opp(p)

    if not _empties(board):
        return _terminal(board, p)

    moves = _legal(board, p)
    if not moves:
        if passed:  # both sides forced to pass consecutively: game ends
            return _terminal(board, p)
        # forced pass consumes one ply
        if depth <= 0 or _nodes > NODE_BUDGET:
            return _static(board, p)
        return -_search(board, o, depth - 1, -beta, -alpha, True)

    if depth <= 0 or _nodes > NODE_BUDGET:
        return _static(board, p)

    best = -float('inf')
    for move, flips in moves.items():
        nb = _apply(board, p, move, flips)
        v = -_search(nb, o, depth - 1, -beta, -alpha, False)
        if v > best:
            best = v
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    global _nodes
    b = [row[:] for row in board]
    empties = len(_empties(b))
    max_depth = empties + 2 if empties <= 5 else MAX_DEPTH

    root_moves = list(_legal(b, 'X').items())
    best_move = root_moves[0][0]  # fallback: any legal move
    best_val = None

    for d in range(1, max_depth + 1):
        _nodes = 0
        # Order root moves: previous best first.
        ordered = sorted(root_moves, key=lambda mf: 0 if mf[0] == best_move else 1)
        alpha, beta = -float('inf'), float('inf')
        depth_best_move, depth_best_val = None, None
        for move, flips in ordered:
            nb = _apply(b, 'X', move, flips)
            v = -_search(nb, 'Y', d - 1, -beta, -alpha, False)
            if depth_best_val is None or v > depth_best_val:
                depth_best_val = v
                depth_best_move = move
            if v > alpha:
                alpha = v
        exceeded = _nodes > NODE_BUDGET
        if d == 1 or not exceeded:
            best_move, best_val = depth_best_move, depth_best_val
        else:
            break  # incomplete depth: keep the last fully searched result
        if abs(best_val) >= WIN and d >= 1:
            # A forced result is known; deeper search cannot change it.
            if best_val > 0:
                break

    return best_move
