import math

ROWS = 5
COLS = 5
MAX_DEPTH = 8
NODE_BUDGET = 150_000
WIN_SCORE = 1_000_000
CENTER_ORDER = [2, 1, 3, 0, 4]  # center-first move ordering for alpha-beta

# Static evaluation weights (all far smaller than WIN_SCORE)
WEIGHT_X = {1: 1, 2: 10}      # X's open potential lines
WEIGHT_Y = {1: 1, 2: 12}      # Y's open potential lines (slightly more defensive)
PLAYABLE_BONUS = 20           # extra for a 2-in-window threat that can be played now


def _build_windows():
    wins = []
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(3)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS for rr, cc in cells):
                    wins.append(cells)
    return wins


WINDOWS = _build_windows()
CELL_WINDOWS = [[[] for _ in range(COLS)] for _ in range(ROWS)]
for _w in WINDOWS:
    for _r, _c in _w:
        CELL_WINDOWS[_r][_c].append(_w)


class _BudgetExceeded(Exception):
    pass


class _Searcher:
    def __init__(self, board):
        self.b = [row[:] for row in board]  # private working copy
        self.nodes = 0

    def _drop(self, c):
        """Row where a token dropped in column c would land, or -1 if full."""
        for r in range(ROWS - 1, -1, -1):
            if self.b[r][c] == '':
                return r
        return -1

    def _makes_three(self, r, c, sym):
        """True if the token just placed at (r, c) completes 3-in-a-row for sym."""
        b = self.b
        for w in CELL_WINDOWS[r][c]:
            if all(b[rr][cc] == sym for rr, cc in w):
                return True
        return False

    def static_eval(self):
        """Depth-0 cutoff: count open 3-cell windows and playable threats."""
        b = self.b
        score = 0
        for w in WINDOWS:
            vals = [b[r][c] for r, c in w]
            x = vals.count('X')
            y = vals.count('Y')
            if y == 0 and x > 0:
                score += WEIGHT_X.get(x, 0)
                if x == 2:
                    for r, c in w:
                        if b[r][c] == '' and self._is_playable(r, c):
                            score += PLAYABLE_BONUS
            elif x == 0 and y > 0:
                score -= WEIGHT_Y.get(y, 0)
                if y == 2:
                    for r, c in w:
                        if b[r][c] == '' and self._is_playable(r, c):
                            score -= PLAYABLE_BONUS
        return score

    def _is_playable(self, r, c):
        return self._drop(c) == r

    def search(self, depth, alpha, beta, x_turn):
        self.nodes += 1
        if self.nodes > NODE_BUDGET:
            raise _BudgetExceeded()

        if depth == 0:
            return self.static_eval()

        moves = [c for c in CENTER_ORDER if self.b[0][c] == '']
        if not moves:
            return 0  # draw: board full, no three-in-a-row

        sym = 'X' if x_turn else 'Y'
        best = -math.inf if x_turn else math.inf

        for c in moves:
            r = self._drop(c)
            self.b[r][c] = sym
            if self._makes_three(r, c, sym):
                # Faster wins / slower losses are preferred via depth term
                val = (WIN_SCORE + depth) if x_turn else (-WIN_SCORE - depth)
            else:
                val = self.search(depth - 1, alpha, beta, not x_turn)
            self.b[r][c] = ''

            if x_turn:
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
            else:
                if val < best:
                    best = val
                if best < beta:
                    beta = best
            if alpha >= beta:
                break  # alpha-beta cutoff

        return best

    def root(self, depth):
        moves = [c for c in CENTER_ORDER if self.b[0][c] == '']
        best_col = moves[0]
        best = -math.inf
        alpha, beta = -math.inf, math.inf
        for c in moves:
            r = self._drop(c)
            self.b[r][c] = 'X'
            if self._makes_three(r, c, 'X'):
                val = WIN_SCORE + depth
            else:
                val = self.search(depth - 1, alpha, beta, False)
            self.b[r][c] = ''
            if val > best:
                best = val
                best_col = c
            if best > alpha:
                alpha = best
        return best_col, best


def myHeuristic(board: list[list[str]]) -> int:
    legal = [c for c in CENTER_ORDER if board[0][c] == '']
    if not legal:
        raise ValueError("No legal moves: all columns are full.")

    # Step 1: immediate winning move check
    checker = _Searcher(board)
    for c in legal:
        r = checker._drop(c)
        checker.b[r][c] = 'X'
        won = checker._makes_three(r, c, 'X')
        checker.b[r][c] = ''
        if won:
            return c

    # Step 2: iterative deepening, reset budget at each depth
    best_col = legal[0]
    for depth in range(1, MAX_DEPTH + 1):
        searcher = _Searcher(board)
        try:
            col, score = searcher.root(depth)
        except _BudgetExceeded:
            break  # keep the result from the last fully completed depth
        best_col = col
        if score >= WIN_SCORE:
            break  # forced win proven; no need to search deeper

    return best_col
