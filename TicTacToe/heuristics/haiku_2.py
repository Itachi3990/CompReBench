from functools import lru_cache

# All eight winning lines as lists of (row, col) coordinates.
_LINES = [
    [(0, 0), (0, 1), (0, 2)],
    [(1, 0), (1, 1), (1, 2)],
    [(2, 0), (2, 1), (2, 2)],
    [(0, 0), (1, 0), (2, 0)],
    [(0, 1), (1, 1), (2, 1)],
    [(0, 2), (1, 2), (2, 2)],
    [(0, 0), (1, 1), (2, 2)],
    [(0, 2), (1, 1), (2, 0)],
]


def _winner(cells):
    """cells: tuple of 9 strings in row-major order. Returns 'X', 'Y', or None."""
    for line in _LINES:
        a, b, c = (cells[r * 3 + col] for r, col in line)
        if a and a == b == c:
            return a
    return None


@lru_cache(maxsize=None)
def _minimax(cells, player, depth):
    """
    Returns a score from X's perspective:
      +10 - depth  : X wins (sooner is better)
       0           : draw
      -10 + depth  : Y wins (later is better for X)
    `player` is the side to move ('X' or 'Y').
    """
    w = _winner(cells)
    if w == 'X':
        return 10 - depth
    if w == 'Y':
        return depth - 10
    if '' not in cells:
        return 0

    other = 'Y' if player == 'X' else 'X'
    if player == 'X':
        best = -float('inf')
        for i, v in enumerate(cells):
            if v == '':
                nxt = cells[:i] + (player,) + cells[i + 1:]
                best = max(best, _minimax(nxt, other, depth + 1))
                if best == 10 - depth - 1:  # cannot do better than an immediate win
                    break
        return best
    else:
        best = float('inf')
        for i, v in enumerate(cells):
            if v == '':
                nxt = cells[:i] + (player,) + cells[i + 1:]
                best = min(best, _minimax(nxt, other, depth + 1))
                if best == depth + 1 - 10:  # cannot do worse than an immediate Y win
                    break
        return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # Flatten the board into an immutable tuple (does not mutate the input).
    cells = tuple(board[r][c] for r in range(3) for c in range(3))

    # Preference order for tie-breaking: center, corners, edges.
    preference = [4, 0, 2, 6, 8, 1, 3, 5, 7]

    best_move = None
    best_score = -float('inf')

    for idx in preference:
        if cells[idx] != '':
            continue
        nxt = cells[:idx] + ('X',) + cells[idx + 1:]
        # After X moves, it is Y's turn; depth 1 because one move has been made.
        score = _minimax(nxt, 'Y', 1)
        if score > best_score:
            best_score = score
            best_move = idx

    if best_move is None:
        # Should not happen per the contract, but fail safely.
        for r in range(3):
            for c in range(3):
                if board[r][c] == '':
                    return (r, c)
        raise ValueError("No legal move available")

    return (best_move // 3, best_move % 3)
