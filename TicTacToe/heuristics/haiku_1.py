# Full-depth minimax heuristic for X on a 3x3 Tic-Tac-Toe board.
# Scoring (from X's perspective):
#   X wins  -> 10 - depth   (faster wins score higher)
#   Y wins  -> depth - 10   (slower losses score higher)
#   draw    -> 0
# The search is exhaustive, so the chosen move is never a losing move
# when a draw or win is achievable.

LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),             # diagonals
]


def _winner(cells):
    for i, j, k in LINES:
        if cells[i] and cells[i] == cells[j] == cells[k]:
            return cells[i]
    return None


def _minimax(cells, to_move, depth):
    w = _winner(cells)
    if w == 'X':
        return 10 - depth
    if w == 'Y':
        return depth - 10

    empties = [i for i, v in enumerate(cells) if v == '']
    if not empties:
        return 0  # board full, draw

    next_player = 'Y' if to_move == 'X' else 'X'
    if to_move == 'X':
        best = float('-inf')
        for i in empties:
            cells[i] = 'X'
            best = max(best, _minimax(cells, next_player, depth + 1))
            cells[i] = ''
        return best
    else:
        best = float('inf')
        for i in empties:
            cells[i] = 'Y'
            best = min(best, _minimax(cells, next_player, depth + 1))
            cells[i] = ''
        return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # Flatten the board (row-major) so indices map to (idx // 3, idx % 3).
    cells = [board[r][c] for r in range(3) for c in range(3)]

    best_idx = None
    best_score = float('-inf')

    # Prefer the center, then corners, then edges when scores tie.
    preference = [4, 0, 2, 6, 8, 1, 3, 5, 7]

    for idx in preference:
        if cells[idx] != '':
            continue
        cells[idx] = 'X'
        score = _minimax(cells, 'Y', 1)
        cells[idx] = ''
        if score > best_score:
            best_score = score
            best_idx = idx

    row, col = divmod(best_idx, 3)
    return (row, col)
