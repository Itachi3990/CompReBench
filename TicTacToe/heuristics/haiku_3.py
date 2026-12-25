import copy

WIN_LINES = [
    [(0, 0), (0, 1), (0, 2)],
    [(1, 0), (1, 1), (1, 2)],
    [(2, 0), (2, 1), (2, 2)],
    [(0, 0), (1, 0), (2, 0)],
    [(0, 1), (1, 1), (2, 1)],
    [(0, 2), (1, 2), (2, 2)],
    [(0, 0), (1, 1), (2, 2)],
    [(0, 2), (1, 1), (2, 0)],
]


def _winner(board):
    """Return 'X', 'Y', or None if no player has three in a row."""
    for line in WIN_LINES:
        a, b, c = (board[r][col] for r, col in line)
        if a != '' and a == b == c:
            return a
    return None


def _empty_cells(board):
    return [(r, c) for r in range(3) for c in range(3) if board[r][c] == '']


def _minimax(board, player, depth):
    """
    Score the position from X's perspective.
      +10 - depth : X wins (sooner wins score higher)
      depth - 10  : Y wins (later losses score higher for X)
      0           : draw
    X maximizes, Y minimizes.
    """
    w = _winner(board)
    if w == 'X':
        return 10 - depth
    if w == 'Y':
        return depth - 10

    moves = _empty_cells(board)
    if not moves:
        return 0

    next_player = 'Y' if player == 'X' else 'X'
    if player == 'X':
        best = -float('inf')
        for r, c in moves:
            board[r][c] = 'X'
            best = max(best, _minimax(board, next_player, depth + 1))
            board[r][c] = ''
            if best == 10 - depth - 1:  # cannot do better than an immediate-ish win
                break
        return best
    else:
        best = float('inf')
        for r, c in moves:
            board[r][c] = 'Y'
            best = min(best, _minimax(board, next_player, depth + 1))
            board[r][c] = ''
            if best == depth + 1 - 10:  # cannot do worse for X
                break
        return best


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Choose the best move for X using minimax.
    Priority: win > draw > lose (losing is avoided whenever possible).
    """
    work = copy.deepcopy(board)
    moves = _empty_cells(work)

    if not moves:
        # Should never happen per the contract, but be safe.
        return (0, 0)

    best_move = moves[0]
    best_score = -float('inf')

    for r, c in moves:
        work[r][c] = 'X'
        score = _minimax(work, 'Y', 1)
        work[r][c] = ''
        if score > best_score:
            best_score = score
            best_move = (r, c)

    return best_move


if __name__ == "__main__":
    # Quick self-test: X to move on an empty board, then a sample position.
    empty = [['', '', ''], ['', '', ''], ['', '', '']]
    print("Opening move for X:", myHeuristic(empty))

    # X must block Y's diagonal/row threat at (0,2)
    test = [['Y', 'X', ''],
            ['', 'Y', ''],
            ['', '', 'X']]
    print("Move in test position:", myHeuristic(test))
