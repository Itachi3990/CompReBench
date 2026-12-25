from functools import lru_cache

WINNING_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)

# Prefer the center and corners when moves have the same minimax value.
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


@lru_cache(maxsize=None)
def _minimax(cells: tuple[str, ...], player: str) -> int:
    """Return 1 for an X win, 0 for a draw, and -1 for a Y win."""
    for a, b, c in WINNING_LINES:
        if cells[a] and cells[a] == cells[b] == cells[c]:
            return 1 if cells[a] == "X" else -1

    if "" not in cells:
        return 0

    scores = []
    next_player = "Y" if player == "X" else "X"
    for i in MOVE_ORDER:
        if cells[i] == "":
            next_cells = cells[:i] + (player,) + cells[i + 1:]
            scores.append(_minimax(next_cells, next_player))

    return max(scores) if player == "X" else min(scores)


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    cells = tuple(cell for row in board for cell in row)
    best_move = None
    best_score = -2

    for i in MOVE_ORDER:
        if cells[i] == "":
            next_cells = cells[:i] + ("X",) + cells[i + 1:]
            score = _minimax(next_cells, "Y")
            if score > best_score:
                best_score = score
                best_move = i
            if best_score == 1:
                break

    return divmod(best_move, 3)
