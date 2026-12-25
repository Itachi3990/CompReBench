from functools import lru_cache

LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)

# Prefer the center, then corners, then edges when outcomes are equal.
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


@lru_cache(maxsize=None)
def _minimax(state: tuple[str, ...], player: str) -> int:
    for a, b, c in LINES:
        if state[a] and state[a] == state[b] == state[c]:
            return 1 if state[a] == "X" else -1

    if "" not in state:
        return 0

    next_player = "Y" if player == "X" else "X"
    scores = []
    for i in MOVE_ORDER:
        if state[i] == "":
            next_state = state[:i] + (player,) + state[i + 1:]
            scores.append(_minimax(next_state, next_player))

    return max(scores) if player == "X" else min(scores)


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    state = tuple(cell for row in board for cell in row)
    best_move = None
    best_score = -2

    for i in MOVE_ORDER:
        if state[i] == "":
            next_state = state[:i] + ("X",) + state[i + 1:]
            score = _minimax(next_state, "Y")
            if score > best_score:
                best_score = score
                best_move = i

    if best_move is None:
        raise ValueError("The board has no empty cells.")

    return divmod(best_move, 3)
