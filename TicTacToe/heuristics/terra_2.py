from functools import lru_cache


def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """Choose an optimal move for X using minimax."""
    lines = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )

    @lru_cache(maxsize=None)
    def minimax(state: tuple[str, ...], player: str) -> int:
        for a, b, c in lines:
            if state[a] and state[a] == state[b] == state[c]:
                return 1 if state[a] == "X" else -1

        if "" not in state:
            return 0

        next_player = "Y" if player == "X" else "X"
        scores = []
        for i, cell in enumerate(state):
            if cell == "":
                next_state = state[:i] + (player,) + state[i + 1:]
                scores.append(minimax(next_state, next_player))
        return max(scores) if player == "X" else min(scores)

    state = tuple(cell for row in board for cell in row)
    best_score = -2
    best_move = -1

    for i, cell in enumerate(state):
        if cell == "":
            next_state = state[:i] + ("X",) + state[i + 1:]
            score = minimax(next_state, "Y")
            if score > best_score:
                best_score = score
                best_move = i

    return divmod(best_move, 3)
