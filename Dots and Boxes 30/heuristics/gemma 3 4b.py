def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for the BhumiDosshu game.

    Prioritizes winning, then drawing, then losing.
    """
    best_row, best_col = -1, -1
    best_score = -float('inf')

    for r in range(9):
        for c in range(11):
            if board[r][c] == '':
                # Simulate planting a fence at this location
                temp_board = [row[:] for row in board]  # Deep copy
                temp_board[r][c] = 'X'

                # Calculate score based on potential land enclosures
                score = evaluate_board(temp_board)

                if score > best_score:
                    best_score = score
                    best_row = r
                    best_col = c

    return (best_row, best_col)


def evaluate_board(board: list[list[str]]) -> int:
    """
    Evaluates the board state based on land ownership and potential gains.
    """
    x_lands = 0
    y_lands = 0
    for r in range(9):
        for c in range(11):
            if board[r][c] == 'X':
                if (r + c) % 2 == 0:
                    x_lands += 1
            elif board[r][c] == 'Y':
                if (r + c) % 2 == 0:
                    y_lands += 1

    # Simple scoring: more land = better
    return x_lands - y_lands


if __name__ == '__main__':
    # Example usage (for testing)
    initial_board = [
        ['l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l'],
        [' ', 'v', ' ', 'v', ' ', 'v', ' ', 'v', ' ', 'v', ' '],
        ['l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l'],
        [' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
        ['l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l'],
        [' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
        ['l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l'],
        [' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
        ['l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l', ' ', 'l']
    ]

    # This is a placeholder - you'll need to integrate with the game loop
    # to actually play.  This just tests the heuristic function.

    print(f"Initial Board: {initial_board}")
    print(f"Heuristic Suggestion: ({myHeuristic(initial_board)[0]}, {myHeuristic(initial_board)[1]})")
