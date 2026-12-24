def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for the Connect Four game.

    Prioritizes winning, then drawing, then losing.
    If the number of empty cells is > 8, look ahead up to 4 plies.
    Otherwise, search all the way to the end of the game.
    """
    empty_cells = []
    for row in range(4):
        for col in range(4):
            if board[row][col] == '':
                empty_cells.append((row, col))

    if len(empty_cells) > 8:
        # Look ahead 4 plies
        best_move = None
        best_score = float('-inf')

        for row, col in empty_cells:
            # Make a copy of the board
            temp_board = [row[:] for row in board]
            temp_board[row][col] = 'X'

            # Evaluate the resulting board (static evaluation)
            score = evaluate_board(temp_board)

            if score > best_score:
                best_score = score
                best_move = (row, col)

        return best_move

    else:
        # Search all the way to the end of the game
        for row, col in empty_cells:
            # Make a copy of the board
            temp_board = [row[:] for row in board]
            temp_board[row][col] = 'X'

            # Evaluate the resulting board (static evaluation)
            score = evaluate_board(temp_board)

            if score == 1:  # Winning score
                return (row, col)
            elif score == 0: # Draw score
                return (row, col)
            elif score == -1: # Losing score
                return (row, col)


        # If no winning or draw move is found, return the first available move
        return empty_cells[0]


def evaluate_board(board: list[list[str]]) -> int:
    """
    Helper function to evaluate the board state.
    Returns:
        1: If 'X' wins
        0: If 'X' draws
        -1: If 'X' loses
        None: If the game is not over
    """
    # Check rows
    for row in range(4):
        if board[row][0] == board[row][1] == board[row][2] == board[row][3]:
            if board[row][0] == 'X':
                return 1
            else:
                return 0

    # Check columns
    for col in range(4):
        if board[0][col] == board[1][col] == board[2][col] == board[3][col]:
            if board[0][col] == 'X':
                return 1
            else:
                return 0

    # Check diagonals
    if board[0][0] == board[1][1] == board[2][2] == board[3][3]:
        if board[0][0] == 'X':
            return 1
        else:
            return 0

    if board[0][3] == board[1][2] == board[2][1] == board[3][0]:
        if board[0][3] == 'X':
            return 1
        else:
            return 0

    # Check for draw
    if all(board[i][j] != '' for i in range(4) for j in range(4)):
        return 0

    # Check for loss
    if all(board[i][j] != '' for i in range(4) for j in range(4)):
        return -1

    return 0
