def myHeuristic(board: list[list[str]]) -> int:
    """
    Heuristic function for the game.

    Args:
        board: A 5x5 list of lists representing the board state.

    Returns:
        A 0-indexed integer representing the column to place a token in.
    """

    max_score = -1
    best_col = -1

    for col in range(5):
        # Check if the column is full
        if all(board[4][i] != '' for i in range(5)):
            continue

        # Temporarily place an 'X' in the column and evaluate
        temp_board = [row[:] for row in board]  # Deep copy
        temp_board[4][col] = 'X'

        # Evaluate the board state (using iterative deepening)
        score = evaluate_board(temp_board)

        if score > max_score:
            max_score = score
            best_col = col

    return best_col

def evaluate_board(board: list[list[str]]) -> int:
    """
    Evaluates the board state to determine the score.
    
    Args:
        board: A 5x5 list of lists representing the board state.
    
    Returns:
        A score representing the quality of the board state.
        Positive score indicates a good state for 'X', negative for 'Y'.
    """

    # Check for immediate win
    for row in range(5):
        for col in range(5):
            if board[row][col] == 'X':
                # Check for horizontal win
                if col + 2 < 5 and board[row][col+1] == 'X' and board[row][col+2] == 'X':
                    return 100
                # Check for vertical win
                if row + 2 < 5 and board[row+1][col] == 'X' and board[row+2][col] == 'X':
                    return 100
                # Check for diagonal win
                if row + 2 < 5 and col + 2 < 5 and board[row+1][col+1] == 'X' and board[row+2][col+2] == 'X':
                    return 100
                if row + 2 < 5 and col - 2 >= 0 and board[row+1][col-1] == 'X' and board[row+2][col-2] == 'X':
                    return 100

    # Check for opponent win
    for row in range(5):
        for col in range(5):
            if board[row][col] == 'Y':
                # Check for horizontal win
                if col + 2 < 5 and board[row][col+1] == 'Y' and board[row][col+2] == 'Y':
                    return -100
                # Check for vertical win
                if row + 2 < 5 and board[row+1][col] == 'Y' and board[row+2][col] == 'Y':
                    return -100
                # Check for diagonal win
                if row + 2 < 5 and col + 2 < 5 and board[row+1][col+1] == 'Y' and board[row+2][col+2] == 'Y':
                    return -100
                if row + 2 < 5 and col - 2 >= 0 and board[row+1][col-1] == 'Y' and board[row+2][col-2] == 'Y':
                    return -100

    # No immediate win or loss, return 0
    return 0
