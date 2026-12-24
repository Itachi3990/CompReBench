def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    A heuristic function for the 3x3 grid game.

    Prioritizes winning, then drawing, then losing.
    """

    # Check rows
    for row in range(3):
        if board[row][0] == '' and board[row][1] == '' and board[row][2] == '':
            return (row, 0)
        if board[row][0] == '' and board[row][1] == '' and board[row][2] == 'X':
            return (row, 0)
        if board[row][0] == '' and board[row][1] == 'X' and board[row][2] == '':
            return (row, 1)
        if board[row][0] == 'X' and board[row][1] == '' and board[row][2] == '':
            return (row, 2)

    # Check columns
    for col in range(3):
        if board[0][col] == '' and board[1][col] == '' and board[2][col] == '':
            return (0, col)
        if board[0][col] == '' and board[1][col] == '' and board[2][col] == 'X':
            return (0, col)
        if board[0][col] == '' and board[1][col] == 'X' and board[2][col] == '':
            return (1, col)
        if board[0][col] == 'X' and board[1][col] == '' and board[2][col] == '':
            return (2, col)

    # Check diagonals
    if board[0][0] == '' and board[1][1] == '' and board[2][2] == '':
        return (0, 0)
    if board[0][0] == '' and board[1][1] == '' and board[2][2] == 'X':
        return (0, 0)
    if board[0][0] == '' and board[1][1] == 'X' and board[2][2] == '':
        return (1, 1)
    if board[0][0] == 'X' and board[1][1] == '' and board[2][2] == '':
        return (2, 0)

    if board[0][2] == '' and board[1][1] == '' and board[2][0] == '':
        return (0, 2)
    if board[0][2] == '' and board[1][1] == '' and board[2][0] == 'X':
        return (0, 2)
    if board[0][2] == '' and board[1][1] == 'X' and board[2][0] == '':
        return (1, 1)
    if board[0][2] == 'X' and board[1][1] == '' and board[2][0] == '':
        return (2, 2)

    # If no winning move, try to block the opponent
    # This is a basic blocking strategy
    if board[0][0] == 'Y' and board[1][1] == 'Y' and board[2][2] == '':
        return (0, 0)
    if board[0][0] == 'Y' and board[1][1] == 'X' and board[2][2] == 'X':
        return (0,0)
    if board[0][0] == 'Y' and board[1][1] == 'X' and board[2][2] == '':
        return (0, 0)
    
    
    # If all cells are filled, return a random empty cell
    for row in range(3):
        for col in range(3):
            if board[row][col] == '':
                return (row, col)

    return (0, 0)  # Should never happen if the game is valid
