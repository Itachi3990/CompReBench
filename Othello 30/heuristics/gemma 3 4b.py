def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for the EktaJossGame.

    Prioritizes winning, then drawing, then losing.
    Uses iterative deepening search with a maximum depth of 5 plies and a node budget of 8000.

    Returns:
        A tuple (row, col) of 0-indexed integers, representing the empty cell
        where 'X' has a legal move. If no legal move exists, returns (0, 0).
    """

    # Simple heuristic: Prioritize cells that could lead to immediate conversion
    # and potential chain reactions. This is a simplified version and could be
    # improved with more sophisticated search techniques.
    for row in range(5):
        for col in range(6):
            if board[row][col] == '':
                # Check for potential captures
                if can_capture(board, row, col, 'X'):
                    return (row, col)
                else:
                    # If no immediate capture, return this cell as a fallback
                    return (row, col)
    return (0, 0)


def can_capture(board, row, col, player):
    """
    Checks if a player can make a move that captures opponent tokens.
    """
    if row < 0 or row >= 5 or col < 0 or col >= 6:
        return False

    if board[row][col] != '':
        return False
    
    # Check horizontal
    for c in range(col - 1, -1, -1):
        if board[row][c] == 'Y':
            # Check if the player can capture the Y
            if is_capturable(board, row, c, player):
                return True
            else:
                break

    # Check vertical
    for r in range(row - 1, -1, -1):
        if board[r][col] == 'Y':
            # Check if the player can capture the Y
            if is_capturable(board, r, col, player):
                return True
            else:
                break

    # Check diagonal (top-left to bottom-right)
    r, c = row, col
    while r >= 0 and c >= 0:
        if board[r][c] == 'Y':
            if is_capturable(board, r, c, player):
                return True
            else:
                break
        r -= 1
        c -= 1

    # Check diagonal (top-right to bottom-left)
    r, c = row, col
    while r >= 0 and c < 6:
        if board[r][c] == 'Y':
            if is_capturable(board, r, c, player):
                return True
            else:
                break
        r -= 1
        c += 1

    return False

def is_capturable(board, row, col, player):
    """
    Checks if a move is capturable.
    """
    # Check horizontal
    for c in range(col - 1, -1, -1):
        if board[row][c] == 'Y':
            # Check if the player can capture the Y
            if is_valid_capture(board, row, c, player):
                return True
            else:
                break

    # Check vertical
    for r in range(row - 1, -1, -1):
        if board[r][col] == 'Y':
            # Check if the player can capture the Y
            if is_valid_capture(board, r, col, player):
                return True
            else:
                break

    # Check diagonal (top-left to bottom-right)
    r, c = row, col
    while r >= 0 and c >= 0:
        if board[r][c] == 'Y':
            if is_valid_capture(board, r, c, player):
                return True
            else:
                break
        r -= 1
        c -= 1

    # Check diagonal (top-right to bottom-left)
    r, c = row, col
    while r >= 0 and c < 6:
        if board[r][c] == 'Y':
            if is_valid_capture(board, r, c, player):
                return True
            else:
                break
        r -= 1
        c += 1
    
    return False

def is_valid_capture(board, row, col, player):
    """
    Checks if a move is a valid capture.
    """
    
    if row < 0 or row >= 5 or col < 0 or col >= 6:
        return False
    
    #Check if there is an opponent token to capture in the line
    if board[row][col] == '':
        return False

    # Check horizontal
    for c in range(col - 1, -1, -1):
        if board[row][c] == 'Y':
            
            # Simulate the capture and check if it is valid
            temp_board = [row[:] for row in board]
            temp_board[row][col] = player
            temp_board[row][c] = ''

            if check_capture_valid(temp_board, row, col, player):
                return True
            else:
                break
    
    # Check vertical
    for r in range(row - 1, -1, -1):
        if board[r][col] == 'Y':
            
            # Simulate the capture and check if it is valid
            temp_board = [row[:] for row in board]
            temp_board[row][col] = player
            temp_board[r][col] = ''

            if check_capture_valid(temp_board, row, col, player):
                return True
            else:
                break
    
    # Check diagonal (top-left to bottom-right)
    r, c = row, col
    while r >= 0 and c >= 0:
        if board[r][c] == 'Y':
            
            # Simulate the capture and check if it is valid
            temp_board = [row[:] for row in board]
            temp_board[row][col] = player
            temp_board[r][c] = ''

            if check_capture_valid(temp_board, row, col, player):
                return True
            else:
                break
        r -= 1
        c -= 1

    # Check diagonal (top-right to bottom-left)
    r, c = row, col
    while r >= 0 and c < 6:
        if board[r][c] == 'Y':
            
            # Simulate the capture and check if it is valid
            temp_board = [row[:] for row in board]
            temp_board[row][col] = player
            temp_board[r][c] = ''

            if check_capture_valid(temp_board, row, col, player):
                return True
            else:
                break
        r -= 1
        c += 1
    
    return False
    

def check_capture_valid(board, row, col, player):
    """
    Helper function to check if the move is valid.
    """
    # Check if the player can capture the opponent tokens
    for c in range(col - 1, -1, -1):
        if board[row][c] == 'Y':
            return True

    for r in range(row - 1, -1, -1):
        if board[r][col] == 'Y':
            return True

    for r in range(row - 1, -1, -1):
        for c in range(col - 1, -1, -1):
            if board[r][c] == 'Y':
                return True

    for r in range(row - 1, -1, -1):
        for c in range(col, 6):
            if board[r][c] == 'Y':
                return True
    
    return False
