def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # Check for winning moves for 'X'
    def check_win(player):
        # Check rows
        for row in board:
            if all(cell == player for cell in row):
                return True
        # Check columns
        for col in range(3):
            if all(board[row][col] == player for row in range(3)):
                return True
        # Check diagonals
        if board[0][0] == board[1][1] == board[2][2] == player:
            return True
        if board[0][2] == board[1][1] == board[2][0] == player:
            return True
        return False

    # Check if 'X' can win in the next move
    for row in range(3):
        for col in range(3):
            if board[row][col] == '':
                board[row][col] = 'X'
                if check_win('X'):
                    board[row][col] = ''  # Undo move
                    return [row, col]
                board[row][col] = ''  # Undo move

    # Check if 'Y' can win in the next move (blocking)
    for row in range(3):
        for col in range(3):
            if board[row][col] == '':
                board[row][col] = 'Y'
                if check_win('Y'):
                    board[row][col] = ''  # Undo move
                    return [row, col]
                board[row][col] = ''  # Undo move

    # Check for two 'X's in a row/column/diagonal (force draw)
    def count_x_in_line(row, col):
        # Check row
        if board[row][col] == 'X' and board[row][0] == 'X' and board[row][1] == 'X':
            return True
        # Check column
        if board[row][col] == 'X' and board[0][col] == 'X' and board[1][col] == 'X':
            return True
        # Check diagonals
        if (row == 0 and col == 0 and board[1][1] == 'X') or \
           (row == 1 and col == 1 and board[0][0] == 'X' and board[2][2] == 'X'):
            return True
        if (row == 0 and col == 2 and board[1][1] == 'X') or \
           (row == 1 and col == 1 and board[0][2] == 'X' and board[2][0] == 'X'):
            return True
        return False

    # If two 'X's are already in a line, force a draw by blocking 'Y's potential win
    for row in range(3):
        for col in range(3):
            if board[row][col] == 'X' and count_x_in_line(row, col):
                # Check if 'Y' can win from this position
                for r in range(3):
                    for c in range(3):
                        if board[r][c] == '':
                            board[r][c] = 'Y'
                            if check_win('Y'):
                                board[r][c] = ''  # Undo move
                                return [r, c]
                            board[r][c] = ''  # Undo move

    # If no winning move or blocking move, pick a random empty cell (avoid losing)
    for row in range(3):
        for col in range(3):
            if board[row][col] == '':
                return [row, col]
