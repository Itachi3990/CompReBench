def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for the BhumiDosshu game.

    Prioritizes winning, then drawing, then losing.
    """

    def count_owned_lands(board):
        count = 0
        for r in range(7):
            for c in range(13):
                if board[r][c] == 'X':
                    count += 1
        return count

    def is_valid_move(row, col):
        return (row + col) % 2 != 0 and board[row][col] == ''

    # Prioritize enclosing land to gain extra moves and potential winning positions
    if count_owned_lands(board) < 6:
        # If we have less than 6 owned lands, try to enclose land immediately
        for r in range(7):
            for c in range(13):
                if is_valid_move(r, c):
                    # Check for enclosing possibilities
                    if r > 0 and board[r-1][c] == '':
                        if r + c % 2 != 0:
                            return (r, c)
                    if r < 6 and board[r+1][c] == '':
                        if r + c % 2 != 0:
                            return (r, c)
                    if c > 0 and board[r][c-1] == '':
                        if r + c % 2 != 0:
                            return (r, c)
                    if c < 12 and board[r][c+1] == '':
                        if r + c % 2 != 0:
                            return (r, c)
        
    # If no immediate enclosing land is found, default to a random valid move
    for r in range(7):
        for c in range(13):
            if is_valid_move(r, c):
                return (r, c)

    return (0, 0)  # Return a safe default if no valid moves are found (should not happen)
