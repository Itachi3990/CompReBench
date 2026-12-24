def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # Check if the game is already over (win or draw)
    if is_winner(board, 'X'):
        return (0, 0)  # Should not happen since we're called on non-terminal boards
    
    # Count empty cells
    empty_count = sum(row.count('') for row in board)
    
    # If more than 8 empty cells, look ahead up to 4 plies (4 moves)
    if empty_count > 8:
        # Look ahead 4 plies (i.e., 4 moves)
        best_move = None
        best_score = float('-inf')
        
        # Try all empty cells
        for row in range(4):
            for col in range(4):
                if board[row][col] == '':
                    # Try placing X here
                    new_board = [row[:] for row in board]
                    new_board[row][col] = 'X'
                    
                    # Evaluate the resulting position with 4-ply lookahead
                    score = evaluate_with_lookahead(new_board, 4)
                    
                    if score > best_score:
                        best_score = score
                        best_move = (row, col)
        
        return best_move if best_move is not None else (0, 0)
    
    # If 8 or fewer empty cells, search all the way to the end
    else:
        best_move = None
        best_score = float('-inf')
        
        for row in range(4):
            for col in range(4):
                if board[row][col] == '':
                    new_board = [row[:] for row in board]
                    new_board[row][col] = 'X'
                    
                    # Evaluate to end of game
                    score = evaluate_to_end(new_board)
                    
                    if score > best_score:
                        best_score = score
                        best_move = (row, col)
        
        return best_move if best_move is not None else (0, 0)

def is_winner(board, player):
    # Check rows
    for row in board:
        if all(cell == player for cell in row):
            return True
    
    # Check columns
    for col in range(4):
        if all(board[row][col] == player for row in range(4)):
            return True
    
    # Check main diagonal (top-left to bottom-right)
    if all(board[i][i] == player for i in range(4)):
        return True
    
    # Check anti-diagonal (top-right to bottom-left)
    if all(board[i][3-i] == player for i in range(4)):
        return True
    
    return False

def evaluate_with_lookahead(board, max_plies):
    # Base case: if the game is over, return the score
    if is_winner(board, 'X'):
        return 1000  # X wins
    if is_winner(board, 'Y'):
        return -1000  # Y wins
    if all(cell != '' for row in board for cell in row):
        return 0  # Draw
    
    # If max_plies reached, evaluate statically
    if max_plies == 0:
        if is_winner(board, 'X'):
            return 1000
        if is_winner(board, 'Y'):
            return -1000
        return 0
    
    # Try all empty cells
    best_score = float('-inf')
    for row in range(4):
        for col in range(4):
            if board[row][col] == '':
                new_board = [row[:] for row in board]
                new_board[row][col] = 'X'
                
                # Alternate player: Y plays next
                # But since we're not simulating full game, we simulate Y's move in next turn
                # We will only evaluate up to max_plies depth
                score = evaluate_with_lookahead(new_board, max_plies - 1)
                if score > best_score:
                    best_score = score
    
    return best_score

def evaluate_to_end(board):
    # Base cases
    if is_winner(board, 'X'):
        return 1000
    if is_winner(board, 'Y'):
        return -1000
    if all(cell != '' for row in board for cell in row):
        return 0
    
    # Recursive evaluation: X plays, then Y, alternating
    best_score = float('-inf')
    for row in range(4):
        for col in range(4):
            if board[row][col] == '':
                new_board = [row[:] for row in board]
                new_board[row][col] = 'X'
                
                # Now it's Y's turn, so simulate Y's move
                # We will evaluate Y's response
                y_move_score = evaluate_to_end_with_y(new_board)
                if y_move_score > best_score:
                    best_score = y_move_score
    
    return best_score

def evaluate_to_end_with_y(board):
    # Base cases
    if is_winner(board, 'X'):
        return 1000
    if is_winner(board, 'Y'):
        return -1000
    if all(cell != '' for row in board for cell in row):
        return 0
    
    best_score = float('-inf')
    for row in range(4):
        for col in range(4):
            if board[row][col] == '':
                new_board = [row[:] for row in board]
                new_board[row][col] = 'Y'
                
                # Now it's X's turn again
                x_move_score = evaluate_to_end_with_x(new_board)
                if x_move_score > best_score:
                    best_score = x_move_score
    
    return best_score

def evaluate_to_end_with_x(board):
    # Base cases
    if is_winner(board, 'X'):
        return 1000
    if is_winner(board, 'Y'):
        return -1000
    if all(cell != '' for row in board for cell in row):
        return 0
    
    best_score = float('-inf')
    for row in range(4):
        for col in range(4):
            if board[row][col] == '':
                new_board = [row[:] for row in board]
                new_board[row][col] = 'X'
                
                # Now it's Y's turn
                y_move_score = evaluate_to_end_with_y(new_board)
                if y_move_score > best_score:
                    best_score = y_move_score
    
    return best_score
