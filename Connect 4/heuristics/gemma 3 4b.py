def myHeuristic(board: list[list[str]]) -> int:
    """
    Heuristic function for the Tekka game.
    Prioritizes winning, then draws, then losing.
    Uses iterative deepening with alpha-beta pruning.
    """

    def get_valid_moves(board):
        """Returns a list of valid column indices."""
        valid_moves = []
        for col in range(7):
            if board[0][col] == '':
                valid_moves.append(col)
        return valid_moves
    
    def evaluate_board(board):
        """
        Evaluates the board state.  Returns:
        - >0:  Advantage for 'X'
        - <0:  Advantage for 'Y'
        - 0:   Neutral
        """
        # Check for win
        for r in range(6):
            for c in range(7):
                if board[r][c] == 'X':
                    # Check horizontal
                    for i in range(4):
                        if c + i < 7 and board[r][c+i] == 'X':
                            return 1000  # Win!
                    # Check vertical
                    for i in range(4):
                        if r + i < 6 and board[r+i][c] == 'X':
                            return 1000  # Win!
                    # Check diagonals
                    # Diagonal up-right
                    for i in range(4):
                        if r + i < 6 and c + i < 7 and board[r+i][c+i] == 'X':
                            return 1000
                    # Diagonal up-left
                    for i in range(4):
                        if r + i < 6 and c - i >= 0 and board[r+i][c-i] == 'X':
                            return 1000
        
        # Check for opponent win (Y wins)
        for r in range(6):
            for c in range(7):
                if board[r][c] == 'Y':
                    # Check horizontal
                    for i in range(4):
                        if c + i < 7 and board[r][c+i] == 'Y':
                            return -1000  # Opponent win!
                    # Check vertical
                    for i in range(4):
                        if r + i < 6 and board[r+i][c] == 'Y':
                            return -1000  # Opponent win!
                    # Check diagonals
                    # Diagonal up-right
                    for i in range(4):
                        if r + i < 6 and c + i < 7 and board[r+i][c+i] == 'Y':
                            return -1000
                    # Diagonal up-left
                    for i in range(4):
                        if r + i < 6 and c - i >= 0 and board[r+i][c-i] == 'Y':
                            return -1000
        
        # No win or loss, return 0 (neutral)
        return 0

    def alpha_beta(board, depth, alpha, beta, maximizing_player):
        """
        Alpha-beta pruning implementation.
        """
        if depth == 0 or evaluate_board(board) != 0:
            return evaluate_board(board)

        if maximizing_player:
            max_eval = -float('inf')
            valid_moves = get_valid_moves(board)
            for move in valid_moves:
                new_board = [row[:] for row in board]  # Deep copy
                new_board[0][move] = 'X'
                eval = alpha_beta(new_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break  # Beta cutoff
            return max_eval
        else:
            min_eval = float('inf')
            valid_moves = get_valid_moves(board)
            for move in valid_moves:
                new_board = [row[:] for row in board]  # Deep copy
                new_board[0][move] = 'Y'
                eval = alpha_beta(new_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break  # Alpha cutoff
            return min_eval

    # Iterative deepening search
    best_move = -1
    max_eval = -float('inf')
    for depth in range(6):
        # Reset node count for each depth
        node_count = 0
        # Perform alpha-beta search
        eval = alpha_beta(board, depth, -float('inf'), float('inf'), True)

        # Update best move if found
        if eval > max_eval:
            max_eval = eval
            best_move = get_valid_moves(board)[0]
            node_count = 1

        # Simulate the search.  Limit nodes
        if node_count > 150000:
            break
        
    return best_move
