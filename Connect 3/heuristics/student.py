import copy

def myHeuristic(board: list[list[str]]) -> int:
    """
    Determines the best column to drop an 'X' token using Minimax with Alpha-Beta pruning.
    Priority: Win (1) > Draw (0) > Loss (-1).
    Max Depth: 8
    Max Nodes: 150,000 per move.
    """
    max_depth = 8
    node_limit = 150000
    node_count = [0]  # Using a list to pass by reference in recursive calls

    def get_valid_moves(current_board):
        # A column is valid if the top cell (row 0) is empty
        return [col for col in range(5) if current_board[0][col] == '']

    def make_move(current_board, col, player):
        new_board = [row[:] for row in current_board]
        # Gravity: drop from bottom (row 4) to top (row 0)
        for r in range(4, -1, -1):
            if new_board[r][col] == '':
                new_board[r][col] = player
                break
        return new_board

    def check_win(current_board, player):
        # Check all vectors for exactly 3 contiguous tokens
        # Rows
        for r in range(5):
            for c in range(3):
                if (current_board[r][c] == player and 
                    current_board[r][c+1] == player and 
                    current_board[r][c+2] == player):
                    return True
        # Columns
        for r in range(3):
            for c in range(5):
                if (current_board[r][c] == player and 
                    current_board[r+1][c] == player and 
                    current_board[r+2][c] == player):
                    return True
        # Diagonally down-right
        for r in range(3):
            for c in range(3):
                if (current_board[r][c] == player and 
                    current_board[r+1][c+1] == player and 
                    current_board[r+2][c+2] == player):
                    return True
        # Diagonally down-left
        for r in range(3):
            for c in range(2, 5):
                if (current_board[r][c] == player and 
                    current_board[r+1][c-1] == player and 
                    current_board[r+2][c-2] == player):
                    return True
        return False

    def is_board_full(current_board):
        return all(current_board[0][c] != '' for c in range(5))

    def evaluate_board(current_board):
        if check_win(current_board, 'X'):
            return 1000  # Win
        if check_win(current_board, 'Y'):
            return -1000 # Loss
        return 0         # Draw / Neutral

    def minimax(current_board, depth, alpha, beta, maximizing_player):
        node_count[0] += 1

        # Terminal checks or depth limit or node limit reached
        if check_win(current_board, 'X'):
            return 1000 - (8 - depth) # Prefer faster wins
        if check_win(current_board, 'Y'):
            return -1000 + (8 - depth) # Delay losses
        if is_board_full(current_board) or depth == 0 or node_count[0] >= node_limit:
            return evaluate_board(current_board)

        valid_moves = get_valid_moves(current_board)
        if not valid_moves:
            return 0

        if maximizing_player:
            max_eval = -float('inf')
            for col in valid_moves:
                next_board = make_move(current_board, col, 'X')
                eval = minimax(next_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha or node_count[0] >= node_limit:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for col in valid_moves:
                next_board = make_move(current_board, col, 'Y')
                eval = minimax(next_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha or node_count[0] >= node_limit:
                    break
            return min_eval

    # Root level search with move ordering/selection
    best_score = -float('inf')
    best_col = get_valid_moves(board)[0]  # Fallback to first valid move

    alpha = -float('inf')
    beta = float('inf')

    for col in get_valid_moves(board):
        next_board = make_move(board, col, 'X')
        # Immediate win check
        if check_win(next_board, 'X'):
            return col
            
        score = minimax(next_board, max_depth - 1, alpha, beta, False)
        if score > best_score:
            best_score = score
            best_col = col
        alpha = max(alpha, score)
        if node_count[0] >= node_limit:
            break

    return best_col