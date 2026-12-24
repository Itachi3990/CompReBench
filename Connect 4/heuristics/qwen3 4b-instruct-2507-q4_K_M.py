import copy
import math

# Global constants
MAX_DEPTH = 6
NODE_BUDGET = 150000

# Direction vectors for diagonals (positive and negative slopes)
DIAGONAL_DIRS = [
    (-1, -1), (-1, 0), (-1, 1),  # Diagonals (top-left to bottom-right)
    (1, -1),  (1, 0),  (1, 1)    # Diagonals (bottom-left to top-right)
]

# Helper: Check if a sequence of at least 4 contiguous tokens exists in a given direction
def has_four_in_a_row(board, row, col, dr, dc):
    if dr == 0 and dc == 0:
        return False
    count = 0
    r, c = row, col
    # Traverse in the direction (dr, dc)
    while 0 <= r < 6 and 0 <= c < 7 and board[r][c] == 'X':
        count += 1
        r += dr
        c += dc
    # Backtrack to check the opposite direction
    r, c = row - dr, col - dc
    while 0 <= r < 6 and 0 <= c < 7 and board[r][c] == 'X':
        count += 1
        r -= dr
        c -= dc
    return count >= 4

# Check if 'X' has a winning sequence on the board
def is_winner(board):
    # Check horizontal
    for row in range(6):
        for col in range(4):
            if board[row][col] == 'X' and board[row][col+1] == 'X' and board[row][col+2] == 'X' and board[row][col+3] == 'X':
                return True
    # Check vertical
    for col in range(7):
        for row in range(3):
            if board[row][col] == 'X' and board[row+1][col] == 'X' and board[row+2][col] == 'X' and board[row+3][-1] == 'X':
                return True
    # Check diagonals
    for r in range(6):
        for c in range(7):
            for dr, dc in DIAGONAL_DIRS:
                if dr == 0 and dc == 0:
                    continue
                if has_four_in_a_row(board, r, c, dr, dc):
                    return True
    return False

# Check if the opponent has a winning sequence
def is_opponent_winner(board):
    # Same logic as above but for 'Y'
    for row in range(6):
        for col in range(4):
            if board[row][col] == 'Y' and board[row][col+1] == 'Y' and board[row][col+2] == 'Y' and board[row][col+3] == 'Y':
                return True
    for col in range(7):
        for row in range(3):
            if board[row][col] == 'Y' and board[row+1][col] == 'Y' and board[row+2][col] == 'Y' and board[row+3][col] == 'Y':
                return True
    for r in range(6):
        for c in range(7):
            for dr, dc in DIAGONAL_DIRS:
                if dr == 0 and dc == 0:
                    continue
                count = 0
                r2, c2 = r, c
                while 0 <= r2 < 6 and 0 <= c2 < 7 and board[r2][c2] == 'Y':
                    count += 1
                    r2 += dr
                    c2 += dc
                r2, c2 = r - dr, c - dc
                while 0 <= r2 < 6 and 0 <= c2 < 7 and board[r2][c2] == 'Y':
                    count += 1
                    r2 -= dr
                    c2 -= dc
                if count >= 4:
                    return True
    return False

# Evaluate board state: -1 for loss, 0 for draw, 1 for win
def evaluate_board(board):
    if is_winner(board):
        return 1
    if is_opponent_winner(board):
        return -1
    return 0

# Minimax with alpha-beta pruning and depth limiting
def minimax(board, depth, alpha, beta, maximizing_player):
    # Termination: check if game is over
    if is_winner(board):
        return 1
    if is_opponent_winner(board):
        return -1
    if depth == 0:
        return evaluate_board(board)
    
    # Get valid moves (non-full columns)
    valid_moves = []
    for col in range(7):
        # Check if column is not full
        full = False
        for row in range(5, -1, -1):
            if board[row][col] == '':
                full = False
                break
        else:
            full = True
        if not full:
            valid_moves.append(col)
    
    # If no moves, draw
    if not valid_moves:
        return 0
    
    if maximizing_player:
        max_eval = float('-inf')
        for col in valid_moves:
            # Make a copy of the board
            new_board = copy.deepcopy(board)
            # Drop token into the bottom-most empty cell
            row = 5
            while row >= 0 and new_board[row][col] != '':
                row -= 1
            new_board[row][col] = 'X'
            eval_val = minimax(new_board, depth - 1, alpha, beta, False)
            max_eval = max(max_eval, eval_val)
            alpha = max(alpha, eval_val)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for col in valid_moves:
            new_board = copy.deepcopy(board)
            row = 5
            while row >= 0 and new_board[row][col] != '':
                row -= 1
            new_board[row][col] = 'Y'
            eval_val = minimax(new_board, depth - 1, alpha, beta, True)
            min_eval = min(min_eval, eval_val)
            beta = min(beta, eval_val)
            if beta <= alpha:
                break
        return min_eval

# Count number of nodes visited in a search
node_count = 0

# Heuristic function: returns best column to play
def myHeuristic(board):
    global node_count
    node_count = 0

    # Immediate win check: if we can win in one move
    valid_moves = []
    for col in range(7):
        full = False
        for row in range(5, -1, -1):
            if board[row][col] == '':
                full = False
                break
        else:
            full = True
        if not full:
            valid_moves.append(col)

    # Try each valid move and check if it leads to a win
    for col in valid_moves:
        # Drop an 'X' into the column
        row = 5
        while row >= 0 and board[row][col] != '':
            row -= 1
        if row < 0:
            continue
        # Create a new board
        new_board = copy.deepcopy(board)
        new_board[row][col] = 'X'
        
        # Check if this move wins
        if is_winner(new_board):
            return col

    # If no immediate win, do iterative deepening up to max depth
    for depth in range(1, MAX_DEPTH + 1):
        node_count = 0
        if node_count >= NODE_BUDGET:
            break
        # Perform minimax with alpha-beta pruning
        best_col = -1
        best_score = float('-inf')
        valid_moves = []
        for col in range(7):
            full = False
            for row in range(5, -1, -1):
                if board[row][col] == '':
                    full = False
                    break
            else:
                full = True
            if not full:
                valid_moves.append(col)

        if not valid_moves:
            break

        # Try each move
        for col in valid_moves:
            row = 5
            while row >= 0 and board[row][col] != '':
                row -= 1
            if row < 0:
                continue
            new_board = copy.deepcopy(board)
            new_board[row][col] = 'X'
            score = minimax(new_board, depth, float('-inf'), float('inf'), False)
            if score > best_score:
                best_score = score
                best_col = col

        if best_col != -1:
            return best_col

    # If no winning move found, fall back to a reasonable default
    # Choose a column with the most empty cells (most likely to be useful)
    empty_counts = [0] * 7
    for col in range(7):
        count = 0
        for row in range(6):
            if board[row][col] == '':
                count += 1
        empty_counts[col] = count
    # Return the column with the most empty cells
    max_empty = max(empty_counts)
    for col in range(7):
        if empty_counts[col] == max_empty:
            return col

    # Fallback: return first valid column
    for col in range(7):
        full = False
        for row in range(5, -1, -1):
            if board[row][col] == '':
                full = False
                break
        else:
            full = True
        if not full:
            return col

    return 0
