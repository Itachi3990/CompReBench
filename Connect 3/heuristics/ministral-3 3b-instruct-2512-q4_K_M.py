import copy
from collections import deque

def myHeuristic(board):
    # Iterative deepening with alpha-beta pruning (max depth 8, node budget 150k per depth)
    for depth in range(8):
        if depth == 0:
            # Static evaluation: prefer moves that create immediate threats or block opponent threats
            best_col, score = evaluate_static(board)
            return best_col

        # Dynamic search with alpha-beta pruning
        best_col, _, visited = alpha_beta_search(board, depth, -float('inf'), float('inf'), visited)
        if best_col is not None:
            return best_col

    # Fallback: prefer columns with fewer X's (arbitrary tiebreaker)
    return min(range(5), key=lambda col: sum(1 for row in board if row[col] == 'X'))

def evaluate_static(board):
    """Static evaluation: prefer moves that create immediate threats or block opponent threats."""
    # Check for immediate win (X)
    for col in range(5):
        if can_win(board, col, 'X'):
            return col, float('inf')

    # Check for opponent's immediate win (Y)
    for col in range(5):
        if can_win(board, col, 'Y'):
            return col, -float('inf')

    # Prefer columns with fewer X's (arbitrary heuristic)
    return min(range(5), key=lambda col: sum(1 for row in board if row[col] == 'X'))

def alpha_beta_search(board, depth, alpha, beta, visited):
    """Alpha-beta pruning with node budget."""
    if depth == 0 or len(visited) >= 150000:
        return evaluate_static(board), alpha, visited

    best_col, best_score, visited = -1, -float('inf'), visited.copy()

    for col in range(5):
        if not is_column_full(board, col):
            new_board = place_token(board, col, 'X')
            score, _, _ = alpha_beta_search(new_board, depth - 1, alpha, beta, visited)
            if score > best_score:
                best_score = score
                best_col = col
                alpha = max(alpha, best_score)
                if beta <= alpha:
                    break  # Beta cutoff

    return best_col, best_score, visited

def can_win(board, col, player):
    """Check if placing a token in `col` creates a winning line for `player`."""
    # Simulate placing the token
    new_board = copy.deepcopy(board)
    new_row = max(row for row in range(5) if new_board[row][col] == '')
    if new_row == -1:  # Column full
        return False
    new_board[new_row][col] = player

    # Check horizontal, vertical, and diagonal wins
    for row in range(5):
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1  # Current token
            x, y = row, col
            while 0 <= x < 5 and 0 <= y < 5 and new_board[x][y] == player:
                count += 1
                x += dr
                y += dc
            if count >= 3:
                return True
    return False

def place_token(board, col, player):
    """Place a token in `col` and return the new board."""
    new_board = copy.deepcopy(board)
    new_row = max(row for row in range(5) if new_board[row][col] == '')
    new_board[new_row][col] = player
    return new_board

def is_column_full(board, col):
    """Check if column `col` is full."""
    return all(cell != '' for cell in [row[col] for row in board])
