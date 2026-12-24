import copy
from collections import defaultdict

def myHeuristic(board):
    # Iterative deepening with alpha-beta pruning (max depth 6, node budget 150k)
    best_col = None
    best_score = -float('inf')
    node_count = 0

    for depth in range(6):
        if node_count >= 150000:
            break  # Respect node budget
        col, score = alpha_beta_search(board, depth, float('-inf'), float('inf'), depth)
        if score > best_score:
            best_score = score
            best_col = col
        node_count = 0  # Reset node count for next depth

    return best_col

def alpha_beta_search(board, depth, alpha, beta, depth_limit):
    global node_count
    node_count += 1

    # Check for immediate win
    if check_win(board, 'X'):
        return 0, 0  # Win immediately

    # Check for opponent win (block if possible)
    if check_win(board, 'Y'):
        return -float('inf'), 0  # Avoid opponent win

    # Generate legal moves
    moves = get_legal_moves(board)

    if depth == depth_limit:
        return evaluate(board), 0  # Static evaluation

    best_score = -float('inf')
    best_col = None

    for col in moves:
        new_board = place_token(board, col)
        score, _ = alpha_beta_search(new_board, depth + 1, alpha, beta, depth_limit)

        if score > best_score:
            best_score = score
            best_col = col
            if alpha < best_score:
                alpha = best_score
                if alpha >= beta:
                    break  # Beta cutoff

    return best_score, best_col

def evaluate(board):
    # Simple heuristic: Prioritize long chains of X and block Y
    score = 0

    # Check horizontal chains (X)
    for row in board:
        for i in range(4):
            if all(cell == 'X' for cell in row[i:i+4]):
                score += 1000  # High reward for horizontal win

    # Check vertical chains (X)
    for col in range(7):
        for row in range(3):
            if all(board[row][col] == 'X' for row in range(row+1, row+4)):
                score += 1000  # High reward for vertical win

    # Check diagonal chains (X, positive slope)
    for row in range(3):
        for col in range(4):
            if all(board[row + i][col + i] == 'X' for i in range(4)):
                score += 1000  # High reward for diagonal win

    # Check horizontal chains (Y) and penalize
    for row in board:
        for i in range(4):
            if all(cell == 'Y' for cell in row[i:i+4]):
                score -= 1000  # Penalize opponent win

    # Check vertical chains (Y) and penalize
    for col in range(7):
        for row in range(3):
            if all(board[row][col] == 'Y' for row in range(row+1, row+4)):
                score -= 1000  # Penalize opponent win

    # Check diagonal chains (Y) and penalize
    for row in range(3):
        for col in range(4):
            if all(board[row + i][col + i] == 'Y' for i in range(4)):
                score -= 1000  # Penalize opponent win

    return score

def place_token(board, col):
    new_board = [row.copy() for row in board]
    for row in range(5, -1, -1):
        if new_board[row][col] == '':
            new_board[row][col] = 'X'
            break
    return new_board

def get_legal_moves(board):
    moves = []
    for col in range(7):
        if any(cell == '' for cell in board[col]):
            moves.append(col)
    return moves

def check_win(board, symbol):
    # Check horizontal
    for row in board:
        for i in range(4):
            if all(cell == symbol for cell in row[i:i+4]):
                return True

    # Check vertical
    for col in range(7):
        for row in range(3):
            if all(board[row][col] == symbol for row in range(row+1, row+4)):
                return True

    # Check diagonal (positive slope)
    for row in range(3):
        for col in range(4):
            if all(board[row + i][col + i] == symbol for i in range(4)):
                return True

    # Check diagonal (negative slope)
    for row in range(3, 6):
        for col in range(4):
            if all(board[row - i][col + i] == symbol for i in range(4)):
                return True

    return False
