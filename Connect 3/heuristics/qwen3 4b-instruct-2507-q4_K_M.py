import copy
import sys
from typing import List, Tuple, Optional

# Constants
GRID_SIZE = 5
MAX_SEARCH_DEPTH = 8
NODE_BUDGET = 150000
MAX_MOVES = 25  # Total cells in 5x5 grid

# Direction vectors for diagonals (row_delta, col_delta)
DIAGONAL_DIRS = [
    (-1, -1), (-1, 1),  # Negative slopes
    (1, -1), (1, 1)     # Positive slopes
]

# Win conditions: three or more contiguous tokens in a row
def check_win(board: List[List[str]], player: str) -> bool:
    """Check if the given player has a winning sequence of 3+ contiguous tokens."""
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            # Horizontal
            if board[row][col] == player:
                if check_line(board, row, col, 0, 1, player, 3):
                    return True
            # Vertical
            if board[row][col] == player:
                if check_line(board, row, col, 1, 0, player, 3):
                    return True
            # Diagonal (positive slope)
            if board[row][col] == player:
                if check_line(board, row, col, -1, 1, player, 3):
                    return True
            # Diagonal (negative slope)
            if board[row][col] == player:
                if check_line(board, row, col, 1, 1, player, 3):
                    return True
    return False

def check_line(board: List[List[str]], start_row: int, start_col: int, dr: int, dc: int, player: str, length: int) -> bool:
    """Check if there's a sequence of at least `length` consecutive tokens in direction (dr, dc)."""
    count = 0
    r, c = start_row, start_col
    while 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE and board[r][c] == player:
        count += 1
        r += dr
        c += dc
    return count >= length

# Evaluate board state with priority: win > draw > lose
def evaluate_board(board: List[List[str]]) -> int:
    """Returns a score indicating how favorable the board is for 'X'. Higher is better."""
    # Check if X already has a win
    if check_win(board, 'X'):
        return 100000  # Win immediately

    # Check if Y has a win
    if check_win(board, 'Y'):
        return -100000  # Loss

    # If no win, evaluate based on potential moves and board density
    score = 0

    # Count potential 3-in-a-row threats for X
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if board[row][col] == 'X':
                # Check horizontal
                if check_line(board, row, col, 0, 1, 'X', 3):
                    score += 10
                # Check vertical
                if check_line(board, row, col, 1, 0, 'X', 3):
                    score += 10
                # Check diagonals
                for dr, dc in DIAGONAL_DIRS:
                    if check_line(board, row, col, dr, dc, 'X', 3):
                        score += 10

    # Count potential 3-in-a-row threats for Y
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if board[row][col] == 'Y':
                # Check horizontal
                if check_line(board, row, col, 0, 1, 'Y', 3):
                    score -= 10
                # Check vertical
                if check_line(board, row, col, 1, 0, 'Y', 3):
                    score -= 10
                # Check diagonals
                for dr, dc in DIAGONAL_DIRS:
                    if check_line(board, row, col, dr, dc, 'Y', 3):
                        score -= 10

    # Add bonus for empty cells that are near potential winning positions
    empty_cells = 0
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if board[row][col] == '':
                # Check if this cell is adjacent to an X or Y sequence
                # Only count if it's in a potential line
                adjacent = False
                for dr, dc in [(0,1), (1,0), (1,1), (1,-1), (-1,1), (-1,-1)]:
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                        if board[nr][nc] == 'X':
                            adjacent = True
                            break
                if adjacent:
                    empty_cells += 1

    # Add small bonus for open space that could lead to X win
    score += empty_cells * 1

    # Avoid over-scoring: cap at reasonable value
    return min(score, 1000)

# Alpha-beta pruning with iterative deepening
def minimax(board: List[List[str]], depth: int, alpha: int, beta: int, maximizing_player: bool, 
            node_count: int, max_depth: int, max_nodes: int) -> Tuple[int, int]:
    """
    Alpha-beta pruning with iterative deepening.
    Returns (best_score, best_column)
    """
    # Termination: if depth is 0 or board is terminal
    if depth == 0:
        return evaluate_board(board), -1  # -1 indicates no move (only used for score)

    # Check if board is terminal
    if check_win(board, 'X'):
        return 100000, -1
    if check_win(board, 'Y'):
        return -100000, -1

    # If node count exceeds budget, return default
    if node_count >= max_nodes:
        return evaluate_board(board), -1

    # Try each column (only if not full)
    best_score = float('-inf') if maximizing_player else float('inf')
    best_col = -1

    # Try all valid columns
    for col in range(GRID_SIZE):
        # Check if column is not full
        full = True
        for row in range(GRID_SIZE):
            if board[row][col] == '':
                full = False
                break
        if full:
            continue

        # Create new board with X placed in column
        new_board = copy.deepcopy(board)
        # Find the bottom-most empty cell
        row_idx = 4
        while row_idx >= 0 and new_board[row_idx][col] != '':
            row_idx -= 1
        if row_idx < 0:
            continue  # Should not happen if not full
        new_board[row_idx][col] = 'X'

        # Recursive call
        score, _ = minimax(new_board, depth - 1, alpha, beta, not maximizing_player, 
                           node_count + 1, max_depth, max_nodes)

        if maximizing_player:
            if score > best_score:
                best_score = score
                best_col = col
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break  # Pruning
        else:
            if score < best_score:
                best_score = score
                best_col = col
            beta = min(beta, best_score)
            if beta <= alpha:
                break  # Pruning

    return best_score, best_col

def myHeuristic(board: List[List[str]]) -> int:
    """
    Heuristic function for 'X' that uses iterative deepening with alpha-beta pruning
    to avoid losing, even if it means drawing.
    """
    # Node budget per depth (reset at each depth)
    node_count = 0
    best_col = -1
    best_score = float('-inf')

    # Try depth from 0 to MAX_SEARCH_DEPTH
    for depth in range(MAX_SEARCH_DEPTH + 1):
        # Reset node count at each depth
        node_count = 0

        # Check for immediate win (depth 0)
        if depth == 0:
            # Check if placing in any column gives immediate win
            for col in range(GRID_SIZE):
                # Check if column is not full
                full = True
                for row in range(GRID_SIZE):
                    if board[row][col] == '':
                        full = False
                        break
                if full:
                    continue

                # Find bottom-most empty cell
                row_idx = 4
                while row_idx >= 0 and board[row_idx][col] != '':
                    row_idx -= 1
                if row_idx < 0:
                    continue

                # Simulate placing X
                new_board = copy.deepcopy(board)
                new_board[row_idx][col] = 'X'

                # Check if this creates a win
                if check_win(new_board, 'X'):
                    return col

        # If we're not at depth 0, do full search with alpha-beta
        if depth > 0:
            # Perform minimax with depth and pruning
            score, col = minimax(board, depth, float('-inf'), float('inf'), True, node_count, MAX_SEARCH_DEPTH, NODE_BUDGET)
            if score > best_score:
                best_score = score
                best_col = col
            # Early cutoff: if node budget exceeded, break
            if node_count >= NODE_BUDGET:
                break

    # If no move found, return best move from search (fallback)
    return best_col if best_col != -1 else 0
