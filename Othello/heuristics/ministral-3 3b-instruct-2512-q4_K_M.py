def myHeuristic(board):
    # Deep copy the board to avoid modifying the original
    board_copy = [row.copy() for row in board]

    # Precompute all possible moves (legal X-moves)
    legal_moves = []
    empty_cells = [(i, j) for i in range(7) for j in range(6) if board_copy[i][j] == '']

    for i, j in empty_cells:
        if is_legal_move(board_copy, i, j):
            legal_moves.append((i, j))

    if not legal_moves:
        return None  # No legal moves (should not happen per contract)

    # Prioritize moves that maximize X's advantage (captures + board control)
    # Strategy: Prefer moves that:
    # 1. Capture at least one Y token (mandatory)
    # 2. Maximize X's token count (directly or indirectly via future traps)
    # 3. Avoid obvious Y counterplay (e.g., blocking Y's potential threats)

    # Sort moves by heuristic score (descending)
    def move_score(move):
        i, j = move
        board_copy = [row.copy() for row in board]
        board_copy[i][j] = 'X'
        captures = count_captured(board_copy, i, j)
        x_count = count_x(board_copy)
        y_count = count_y(board_copy)
        # Score: captures (highest priority) + X count (secondary) + board control
        return (captures, x_count, i, j)  # Sort by captures first, then X count

    legal_moves.sort(key=move_score, reverse=True)

    # Return the best move (first in sorted list)
    return legal_moves[0]

# --- Helper Functions ---
def is_legal_move(board, i, j):
    """Check if placing X at (i,j) forms a valid trap (captures at least one Y)."""
    directions = [
        (0, 1), (1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)  # 6 directions
    ]
    for di, dj in directions:
        # Check all 8 directions for opponent tokens
        x_positions = []
        y_positions = []
        for ni, nj in [(i + k*di, j + k*dj) for k in range(1, 7)]:
            if 0 <= ni < 7 and 0 <= nj < 6:
                if board[ni][nj] == 'X':
                    x_positions.append((ni, nj))
                elif board[ni][nj] == 'Y':
                    y_positions.append((ni, nj))
        # If no X tokens in the line, skip
        if not x_positions:
            continue
        # Check if the line contains at least one Y token
        if not y_positions:
            continue
        # Check if the line is "sandwiched" (X-Y-X or X-Y-Y-X, etc.)
        # (Simplified: at least one X and one Y in the line)
        if len(x_positions) >= 1 and len(y_positions) >= 1:
            return True
    return False

def count_captured(board, i, j):
    """Count Y tokens captured by placing X at (i,j)."""
    directions = [
        (0, 1), (1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]
    total_captured = 0
    for di, dj in directions:
        for ni, nj in [(i + k*di, j + k*dj) for k in range(1, 7)]:
            if 0 <= ni < 7 and 0 <= nj < 6:
                if board[ni][nj] == 'Y':
                    total_captured += 1
    return total_captured

def count_x(board):
    """Count X tokens on the board."""
    return sum(row.count('X') for row in board)

def count_y(board):
    """Count Y tokens on the board."""
    return sum(row.count('Y') for row in board)
