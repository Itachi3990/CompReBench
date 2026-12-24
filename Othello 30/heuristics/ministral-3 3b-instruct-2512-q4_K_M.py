def myHeuristic(board: list[list[str]]) -> list[int]:
    # Deep copy to avoid modifying the original board
    board_copy = [row[:] for row in board]
    empty_cells = [(i, j) for i in range(5) for j in range(6) if board_copy[i][j] == '']

    # Iterate over empty cells and evaluate legal moves
    for (i, j) in empty_cells:
        if is_legal_move(board_copy, i, j):
            return [i, j]

    # If no legal move (shouldn't happen per contract), return None (handled externally)
    return None

def is_legal_move(board: list[list[str]], i: int, j: int) -> bool:
    """Check if placing 'X' at (i,j) is legal under the rules."""
    # Check all 8 directions for opponent tokens to trap
    directions = [
        (-1, 0), (1, 0),  # Vertical
        (0, -1), (0, 1),  # Horizontal
        (-1, -1), (-1, 1), (1, -1), (1, 1)  # Diagonals
    ]

    for di, dj in directions:
        # Explore the line in both directions (toward and away from existing 'X')
        for step in [-1, 1]:
            x, y = i + di * step, j + dj * step
            line = []
            while 0 <= x < 5 and 0 <= y < 6 and board[x][y] != '':
                line.append((x, y))
                x += di * step
                y += dj * step

            # Check if the line contains at least one 'Y' and one 'X' (sandwiching)
            if line and ('X' in board[x][y] for x, y in line if board[x][y] != ''):
                # Count opponent tokens ('Y') in the line
                y_count = sum(1 for x, y in line if board[x][y] == 'Y')
                if y_count > 0:
                    return True  # Legal move found

    return False

# --- Improved Evaluation Logic ---
def evaluate_move(board: list[list[str]], i: int, j: int) -> int:
    """Evaluate the strength of a move by simulating its effect."""
    board_copy = [row[:] for row in board]
    board_copy[i][j] = 'X'

    # Check all 8 directions for captures
    directions = [
        (-1, 0), (1, 0),  # Vertical
        (0, -1), (0, 1),  # Horizontal
        (-1, -1), (-1, 1), (1, -1), (1, 1)  # Diagonals
    ]

    total_captures = 0
    for di, dj in directions:
        for step in [-1, 1]:
            x, y = i + di * step, j + dj * step
            line = []
            while 0 <= x < 5 and 0 <= y < 6 and board_copy[x][y] != '':
                line.append((x, y))
                x += di * step
                y += dj * step

            # Count opponent tokens ('Y') in the line
            y_count = sum(1 for x, y in line if board_copy[x][y] == 'Y')
            if y_count > 0:
                total_captures += y_count

    # Prioritize moves with higher captures (win), then balance (draw)
    return total_captures

# --- Optimized Search (Iterative Deepening with Pruning) ---
def myHeuristic_with_search(board: list[list[str]], depth=5, node_limit=8000) -> list[int]:
    """Advanced version with iterative deepening and pruning."""
    empty_cells = [(i, j) for i in range(5) for j in range(6) if board[i][j] == '']
    visited = set()
    best_move = None
    node_count = 0

    def dfs(current_board, depth_left, path):
        nonlocal node_count, best_move
        node_count += 1
        if node_count > node_limit:
            return float('-inf')

        if depth_left <= 0:
            return evaluate_board(current_board)

        for (i, j) in empty_cells:
            if is_legal_move(current_board, i, j):
                new_board = [row[:] for row in current_board]
                new_board[i][j] = 'X'
                score = dfs(new_board, depth_left - 1, path + [(i, j)])
                if score > evaluate_board(current_board):
                    best_move = path + [(i, j)]

        return evaluate_board(current_board)

    def evaluate_board(board):
        """Count 'X' and 'Y' tokens to determine score."""
        x_count = sum(row.count('X') for row in board)
        y_count = sum(row.count('Y') for row in board)
        return x_count - y_count  # Higher score = better for 'X'

    # Iterative deepening
    for d in range(depth):
        node_count = 0
        dfs(board, d, [])
        if best_move:
            return best_move

    return None  # No move found (shouldn't happen per contract)
