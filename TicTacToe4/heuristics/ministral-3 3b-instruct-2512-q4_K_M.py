def myHeuristic(board: list[list[str]]) -> list[int]:
    # Deep copy the board to avoid modifying the original
    board_copy = [row[:] for row in board]
    empty_cells = [(i, j) for i in range(4) for j in range(4) if board_copy[i][j] == '']

    # Priority 1: Win immediately
    for i, j in empty_cells:
        board_copy[i][j] = 'X'
        if check_win(board_copy, 'X'):
            return [i, j]
        board_copy[i][j] = ''

    # Priority 2: Block opponent's win (avoid losing)
    for i, j in empty_cells:
        board_copy[i][j] = 'X'
        if check_win(board_copy, 'Y'):
            board_copy[i][j] = ''
            continue  # Skip this move (opponent can win)
        board_copy[i][j] = ''

    # Priority 3: Force a draw (if no immediate win/block)
    # Use minimax-like reasoning with limited depth (4 plies)
    best_score = -float('inf')
    best_move = None

    for i, j in empty_cells:
        board_copy[i][j] = 'X'
        score = evaluate_board(board_copy, 'X', 'Y', depth=4)
        board_copy[i][j] = ''

        # Prefer moves that lead to higher scores (avoid losing)
        if score > best_score:
            best_score = score
            best_move = [i, j]

    return best_move

# Helper: Check if a player has 4 in a row (or diagonal)
def check_win(board: list[list[str]], player: str) -> bool:
    # Check rows, columns, and diagonals
    directions = [
        [(i, j) for i in range(4) for j in range(4) if board[i][j] == player],  # Row
        [(i, j) for j in range(4) for i in range(4) if board[i][j] == player],  # Column
        [(i, j) for i in range(4) for j in range(4) if (i == j) and board[i][j] == player],  # Diagonal (top-left to bottom-right)
        [(i, j) for i in range(4) for j in range(4) if (i + j == 3) and board[i][j] == player]  # Diagonal (top-right to bottom-left)
    ]

    for direction in directions:
        if len(direction) >= 4:
            return True
    return False

# Helper: Evaluate board state (simplified for 4-ply lookahead)
def evaluate_board(board: list[list[str]], x_player: str, y_player: str, depth: int) -> int:
    # Base case: Terminal state (game over)
    if check_win(board, x_player) or check_win(board, y_player):
        return 10 if check_win(board, x_player) else -10

    # If depth limit reached, return 0 (no further lookahead)
    if depth <= 0:
        return 0

    # Simulate opponent's move (Y's turn)
    empty_cells = [(i, j) for i in range(4) for j in range(4) if board[i][j] == '']
    if not empty_cells:
        return 0

    # Minimax-like evaluation: Prefer X's moves
    best_score = -float('inf')
    for i, j in empty_cells:
        board_copy = [row[:] for row in board]
        board_copy[i][j] = x_player
        score = evaluate_board(board_copy, x_player, y_player, depth - 1)
        if score > best_score:
            best_score = score

    return best_score
