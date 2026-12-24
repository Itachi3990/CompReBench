ENDGAME_EXACT_FENCES = 26
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000

def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # --- Step 1: Count lands and evaluate immediate threats ---
    x_land = y_land = 0
    for r in range(1, 7, 2):  # Odd rows (land centers)
        for c in range(1, 13, 2):
            if board[r][c] == 'X':
                x_land += 1
            elif board[r][c] == 'Y':
                y_land += 1

    # --- Step 2: Check for forced enclosures (0-depth moves) ---
    def is_forced_enclosure(board):
        for r in range(1, 7, 2):  # Odd rows
            for c in range(1, 13, 2):
                # Check if this land is 3-fenced (can be completed with 1 move)
                top = board[r-1][c] == 'w'  # Horizontal fence above
                bottom = board[r+1][c] == '3'  # Vertical fence below
                left = board[r][c-1] == '3'  # Vertical fence left
                right = board[r][c+1] == 'w'  # Horizontal fence right
                if top and bottom and left and right:
                    return (r, c)  # Return the center cell (land) to claim
        return None

    forced_move = is_forced_enclosure(board)
    if forced_move:
        return forced_move

    # --- Step 3: Evaluate quiescence (no forced moves) ---
    def quiescence_evaluation(board):
        # Count unclaimed lands with exactly 2 fences (no branching)
        x_land_2f = y_land_2f = 0
        for r in range(1, 7, 2):
            for c in range(1, 13, 2):
                top = board[r-1][c] in ('w', '3')
                bottom = board[r+1][c] in ('w', '3')
                left = board[r][c-1] in ('w', '3')
                right = board[r][c+1] in ('w', '3')
                if (board[r][c] == '' and top and bottom and left and right):
                    # Land is 2-fenced (can be claimed with 1 move)
                    if board[r-1][c] == 'w' and board[r+1][c] == '3' and board[r][c-1] == '3':
                        x_land_2f += 1  # Assume 'X' will claim it (optimistic)
                    elif board[r-1][c] == '3' and board[r+1][c] == 'w' and board[r][c-1] == 'w':
                        y_land_2f += 1
        return x_land_2f - y_land_2f  # Prefer claiming 2-fenced lands

    if quiescence_evaluation(board) > 0:
        # Prioritize claiming 2-fenced lands (if any)
        for r in range(1, 7, 2):
            for c in range(1, 13, 2):
                top = board[r-1][c] in ('w', '3')
                bottom = board[r+1][c] in ('w', '3')
                left = board[r][c-1] in ('w', '3')
                right = board[r][c+1] in ('w', '3')
                if (board[r][c] == '' and top and bottom and left and right):
                    if board[r-1][c] == 'w' and board[r+1][c] == '3' and board[r][c-1] == '3':
                        return (r, c)  # Claim 2-fenced land (X's turn)
        return None  # No 2-fenced lands left

    # --- Step 4: Iterative Deepening with Alpha-Beta Pruning ---
    from collections import deque
    from itertools import product

    def get_unplanted_fences(board):
        return [(r, c) for r in range(7) for c in range(13) if (r + c) % 2 == 1 and board[r][c] == '']

    def evaluate_position(board):
        x_land = y_land = 0
        for r in range(1, 7, 2):
            for c in range(1, 13, 2):
                if board[r][c] == 'X':
                    x_land += 1
                elif board[r][c] == 'Y':
                    y_land += 1
        return x_land - y_land  # Higher = better for X

    def minimax(board, depth, alpha, beta, maximizing_player):
        if depth == 0 or len(get_unplanted_fences(board)) <= ENDGAME_EXACT_FENCES:
            return evaluate_position(board)

        if maximizing_player:
            max_eval = -float('inf')
            for r, c in get_unplanted_fences(board):
                new_board = [row[:] for row in board]  # Deep copy
                if (r + c) % 2 == 1:  # Ensure it's a fence slot
                    if (r + 1) % 2 == 1:  # Horizontal fence
                        new_board[r][c] = 'w'
                    else:  # Vertical fence
                        new_board[r][c] = '3'
                eval = minimax(new_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for r, c in get_unplanted_fences(board):
                new_board = [row[:] for row in board]
                if (r + c) % 2 == 1:
                    if (r + 1) % 2 == 1:
                        new_board[r][c] = '3'  # Opponent's move (Y)
                    else:
                        new_board[r][c] = 'w'
                eval = minimax(new_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    # --- Step 5: Select best move using iterative deepening ---
    best_move = None
    best_eval = -float('inf')
    for depth in range(1, MAX_SEARCH_DEPTH + 1):
        if len(get_unplanted_fences(board)) <= ENDGAME_EXACT_FENCES:
            depth_limit = len(get_unplanted_fences(board))
        else:
            depth_limit = depth

        # Limit nodes to NODE_BUDGET per depth
        visited = set()
        def limited_minimax(board, depth, alpha, beta, maximizing_player):
            if depth == 0 or len(get_unplanted_fences(board)) <= ENDGAME_EXACT_FENCES:
                return evaluate_position(board)

            if maximizing_player:
                max_eval = -float('inf')
                for r, c in get_unplanted_fences(board):
                    if (r, c) not in visited and len(visited) < NODE_BUDGET:
                        visited.add((r, c))
                        new_board = [row[:] for row in board]
                        if (r + c) % 2 == 1:
                            if (r + 1) % 2 == 1:
                                new_board[r][c] = 'w'
                            else:
                                new_board[r][c] = '3'
                        eval = limited_minimax(new_board, depth - 1, alpha, beta, False)
                        max_eval = max(max_eval, eval)
                        alpha = max(alpha, eval)
                        if beta <= alpha:
                            break
                return max_eval
            else:
                min_eval = float('inf')
                for r, c in get_unplanted_fences(board):
                    if (r, c) not in visited and len(visited) < NODE_BUDGET:
                        visited.add((r, c))
                        new_board = [row[:] for row in board]
                        if (r + c) % 2 == 1:
                            if (r + 1) % 2 == 1:
                                new_board[r][c] = '3'
                            else:
                                new_board[r][c] = 'w'
                        eval = limited_minimax(new_board, depth - 1, alpha, beta, True)
                        min_eval = min(min_eval, eval)
                        beta = min(beta, eval)
                        if beta <= alpha:
                            break
                return min_eval

        # Search with depth limit
        eval = limited_minimax(board, depth_limit, -float('inf'), float('inf'), True)
        if eval > best_eval:
            best_eval = eval
            best_move = next((r, c) for r, c in get_unplanted_fences(board) if (r, c) not in visited)

    return best_move
