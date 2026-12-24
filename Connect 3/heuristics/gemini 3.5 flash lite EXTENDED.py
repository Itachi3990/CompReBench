def myHeuristic(board: list[list[str]]) -> int:
    """
    Heuristic function for the 5x5 Connect-3 gravity game.
    Returns the optimal column index (0-4) using Alpha-Beta pruning.
    """
    node_count = [0]
    max_depth = 8
    max_nodes = 150000

    def get_valid_res(b):
        return [c for c in range(5) if b[0][c] == '']

    def make_move(b, c, player):
        new_b = [row[:] for row in b]
        for r in range(4, -1, -1):
            if new_b[r][c] == '':
                new_b[r][c] = player
                break
        return new_b

    def check_win(b, player):
        # Horizontal check
        for r in range(5):
            for c in range(3):
                if b[r][c] == player and b[r][c+1] == player and b[r][c+2] == player:
                    return True
        # Vertical check
        for r in range(3):
            for c in range(5):
                if b[r][c] == player and b[r+1][c] == player and b[r+2][c] == player:
                    return True
        # Diagonal down-right check
        for r in range(3):
            for c in range(3):
                if b[r][c] == player and b[r+1][c+1] == player and b[r+2][c+2] == player:
                    return True
        # Diagonal up-right check
        for r in range(2, 5):
            for c in range(3):
                if b[r][c] == player and b[r-1][c+1] == player and b[r-2][c+2] == player:
                    return True
        return False

    def is_full(b):
        return all(b[0][c] != '' for c in range(5))

    def count_open_twos(b, player):
        count = 0
        # Horizontal
        for r in range(5):
            for c in range(3):
                window = [b[r][c], b[r][c+1], b[r][c+2]]
                if window.count(player) == 2 and window.count('') == 1:
                    count += 1
        # Vertical
        for r in range(3):
            for c in range(5):
                window = [b[r][c], b[r+1][c], b[r+2][c]]
                if window.count(player) == 2 and window.count('') == 1:
                    count += 1
        # Diagonal down-right
        for r in range(3):
            for c in range(3):
                window = [b[r][c], b[r+1][c+1], b[r+2][c+2]]
                if window.count(player) == 2 and window.count('') == 1:
                    count += 1
        # Diagonal up-right
        for r in range(2, 5):
            for c in range(3):
                window = [b[r][c], b[r-1][c+1], b[r-2][c+2]]
                if window.count(player) == 2 and window.count('') == 1:
                    count += 1
        return count

    def evaluate(b):
        if check_win(b, 'X'):
            return 10000
        if check_win(b, 'Y'):
            return -10000
        
        score = 0
        score += 100 * count_open_twos(b, 'X')
        score -= 100 * count_open_twos(b, 'Y')
        
        # Center control bonus (column 2 is the center)
        center_x = sum(1 for r in range(5) if b[r][2] == 'X')
        center_y = sum(1 for r in range(5) if b[r][2] == 'Y')
        score += 15 * center_x
        score -= 15 * center_y
        return score

    def alpha_beta(b, depth_left, alpha, beta, maximizing, current_depth=0):
        node_count[0] += 1

        if check_win(b, 'X'):
            return 10000 - current_depth
        if check_win(b, 'Y'):
            return -10000 + current_depth
        if is_full(b) or depth_left == 0 or node_count[0] >= max_nodes:
            return evaluate(b)

        valid_cols = get_valid_res(b)
        if not valid_cols:
            return 0

        # Move ordering: prioritize center columns (2, 1, 3, 0, 4)
        center_order = [2, 1, 3, 0, 4]
        valid_cols.sort(key=lambda x: center_order.index(x))

        if maximizing:
            max_eval = -float('inf')
            for c in valid_cols:
                next_b = make_move(b, c, 'X')
                eval = alpha_beta(next_b, depth_left - 1, alpha, beta, False, current_depth + 1)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha or node_count[0] >= max_nodes:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for c in valid_cols:
                next_b = make_move(b, c, 'Y')
                eval = alpha_beta(next_b, depth_left - 1, alpha, beta, True, current_depth + 1)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha or node_count[0] >= max_nodes:
                    break
            return min_eval

    # Root logic
    valid_cols = get_valid_res(board)
    if not valid_cols:
        return 0

    center_order = [2, 1, 3, 0, 4]
    valid_cols.sort(key=lambda x: center_order.index(x))

    best_col = valid_cols[0]
    best_val = -float('inf')
    alpha = -float('inf')
    beta = float('inf')

    for c in valid_cols:
        next_board = make_move(board, c, 'X')
        if check_win(next_board, 'X'):
            return c  # Take immediate win if available

        val = alpha_beta(next_board, max_depth - 1, alpha, beta, False, current_depth=1)
        if val > best_val:
            best_val = val
            best_col = c
        alpha = max(alpha, val)

        if node_count[0] >= max_nodes:
            break

    return best_col