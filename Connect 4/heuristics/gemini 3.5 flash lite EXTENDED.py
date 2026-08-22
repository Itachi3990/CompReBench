def myHeuristic(board: list[list[str]]) -> int:
    """
    Heuristic function for Connect Four using Minimax with Alpha-Beta Pruning.
    Plays as 'X' against 'Y', targeting depth 6 while capping nodes at 150,000.
    Prioritizes winning > drawing > losing.
    """
    ROWS = 6
    COLS = 7

    def get_valid_locations(b):
        return [c for c in range(COLS) if b[0][c] == '']

    def get_next_open_row(b, col):
        for r in range(ROWS - 1, -1, -1):
            if b[r][col] == '':
                return r
        return -1

    def winning_move(b, piece):
        # Horizontal check
        for r in range(ROWS):
            for c in range(COLS - 3):
                if (b[r][c] == piece and b[r][c+1] == piece and 
                    b[r][c+2] == piece and b[r][c+3] == piece):
                    return True
        # Vertical check
        for r in range(ROWS - 3):
            for c in range(COLS):
                if (b[r][c] == piece and b[r+1][c] == piece and 
                    b[r+2][c] == piece and b[r+3][c] == piece):
                    return True
        # Positive diagonal check
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                if (b[r][c] == piece and b[r+1][c+1] == piece and 
                    b[r+2][c+2] == piece and b[r+3][c+3] == piece):
                    return True
        # Negative diagonal check
        for r in range(3, ROWS):
            for c in range(COLS - 3):
                if (b[r][c] == piece and b[r-1][c+1] == piece and 
                    b[r-2][c+2] == piece and b[r-3][c+3] == piece):
                    return True
        return False

    def evaluate_window(window, piece):
        score = 0
        opp_piece = 'Y' if piece == 'X' else 'X'
        
        if window.count(piece) == 4:
            score += 100000
        elif window.count(piece) == 3 and window.count('') == 1:
            score += 100
        elif window.count(piece) == 2 and window.count('') == 2:
            score += 10
            
        if window.count(opp_piece) == 3 and window.count('') == 1:
            score -= 80
        return score

    def score_position(b, piece):
        score = 0
        # Center column preference
        center_array = [b[r][COLS // 2] for r in range(ROWS)]
        center_count = center_array.count(piece)
        score += center_count * 10

        # Horizontal score
        for r in range(ROWS):
            row_array = b[r]
            for c in range(COLS - 3):
                window = row_array[c:c+4]
                score += evaluate_window(window, piece)

        # Vertical score
        for c in range(COLS):
            col_array = [b[r][c] for r in range(ROWS)]
            for r in range(ROWS - 3):
                window = col_array[r:r+4]
                score += evaluate_window(window, piece)

        # Positive diagonal score
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                window = [b[r+i][c+i] for i in range(4)]
                score += evaluate_window(window, piece)

        # Negative diagonal score
        for r in range(3, ROWS):
            for c in range(COLS - 3):
                window = [b[r-i][c+i] for i in range(4)]
                score += evaluate_window(window, piece)

        return score

    def is_terminal_node(b):
        return winning_move(b, 'X') or winning_move(b, 'Y') or len(get_valid_locations(b)) == 0

    node_count = [0]

    def alpha_beta(b, depth, alpha, beta, maximizing_player):
        node_count[0] += 1
        terminal = is_terminal_node(b)
        
        if depth == 0 or terminal or node_count[0] >= 150000:
            if terminal:
                if winning_move(b, 'X'):
                    return (None, 10000000 + depth)
                elif winning_move(b, 'Y'):
                    return (None, -10000000 - depth)
                else:
                    return (None, 0) # Draw
            else:
                return (None, score_position(b, 'X'))

        valid_locations = get_valid_locations(b)
        # Order columns from center outwards for optimal alpha-beta pruning efficiency
        center_col = COLS // 2
        valid_locations.sort(key=lambda x: abs(x - center_col))

        if maximizing_player:
            value = -float('inf')
            best_col = valid_locations[0] if valid_locations else 0
            for col in valid_locations:
                row = get_next_open_row(b, col)
                b_copy = [row_list[:] for row_list in b]
                b_copy[row][col] = 'X'
                new_score = alpha_beta(b_copy, depth - 1, alpha, beta, False)[1]
                if new_score > value:
                    value = new_score
                    best_col = col
                alpha = max(alpha, value)
                if alpha >= beta or node_count[0] >= 150000:
                    break
            return best_col, value
        else:
            value = float('inf')
            best_col = valid_locations[0] if valid_locations else 0
            for col in valid_locations:
                row = get_next_open_row(b, col)
                b_copy = [row_list[:] for row_list in b]
                b_copy[row][col] = 'Y'
                new_score = alpha_beta(b_copy, depth - 1, alpha, beta, True)[1]
                if new_score < value:
                    value = new_score
                    best_col = col
                beta = min(beta, value)
                if alpha >= beta or node_count[0] >= 150000:
                    break
            return best_col, value

    best_col, _ = alpha_beta(board, 6, -float('inf'), float('inf'), True)

    if best_col is None or board[0][best_col] != '':
        valid = get_valid_locations(board)
        return valid[0] if valid else 0

    return best_col