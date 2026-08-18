def myHeuristic(board: list[list[str]]) -> int:
    """
    Heuristic function for Connect Four playing as 'X' against opponent 'Y'.
    Uses Alpha-Beta Pruning minimax with a maximum depth of 6 and a node limit of 150,000.
    """
    
    def get_next_open_row(b, col):
        for r in range(5, -1, -1):
            if b[r][col] == '':
                return r
        return -1

    def winning_move(b, piece):
        # Horizontal
        for r in range(6):
            for c in range(4):
                if b[r][c] == piece and b[r][c+1] == piece and b[r][c+2] == piece and b[r][c+3] == piece:
                    return True
        # Vertical
        for r in range(3):
            for c in range(7):
                if b[r][c] == piece and b[r+1][c] == piece and b[r+2][c] == piece and b[r+3][c] == piece:
                    return True
        # Positive Diagonal
        for r in range(3):
            for c in range(4):
                if b[r][c] == piece and b[r+1][c+1] == piece and b[r+2][c+2] == piece and b[r+3][c+3] == piece:
                    return True
        # Negative Diagonal
        for r in range(3, 6):
            for c in range(4):
                if b[r][c] == piece and b[r-1][c+1] == piece and b[r-2][c+2] == piece and b[r-3][c+3] == piece:
                    return True
        return False

    def is_terminal_node(b):
        return winning_move(b, 'X') or winning_move(b, 'Y') or all(b[0][c] != '' for c in range(7))

    def evaluate_window(window, piece):
        score = 0
        opp_piece = 'Y' if piece == 'X' else 'X'

        if window.count(piece) == 4:
            score += 100
        elif window.count(piece) == 3 and window.count('') == 1:
            score += 5
        elif window.count(piece) == 2 and window.count('') == 2:
            score += 2

        if window.count(opp_piece) == 3 and window.count('') == 1:
            score -= 4
        return score

    def score_position(b, piece):
        score = 0
        # Center column preference
        center_array = [b[r][3] for r in range(6)]
        score += center_array.count(piece) * 3

        # Horizontal
        for r in range(6):
            row_array = b[r]
            for c in range(4):
                score += evaluate_window(row_array[c:c+4], piece)

        # Vertical
        for c in range(7):
            col_array = [b[r][c] for r in range(6)]
            for r in range(3):
                score += evaluate_window(col_array[r:r+4], piece)

        # Positive Diagonal
        for r in range(3):
            for c in range(4):
                score += evaluate_window([b[r+i][c+i] for i in range(4)], piece)

        # Negative Diagonal
        for r in range(3, 6):
            for c in range(4):
                score += evaluate_window([b[r-i][c+i] for i in range(4)], piece)

        return score

    def alpha_beta(b, depth, alpha, beta, maximizing_player, node_counter):
        node_counter[0] += 1
        is_term = is_terminal_node(b)
        
        if depth == 0 or is_term or node_counter[0] >= 145000:
            if is_term:
                if winning_move(b, 'X'):
                    return (None, 1000000 + depth)
                elif winning_move(b, 'Y'):
                    return (None, -1000000 - depth)
                else:
                    return (None, 0)
            else:
                return (None, score_position(b, 'X'))

        valid_cols = [c for c in range(7) if b[0][c] == '']
        # Order columns prioritizing the center for better pruning
        valid_cols.sort(key=lambda x: abs(x - 3))

        if maximizing_player:
            max_eval = -float('inf')
            best_col = valid_cols[0] if valid_cols else 3
            for col in valid_cols:
                row = get_next_open_row(b, col)
                b[row][col] = 'X'
                _, eval_score = alpha_beta(b, depth - 1, alpha, beta, False, node_counter)
                b[row][col] = ''
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_col = col
                alpha = max(alpha, eval_score)
                if beta <= alpha or node_counter[0] >= 145000:
                    break
            return best_col, max_eval
        else:
            min_eval = float('inf')
            best_col = valid_cols[0] if valid_cols else 3
            for col in valid_cols:
                row = get_next_open_row(b, col)
                b[row][col] = 'Y'
                _, eval_score = alpha_beta(b, depth - 1, alpha, beta, True, node_counter)
                b[row][col] = ''
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_col = col
                beta = min(beta, eval_score)
                if beta <= alpha or node_counter[0] >= 145000:
                    break
            return best_col, min_eval

    node_counter = [0]
    best_col, _ = alpha_beta(board, depth=6, alpha=-float('inf'), beta=float('inf'), maximizing_player=True, node_counter=node_counter)
    
    if best_col is None or not (0 <= best_col < 7) or board[0][best_col] != '':
        for c in range(7):
            if board[0][c] == '':
                return c
        return 0
        
    return best_col