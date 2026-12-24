def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for the EktaJossGame.

    Prioritizes winning, then draws, then losing.

    Returns a tuple (row, col) representing the coordinates of an empty cell
    where 'X' can make a legal move.
    """

    def get_possible_moves(board):
        """Finds all possible moves for 'X'."""
        moves = []
        for r in range(7):
            for c in range(6):
                if board[r][c] == '':
                    # Check all 8 directions for possible captures
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if dr == 0 and dc == 0:
                                continue  # Skip the cell itself

                            # Check if the line is valid
                            valid_line = True
                            opponent_count = 0
                            for i in range(3):
                                nr, nc = r + i * dr, c + i * dc
                                if 0 <= nr < 7 and 0 <= nc < 6 and board[nr][nc] == 'Y':
                                    opponent_count += 1
                                else:
                                    valid_line = False
                                    break
                            
                            if valid_line and opponent_count >= 1:
                                moves.append((r, c))
                                break  # Only one move per cell
        return moves

    possible_moves = get_possible_moves(board)

    if possible_moves:
        # Simple heuristic: Choose the move that captures the most opponent tokens
        best_move = None
        max_captured = -1
        for move in possible_moves:
            r, c = move
            temp_board = [row[:] for row in board]  # Create a copy
            
            # Simulate the move
            temp_board[r][c] = 'X'
            
            captured_count = 0
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue

                    valid_line = True
                    opponent_count = 0
                    for i in range(3):
                        nr, nc = r + i * dr, c + i * dc
                        if 0 <= nr < 7 and 0 <= nc < 6 and temp_board[nr][nc] == 'Y':
                            opponent_count += 1
                        else:
                            valid_line = False
                            break
                            
                    if valid_line and opponent_count > 0:
                        captured_count += opponent_count
            
            if captured_count > max_captured:
                max_captured = captured_count
                best_move = move

        if best_move:
            return best_move
        else:
            # If no clear best move (should not happen given the problem description),
            # return a random available move.
            return possible_moves[0]
    else:
        # No legal moves, return arbitrary empty cell
        for r in range(7):
            for c in range(6):
                if board[r][c] == '':
                    return (r, c)
        return None  # Should never happen, but good to have a fallback
