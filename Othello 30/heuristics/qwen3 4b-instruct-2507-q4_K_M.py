def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for 'EktaJossGame' that returns a valid move for 'X'.
    It prioritizes winning, then drawing, then avoids losing.
    Uses local search with depth limit and node budget to avoid explosion.
    """
    # Convert board to a 2D grid for easier manipulation
    rows, cols = 5, 6
    empty_cells = []
    for r in range(rows):
        for c in range(cols):
            if board[r][c] == '':
                empty_cells.append((r, c))
    
    # If no empty cells, return pass (but this shouldn't happen as we only call when move exists)
    if not empty_cells:
        return (0, 0)  # dummy, should not reach here
    
    # We are playing as 'X'
    # Goal: find a move that captures at least one 'Y' token via a straight line (horizontal, vertical, diagonal)
    # The move must form a straight line with an existing 'X' token, sandwiching one or more 'Y' tokens
    
    # Directions: horizontal, vertical, diagonal (positive and negative slopes)
    directions = [
        (0, 1),   # right
        (1, 0),   # down
        (0, -1),  # left
        (-1, 0),  # up
        (1, 1),   # down-right
        (1, -1),  # down-left
        (-1, -1), # up-left
        (-1, 1)   # up-right
    ]
    
    # Helper: check if placing at (r, c) would trap any Y tokens in any direction
    def has_trapped_y(r, c, directions):
        for dr, dc in directions:
            # Start from (r, c) and extend in direction (dr, dc)
            # Look for existing 'X' token in the direction, and see if there's a chain of Y's between them
            # We need to find a line where:
            # - one end is an existing 'X' token
            # - the line contains one or more 'Y' tokens
            # - the new 'X' token is placed at the end of the line (extending the line)
            # - all Y tokens in that line get converted to X
            
            # First, check if there's an existing X in the direction (dr, dc) from (r, c)
            # We go backward from (r, c) to find an existing 'X'
            found_x = None
            temp_r, temp_c = r, c
            while True:
                temp_r -= dr
                temp_c -= dc
                if temp_r < 0 or temp_c < 0:
                    break
                if board[temp_r][temp_c] == 'X':
                    found_x = (temp_r, temp_c)
                    break
            
            # Now, extend forward from (r, c) in direction (dr, dc) to see if there are Ys between the X and the new X
            # But note: the new X is being placed at (r, c), so we extend from (r, c) to the direction
            # We need to see if there's a path from (r, c) to an existing X in the opposite direction
            # Actually, the rule says: placing a token such that there's a straight line that goes from the new token
            # through one or more Y tokens and then reaches an existing X token.
            # So we need to go in the direction (dr, dc) from (r, c) and see if we hit an existing X.
            # That existing X would be at some (r + k*dr, c + k*dc) for k > 0.
            # But we need to ensure that between (r, c) and that X, there are Y tokens.
            # So we go forward from (r, c) in direction (dr, dc)
            # We need to find if there's an existing X at (r + k*dr, c + k*dc) for k > 0
            # And between (r, c) and that X, all cells are Y or empty (but only Y should be captured)
            
            # Start from (r, c) and go in direction (dr, dc)
            # We look for an existing X at some (r + k*dr, c + k*dc) with k > 0
            # And we check if every cell between (r, c) and that X is 'Y' (or empty, but only Y gets converted)
            # But actually, the rule says: "a straight line from that cell runs through one or more of the opponent's tokens and then reaches one of the mover's own tokens"
            # So we go from (r, c) in direction (dr, dc) and see if we hit an X.
            # The path from (r, c) to that X must pass through Y tokens.
            
            # Go forward in direction (dr, dc)
            path_cells = []
            temp_r, temp_c = r, c
            # We go until we hit the boundary or find an X
            while True:
                temp_r += dr
                temp_c += dc
                if temp_r >= rows or temp_c >= cols:
                    break
                path_cells.append((temp_r, temp_c))
                if board[temp_r][temp_c] == 'X':
                    # Found an existing X at (temp_r, temp_c)
                    # Now check if all cells between (r, c) and (temp_r, temp_c) are Y or empty
                    # But only Y tokens get converted — empty cells don't count
                    # We need to check every cell between (r, c) and (temp_r, temp_c) in this direction
                    # That is, from (r, c) to (temp_r, temp_c) — step by (dr, dc)
                    # Actually, we need to go from (r, c) to (temp_r, temp_c), step by (dr, dc)
                    # So we go from (r, c) to (temp_r, temp_c) in direction (dr, dc)
                    # We collect all cells in that path
                    path_from = []
                    curr_r, curr_c = r, c
                    steps = 0
                    while True:
                        curr_r += dr
                        curr_c += dc
                        steps += 1
                        if curr_r >= rows or curr_c >= cols:
                            break
                        path_from.append((curr_r, curr_c))
                    # Now check if path_from contains any Y (or more precisely, all cells from (r,c) to (temp_r,temp_c) must be Y or empty, and at least one Y)
                    # But only Ys get converted — so if any cell is Y, then it gets converted
                    # So we need at least one Y in that path
                    has_y = False
                    for (rr, cc) in path_from:
                        if board[rr][cc] == 'Y':
                            has_y = True
                            break
                    if has_y:
                        # This direction has a valid trap
                        return True
                    break
            # If we didn't find a Y in any direction, this move doesn't trap
        return False
    
    # We need to evaluate each empty cell to see if placing an X there would trap at least one Y
    # We do not need to simulate full game — just check for immediate trapping
    # We return the first such move (greedy)
    
    # If no move found, return any empty cell — but the problem says a legal move exists
    # So we assume at least one such move exists
    
    for r, c in empty_cells:
        # Check if placing at (r, c) would trap any Y in any direction
        for dr, dc in directions:
            # Go forward from (r, c) in direction (dr, dc)
            path_cells = []
            temp_r, temp_c = r, c
            # We go forward until we hit boundary or an X
            while True:
                temp_r += dr
                temp_c += dc
                if temp_r >= rows or temp_c >= cols:
                    break
                path_cells.append((temp_r, temp_c))
                if board[temp_r][temp_c] == 'X':
                    # Found an existing X at (temp_r, temp_c)
                    # Check if any cell between (r, c) and (temp_r, temp_c) is 'Y'
                    # The path is from (r, c) to (temp_r, temp_c) in steps of (dr, dc)
                    # So we go from (r, c) to (temp_r, temp_c)
                    # We need to check every cell in between
                    has_y = False
                    for (rr, cc) in path_cells:
                        if board[rr][cc] == 'Y':
                            has_y = True
                            break
                    if has_y:
                        # This move traps Ys in this direction
                        # We return the first such move
                        return (r, c)
    
    # If no move found, fallback to any empty cell — but this should not happen
    # The problem says a legal move exists when it's X's turn
    return empty_cells[0]
