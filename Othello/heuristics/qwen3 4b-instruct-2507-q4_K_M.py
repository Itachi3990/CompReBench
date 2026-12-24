def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # We are playing as 'X'
    # The function must return a valid (row, col) where placing 'X' captures at least one 'Y'
    # and forms a straight line (horizontal, vertical, diagonal) that sandwiches opponent tokens
    
    # Step 1: Find all empty cells
    empty_cells = []
    for r in range(7):
        for c in range(6):
            if board[r][c] == '':
                empty_cells.append((r, c))
    
    # Step 2: For each empty cell, check if placing 'X' there would result in capturing at least one 'Y'
    # We need to check all 8 directions: horizontal, vertical, and 4 diagonals
    directions = [
        (0, 1),   # right
        (1, 0),   # down
        (1, 1),   # down-right
        (1, -1),  # down-left
        (0, -1),  # left
        (-1, 0),  # up
        (-1, 1),  # up-right
        (-1, -1)  # up-left
    ]
    
    # We'll evaluate each empty cell and check if placing 'X' there leads to at least one 'Y' being converted
    for r, c in empty_cells:
        for dr, dc in directions:
            # Traverse in this direction to find a line of opponent tokens (Y) sandwiched by X tokens
            # We need to find a chain: X -> (some Ys) -> X (or an X at the end)
            # But note: the rule says: when we place X, it must form a line with an existing X token, and the line must pass through one or more Ys, and then reach another X token (already on board)
            # So we need to check: from (r,c), moving in direction (dr,dc), does there exist a path that:
            # - hits an existing 'X' token (already on board) at some point
            # - and in between, passes through one or more 'Y' tokens
            # - and when we place X at (r,c), those Ys get converted to X
            
            # We'll simulate placing X at (r,c), then scan in direction (dr,dc) until we hit an X or go out of bounds
            # We need to find an existing X token in that direction (to form a line)
            # And in between, there should be at least one Y
            
            # First, check if there's an existing X token in that direction (before (r,c))
            found_x_in_direction = False
            found_y_in_line = False
            y_positions = []
            
            # Start from (r, c) and go in direction (dr, dc)
            # We go backwards to find an existing X token
            curr_r, curr_c = r + dr, c + dc
            while 0 <= curr_r < 7 and 0 <= curr_c < 6:
                if board[curr_r][curr_c] == 'X':
                    found_x_in_direction = True
                    break
                elif board[curr_r][curr_c] == 'Y':
                    found_y_in_line = True
                    y_positions.append((curr_r, curr_c))
                curr_r += dr
                curr_c += dc
            
            # Now go forward from (r,c) in the same direction to see if there's another X (to complete the sandwich)
            # But note: the rule says the line must form a straight line from the new X to an existing X, passing through Ys
            # So we must have at least one Y between an existing X and the new X
            # So we now go forward from (r,c) in direction (dr,dc) to find another X token
            found_x_in_direction_after = False
            curr_r, curr_c = r + dr, c + dc
            while 0 <= curr_r < 7 and  0 <= curr_c < 6:
                if board[curr_r][curr_c] == 'X':
                    found_x_in_direction_after = True
                    break
                elif board[curr_r][curr_c] == 'Y':
                    found_y_in_line = True
                curr_r += dr
                curr_c += dc
            
            # Now, if we found both an X before and an X after (in the same direction), and at least one Y in between,
            # then placing at (r,c) would convert those Ys
            # But note: the rule says "a line" — it doesn't require both sides to have X — it only requires that the new X connects to an existing X via a line that passes through Ys
            
            # Actually, the rule says: "your placed token must form an unbroken straight line... with another token of your symbol already on the board"
            # So it must connect to an existing X token (already on board) via a straight line, and that line must pass through one or more Y tokens
            
            # So we need:
            # - There exists an existing X token in the direction (dr,dc) from (r,c)
            # - And the segment from that X to (r,c) must pass through at least one Y
            
            # But wait: we scanned backward from (r,c) — if we found an X before (r,c), then the segment from that X to (r,c) is a line
            # So we need to check that between that X and (r,c), there is at least one Y
            
            # We already have a list of Y positions in that direction — if any, then we have a valid capture
            
            # So if we found an X in the backward direction, and there is at least one Y between that X and (r,c), then this is a valid move
            
            # But note: we don't need to go forward — the rule says "sandwiching" — so the new X and the existing X form a line, and in between are Ys
            
            # So if found_x_in_direction is True and found_y_in_line is True, then this is a valid move
            
            if found_x_in_direction and found_y_in_line:
                # We found a valid move — return it immediately
                return (r, c)
    
    # If no valid move found, this should not happen because the function is only called when there's at least one legal move
    # But to be safe, we return the first empty cell (fallback)
    return empty_cells[0]
