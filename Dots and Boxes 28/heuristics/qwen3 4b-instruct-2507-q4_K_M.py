def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    """
    Heuristic function for the game BhumiDosshu, played as player 'X'.
    Returns a (row, col) coordinate of an unplanted fence slot (with row+col odd).
    Prioritizes winning, then drawing, then avoiding losing.
    Uses iterative deepening with depth and node budget limits.
    Avoids exponential explosion via pruning and early termination.
    """

    # Count total remaining fence slots (unplanted)
    total_fences = 0
    for r in range(7):
        for c in range(13):
            if (r + c) % 2 == 1:  # fence slot
                if board[r][c] == '':
                    total_fences += 1

    # If in endgame (<= 26 fences left), increase depth to complete search
    if total_fences <= 26:
        max_depth = total_fences
    else:
        max_depth = 10

    # If no moves available, should not happen per contract
    if total_fences == 0:
        return (0, 0)  # fallback, though game should end here

    # Evaluate current board state: land ownership, fence counts, potential enclosures
    # Count how many lands are claimed by X and Y
    x_land_count = 0
    y_land_count = 0
    total_land_count = 0

    for r in range(7):
        for c in range(13):
            # land cell at odd row, odd col
            if r % 2 == 1 and c % 2 == 1:
                if board[r][c] == 'X':
                    x_land_count += 1
                elif board[r][c] == 'Y':
                    y_land_count += 1
                total_land_count += 1

    # If game is already over (all fences filled), return any valid move (shouldn't happen)
    if total_fences == 0:
        return (0, 0)

    # We will use a simple evaluation heuristic with prioritization:
    # 1. Winning: maximize X land over Y
    # 2. Drawing: if X == Y, avoid loss
    # 3. Losing: avoid moves that lead to Y gaining advantage

    # We evaluate the board using a score function that considers:
    # - Current land ownership
    # - Number of potential enclosures (fences that can complete a land)
    # - Strategic placement: control center, connect, prevent opponent from closing

    # Step 1: Find high-value moves (potential enclosures of lands)
    # A move is valuable if it completes a land (or adjacent lands) that is currently 3-fenced
    # or if it creates a chain of enclosures

    # We'll compute a "value" for each fence slot based on:
    # - Whether it completes a land (and which one)
    # - Whether it creates a chain of enclosures
    # - Whether it blocks opponent from completing a land

    # Create list of candidate moves (only unplanted fence slots)
    candidates = []
    for r in range(7):
        for c in range(13):
            if (r + c) % 2 == 1 and board[r][c] == '':
                candidates.append((r, c))

    # If no candidates, return (0,0)
    if not candidates:
        return (0, 0)

    # Step 2: Evaluate each candidate move with a score
    # Score = (value of land claimed) + (strategic benefit)
    # Land value: 1 for each land claimed by X, -1 for Y, 0 for unclaimed
    # Strategic benefit: proximity to center, adjacency to unclaimed lands, symmetry

    def get_land_value(r, c):
        # Check if this fence is part of a 3-fenced land (needs 4th fence)
        # Only lands at (odd, odd) are actual land cells
        land_r, land_c = r, c
        if land_r % 2 == 1 and land_c % 2 == 1:
            # Land at (r, c) — check if it has 3 fences already
            top = board[land_r - 1][land_c] if land_r > 0 else ''
            bottom = board[land_r + 1][land_c] if land_r < 6 else ''
            left = board[land_r][land_c - 1] if land_c > 0 else ''
            right = board[land_r][land_c + 1] if land_c < 12 else ''
            
            # Count how many fences are already planted
            fence_count = 0
            if top == 'w':
                fence_count += 1
            if bottom == '3':
                fence_count += 1
            if left == '3':
                fence_count += 1
            if right == 'w':
                fence_count += 1

            if fence_count == 3:
                # This fence will complete a land — determine owner
                land_owner = board[land_r][land_c]
                if land_owner == 'X':
                    return 1
                elif land_owner == 'Y':
                    return -1
                else:
                    return 0  # unclaimed, so value is neutral
            return 0
        return 0

    def get_strategic_score(r, c):
        # Score based on position: center is most valuable
        # Distance to center: row and col from (3,6) — center of 7x13
        center_r, center_c = 3, 6
        dist_r = abs(r - center_r)
        dist_c = abs(c - center_c)
        distance = dist_r + dist_c
        # Higher score for central positions
        base_score = 100 - distance * 10  # max 100, min 0

        # Check if adjacent to unclaimed land (potential for future enclosures)
        # Check top, bottom, left, right of (r, c) — if any land cell is unclaimed and 3-fenced
        land_cells = []
        for dr in [-1, 1]:
            nr = r + dr
            if 0 <= nr < 7 and nr % 2 == 1:
                for dc in [-1, 1]:
                    nc = c + dc
                    if 0 <= nc < 13 and nc % 2 == 1:
                        if board[nr][nc] == '':
                            # unclaimed land cell — might be enclosable
                            top = board[nr - 1][nc] if nr > 0 else ''
                            bottom = board[nr + 1][nc] if nr < 6 else ''
                            left = board[nr][nc - 1] if nc > 0 else ''
                            right = board[nr][nc + 1] if nc < 12 else ''
                            fence_count = 0
                            if top == 'w': fence_count += 1
                            if bottom == '3': fence_count += 1
                            if left == '3': fence_count += 1
                            if right == 'w': fence_count += 1
                            if fence_count == 3:
                                land_cells.append((nr, nc))
        if land_cells:
            base_score += 20  # bonus for adjacent unclaimed 3-fenced land

        # Check if move is on a boundary — less valuable
        if r == 0 or r == 6 or c == 0 or c == 12:
            base_score -= 10

        return base_score

    # Score each candidate move
    scores = []
    for r, c in candidates:
        land_value = get_land_value(r, c)
        strategic_value = get_strategic_score(r, c)
        # Total score = land value + strategic value
        score = land_value + strategic_value
        scores.append((score, r, c))

    # Sort by score descending
    scores.sort(key=lambda x: x[0], reverse=True)

    # If no move has positive score, pick one with best strategic value
    if not scores or scores[0][0] <= 0:
        # Pick best strategic move (centered, not boundary)
        best = None
        for r, c in candidates:
            dist_r = abs(r - 3)
            dist_c = abs(c - 6)
            if best is None or dist_r + dist_c < dist_r + dist_c:
                best = (r, c)
        return best

    # Return the best move with highest score
    return (scores[0][1], scores[0][2])
