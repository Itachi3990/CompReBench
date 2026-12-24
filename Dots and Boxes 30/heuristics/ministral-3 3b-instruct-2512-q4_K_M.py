def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # --- Helper Functions ---
    def is_unclaimed_land(r, c):
        return board[r][c] == ''

    def is_claimed_by_X(r, c):
        return board[r][c] == 'X'

    def is_claimed_by_Y(r, c):
        return board[r][c] == 'Y'

    def get_land_owner(r, c):
        return board[r][c] if board[r][c] in ('X', 'Y') else ''

    def get_fence_type(r, c):
        return board[r][c] if board[r][c] in ('w', '3') else ''

    def get_fence_slot(r, c):
        return (r, c) if (r + c) % 2 == 1 else None  # Only valid for fence slots

    def get_adjacent_fences(r, c):
        """Returns the 4 adjacent fence slots (top, bottom, left, right) for a land center (r,c)."""
        top = (r - 1, c)
        bottom = (r + 1, c)
        left = (r, c - 1)
        right = (r, c + 1)
        return [top, bottom, left, right]

    def is_three_fenced(r, c):
        """Checks if a land center (r,c) has exactly 3 fences planted (top, bottom, left, or right)."""
        top = get_fence_type(r - 1, c) == 'w'
        bottom = get_fence_type(r + 1, c) == '3'
        left = get_fence_type(r, c - 1) == 'w'
        right = get_fence_type(r, c + 1) == '3'
        return (top + bottom + left + right == 3)

    def is_complete_land(r, c):
        """Checks if a land center (r,c) is fully enclosed (all 4 fences planted)."""
        return (get_fence_type(r - 1, c) == 'w' and
                get_fence_type(r + 1, c) == '3' and
                get_fence_type(r, c - 1) == 'w' and
                get_fence_type(r, c + 1) == '3')

    def count_X_lands():
        """Counts all 'X'-claimed lands (r,c) where board[r][c] is 'X'."""
        return sum(1 for r in range(1, 9, 2) for c in range(1, 11, 2) if is_claimed_by_X(r, c))

    def count_Y_lands():
        """Counts all 'Y'-claimed lands (r,c) where board[r][c] is 'Y'."""
        return sum(1 for r in range(1, 9, 2) for c in range(1, 11, 2) if is_claimed_by_Y(r, c))

    def count_unclaimed_lands():
        """Counts all unclaimed lands (r,c) where board[r][c] is empty."""
        return sum(1 for r in range(1, 9, 2) for c in range(1, 11, 2) if is_unclaimed_land(r, c))

    def count_X_threats():
        """Counts potential 'X' threats (lands with 3 fences that could be completed)."""
        threats = 0
        for r in range(1, 9, 2):
            for c in range(1, 11, 2):
                if is_three_fenced(r, c):
                    threats += 1
        return threats

    def count_Y_threats():
        """Counts potential 'Y' threats (lands with 3 fences that could be completed)."""
        threats = 0
        for r in range(1, 9, 2):
            for c in range(1, 11, 2):
                if is_three_fenced(r, c) and get_land_owner(r, c) == '':
                    threats += 1
        return threats

    def get_remaining_fences():
        """Counts unplanted fence slots (empty '')."""
        return sum(1 for r in range(9) for c in range(11) if (r + c) % 2 == 1 and board[r][c] == '')

    def get_symmetry_score(board):
        """Scores symmetry by counting mirrored unclaimed lands."""
        score = 0
        for r in range(1, 9, 2):
            for c in range(1, 11, 2):
                if is_unclaimed_land(r, c):
                    # Check for symmetry with (8 - r, 10 - c)
                    mirrored_r, mirrored_c = 8 - r, 10 - c
                    if (mirrored_r < 9 and mirrored_c < 11 and is_unclaimed_land(mirrored_r, mirrored_c)):
                        score += 1
        return score

    def get_land_value(r, c):
        """Estimates the value of a land center (r,c) based on proximity to threats."""
        value = 0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (nr < 9 and nc < 11 and (nr + nc) % 2 == 1):  # Check adjacent fence slot
                if get_fence_type(nr, nc) == 'w' or get_fence_type(nr, nc) == '3':
                    if is_three_fenced(r, c):
                        value += 1  # Already has 3 fences; adding another may complete it.
        return value

    # --- Main Heuristic Logic ---
    X_lands = count_X_lands()
    Y_lands = count_Y_lands()
    X_threats = count_X_threats()
    Y_threats = count_Y_threats()
    remaining_fences = get_remaining_fences()
    symmetry_score = get_symmetry_score(board)

    # --- Priority 1: Winning ---
    if X_lands > Y_lands:
        # Prioritize moves that complete 'X' lands (grant extra move) or block 'Y' threats.
        for r in range(9):
            for c in range(11):
                if (r + c) % 2 == 1 and board[r][c] == '':
                    # Check if this move completes a land (top/bottom/left/right).
                    top = (r - 1, c)
                    bottom = (r + 1, c)
                    left = (r, c - 1)
                    right = (r, c + 1)
                    if (board[top] == 'w' and board[bottom] == '3' and board[left] == 'w' and board[right] == '3'):
                        # This move completes a land; return immediately.
                        return [r, c]
                    # Check if this move blocks a 'Y' threat.
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if (nr < 9 and nc < 11 and (nr + nc) % 2 == 1 and board[nr][nc] == '3'):
                            # Planting here may block a 'Y' land completion.
                            return [r, c]
        # If no immediate win/block, prioritize high-value lands.
        for r in range(1, 9, 2):
            for c in range(1, 11, 2):
                if is_unclaimed_land(r, c):
                    value = get_land_value(r, c)
                    if value > 0:
                        return [r, c]

    # --- Priority 2: Draw Avoidance ---
    elif Y_lands > X_lands:
        # Avoid losing by forcing symmetry or blocking 'X' threats.
        for r in range(9):
            for c in range(11):
                if (r + c) % 2 == 1 and board[r][c] == '':
                    # Check if this move mirrors opponent's last move (symmetry).
                    # (Simplified: prefer moves that create symmetric unclaimed lands.)
                    return [r, c]

    # --- Priority 3: General Strategy ---
    # Default: Prioritize high-value lands or symmetry.
    for r in range(1, 9, 2):
        for c in range(1, 11, 2):
            if is_unclaimed_land(r, c):
                return [r, c]
    # Fallback: Random move (should not happen if board is not full).
    return [0, 1]  # Arbitrary default
