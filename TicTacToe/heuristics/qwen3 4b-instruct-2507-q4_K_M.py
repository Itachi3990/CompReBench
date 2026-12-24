def myHeuristic(board: list[list[str]]) -> tuple[int, int]:
    # Check if X can win in the next move
    for i in range(3):
        # Row i
        if (board[i][0] == 'X' and board[i][1] == 'X' and board[i][2] == '') or \
           (board[i][0] == 'X' and board[i][1] == '' and board[i][2] == 'X') or \
           (board[i][0] == '' and board[i][1] == 'X' and board[i][2] == 'X'):
            return (i, 2) if board[i][2] == '' else (i, 1) if board[i][1] == '' else (i, 0)
        
        # Column j
        for j in range(3):
            if (board[0][j] == 'X' and board[1][j] == 'X' and board[2][j] == '') or \
               (board[0][j] == 'X' and board[1][j] == '' and board[2][j] == 'X') or \
               (board[0][j] == '' and board[1][j] == 'X' and board[2][j] == 'X'):
                return (2, j) if board[2][j] == '' else (1, j) if board[1][j] == '' else (0, j)
    
    # Main diagonal
    if (board[0][0] == 'X' and board[1][1] == 'X' and board[2][2] == '') or \
       (board[0][0] == 'X' and board[1][1] == '' and board[2][2] == 'X') or \
       (board[0][0] == '' and board[1][1] == 'X' and board[2][2] == 'X'):
        return (2, 2) if board[2][2] == '' else (1, 1) if board[1][1] == '' else (0, 0)
    
    # Anti-diagonal
    if (board[0][2] == 'X' and board[1][1] == 'X' and board[2][0] == '') or \
       (board[0][2] == 'X' and board[1][1] == '' and board[2][0] == 'X') or \
       (board[0][2] == '' and board[1][1] == 'X' and board[2][0] == 'X'):
        return (2, 0) if board[2][0] == '' else (1, 1) if board[1][1] == '' else (0, 2)
    
    # Check if Y can win in the next move — if so, block it
    for i in range(3):
        # Row i
        count_y = 0
        for j in range(3):
            if board[i][j] == 'Y':
                count_y += 1
        if count_y == 2:
            for j in range(3):
                if board[i][j] == '':
                    return (i, j)
        
        # Column j
        for j in range(3):
            count_y = 0
            for k in range(3):
                if board[k][j] == 'Y':
                    count_y += 1
            if count_y == 2:
                for k in range(3):
                    if board[k][j] == '':
                        return (k, j)
    
    # Main diagonal
    count_y = 0
    for i in range(3):
        if board[i][i] == 'Y':
            count_y += 1
    if count_y == 2:
        for i in range(3):
            if board[i][i] == '':
                return (i, i)
    
    # Anti-diagonal
    count_y = 0
    for i in range(3):
        if board[i][2-i] == 'Y':
            count_y += 1
    if count_y == 2:
        for i in range(3):
            if board[i][2-i] == '':
                return (i, 2-i)
    
    # Safe move: center, corners, edges
    if board[1][1] == '':
        return (1, 1)
    
    corners = [(0,0), (0,2), (2,0), (2,2)]
    for r, c in corners:
        if board[r][c] == '':
            return (r, c)
    
    edges = [(0,1), (1,0), (1,2), (2,1)]
    for r, c in edges:
        if board[r][c] == '':
            return (r, c)
    
    return (0, 0)
