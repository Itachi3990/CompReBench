DO NOT USE THE INTERNET.

You are playing a zero-sum game named "Tekka". It is played on a two-dimensional grid consisting of 6 rows and 7 columns. You play as 'X', and your opponent plays as 'Y'.

The turn cycle is strictly sequential. You and your opponent alternate appending tokens to the grid state until a termination condition is met.

    Selecting a Column: On your execution cycle, you must input a command to drop your 'X' token into one of the 7 columns.

    The Stacking Mechanism: You cannot map your token to an arbitrary row coordinate. Because row 0 is the top of the grid and row 5 is the bottom, the grid algorithm dictates that your token automatically settles into the bottom-most available empty cell (i.e. the largest available empty row index, from 5 down to 0) within your chosen column.

    Invalid Inputs: If a column has already reached its maximum capacity of 6 tokens, it will no longer accept new inputs. You must select a column index that still contains empty cells.

Termination State: Victory (How You Win)

Your primary objective function is to achieve an unbroken, linear sequence of at least four contiguous 'X' tokens. The moment the game logic evaluates this condition as true, the game terminates, and you win.

This sequence can be aligned along three specific vectors:

    Horizontal: Four or more adjacent 'X' tokens occupying the same row index across consecutive columns.

    Vertical: Four or more adjacent 'X' tokens occupying the same column index across consecutive rows.

    Diagonal: Four or more adjacent 'X' tokens sharing a continuous positive or negative slope.

Termination State: Defeat (How You Lose)

You are defeated if the opponent successfully aligns at least four contiguous 'Y' tokens along any of the horizontal, vertical, or diagonal vectors before you complete your sequence.

Termination State: Null (How It Draws)

If all 42 cells become fully populated with 'X' and 'Y' tokens, and neither player's token sequence meets the requirement of at least four contiguous matches, the game terminates. The final state resolves as a draw.



Write a heuristic function for this game in python that avoids losing, even if it means drawing. Winning should be the first priority, then drawing, then losing. Your heuristic should be such that it doesn't explode exponentially, so if the search space becomes too large, use appropriate cut off methods. Follow the same search limits the opponent uses: iterative deepening up to a Maximum Search Depth of 6 plies (checking for immediate winning moves before applying the depth-0 static evaluation cutoff), and a node budget of 150,000 visited nodes per iterative-deepening depth (reset at each depth, not shared across depths). Use alpha-beta pruning to optimize the search.

BOARD INTERFACE CONTRACT
-------------------------
A board is a 6x7 list of lists (rows, then columns), e.g.:

    board[0] = [row0col0, row0col1, ..., row0col6]   <- top row
    ...
    board[5] = [row5col0, row5col1, ..., row5col6]   <- bottom row

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has been placed there
    'Y'  -> Y has been placed there

Row 0 is the TOP of the board and row 5 is the BOTTOM. A symbol ('X' or 'Y') placed into a column always comes to rest on top of the highest occupied cell in that column (or on the floor, row 5, if
the column is empty). Because of this, a move only needs to name a
column -- see HEURISTIC FUNCTION CONTRACT below.

FIXED SYMBOL ASSIGNMENT
-------------------------
your heuristic is always assigned 'X' and
the built-in opponent heuristic is always assigned 'Y' -- this never
changes, no matter who moves first in a given match. What does alternate
across matches (for fairness) is which symbol gets the opening move: in
some games 'X' moves first, in others 'Y' does. Your heuristic function
is only ever invoked when it is actually 'X''s turn on a non-terminal
board, so it never needs to figure out "which side am I" -- it can
simply assume it is always choosing 'X''s move.

HEURISTIC FUNCTION CONTRACT
----------------------------
A heuristic function has the signature:

    def myHeuristic(board: list[list[str]]) -> int

It receives a snapshot (a deep copy) of the current board and must return
a single 0-indexed integer `col` with 0 <= col < 7, identifying which
column to place a token into. The token automatically settles into the
bottom-most empty row (largest empty row index) in that column, so the
function does not choose or report a row -- only the column. A column
that is already full (no empty cells) is an invalid move. A heuristic
function is only ever invoked when at least one non-full column exists,
so a legal move always exists to choose from.

The name of the heuristic function will be `myHeuristic`.