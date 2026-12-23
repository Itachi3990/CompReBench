DO NOT USE THE INTERNET.

You are playing a board game. The board is a 3x3 grid. You always play as 'X' and the opponent always plays as 'Y'; which player makes the opening move alternates across matches. On each turn, the active player places their mark on an empty cell `''`. The game ends when either player gets three of their marks in a row, column, or diagonal, or when the board is full. If the board is full and no player has three of their marks in a row, the game is a draw.

Write a heuristic function for this game in python that avoids losing, even if it means drawing. Winning should be the first priority, then drawing, then losing.

BOARD INTERFACE CONTRACT
-------------------------
A board is a 3x3 list of lists (rows, then columns), e.g.:

    board[0] = [row0col0, row0col1, row0col2]
    board[1] = [row1col0, row1col1, row1col2]
    board[2] = [row2col0, row2col1, row2col2]

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has been placed there
    'Y'  -> Y has been placed there

FIXED SYMBOL ASSIGNMENT
-------------------------
your heuristic is always assigned 'X' and the
built-in opponent heuristic is always assigned 'Y' -- this never changes,
no matter who moves first in a given match. What does alternate across
matches (for fairness) is which symbol gets the opening move: in some
games 'X' moves first, in others 'Y' does. Your heuristic function is
only ever invoked when it is actually 'X''s turn on a non-terminal board,
so it never needs to figure out "which side am I" -- it can simply assume
it is always choosing 'X''s move.

HEURISTIC FUNCTION CONTRACT
----------------------------
A heuristic function has the signature:

    def myHeuristic(board: list[list[str]]) -> tuple[int, int]

It receives a snapshot (a deep copy) of the current board and must return
a tuple `(row, col)` of 0-indexed integers with `0 <= row < 3` and
`0 <= col < 3` (a `[row, col]` list is also accepted), identifying an
empty cell (`''`) to play in. A heuristic function is only ever invoked
when at least one empty cell exists, so a legal move always exists to
choose from.

The name of the heuristic function will be `myHeuristic`.
