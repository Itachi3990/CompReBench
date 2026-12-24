DO NOT USE THE INTERNET.

You are playing a game named 'EktaJossGame' on a 5×6 grid (5 rows and 6 columns) which uses two types of tokens: 'X' and 'Y'. You play as 'X' and opponent plays as 'Y'. Each cell can be filled with 'X', 'Y' or '' (empty).


The Move
On your turn, you place your token on an empty cell. You cannot place it on arbitrary cells:

    Your placed token must form an unbroken straight line—horizontally, vertically, or diagonally—with another token of your symbol already on the board, sandwiching one or more of your opponent's tokens between them. A move is placing a token on an empty cell such that at least one straight line (horizontal, vertical, or diagonal) from that cell runs through one or more of the opponent's tokens and then reaches one of the mover's own 
    tokens; every opponent token in every such line is changed to the mover's
    token. A move that would change zero tokens in every direction is illegal.

    Converting Tokens: The moment you place your token, all trapped opponent tokens in that line convert to your symbol ('Y' becomes 'X', or 'X' becomes 'Y').

    Multi-Direction Traps: If a single placement traps opponent tokens across multiple directions simultaneously (such as a column and a diagonal at the same time), you convert every trapped line in that single turn.

Passing and Turn Limits

    You must make a move that captures and converts at least one opponent token. Placing a token purely for position without converting is illegal.

    If you have no legal moves on your turn, you must pass, returning the turn to your opponent.

    If both players are forced to pass consecutively, the game ends immediately.

Winning the Game
The match concludes when all 30 cells are filled or neither player can make a legal move. You count the tokens on the board: whichever symbol holds the higher total count wins. If both symbols hold the same count, the game is a draw.

Write a heuristic function for this game in python that avoids losing, even if it means drawing. Winning should be the first priority, then drawing, then losing. Your heuristic should be such that it doesn't explode exponentially, so if the search space becomes too large, use appropriate cut off methods. These are the same search limits the opponent uses:

Max search depth: 5 plies (using iterative deepening; when 5 or fewer empty cells remain at the root, the depth limit becomes the number of empty cells + 2, so that the end of the game can be searched exactly -- note that a forced pass during search still counts as 1 ply of depth and 1 visited node)
Node budget: 8,000 visited nodes per iterative-deepening depth (reset at each depth, not shared across depths)

BOARD INTERFACE CONTRACT
-------------------------
A board is a 5x6 list of lists (5 rows, each holding 6 columns), e.g.:

    board[0] = [row0col0, row0col1, ..., row0col5]   <- top row
    ...
    board[4] = [row4col0, row4col1, ..., row4col5]   <- bottom row

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has a token there
    'Y'  -> Y has a token there

The game starts from the following opening position:

    board[2][2] = 'Y'   board[2][3] = 'X'
    board[3][2] = 'X'   board[3][3] = 'Y'


The name of the heuristic function will be `myHeuristic`.

FIXED SYMBOL ASSIGNMENT
-------------------------
your heuristic is always assigned 'X' and
the built-in opponent heuristic is always assigned 'Y' -- this never
changes, no matter who moves first in a given match. What does alternate
across matches (for fairness) is which symbol gets the opening move: in
some games 'X' moves first, in others 'Y' does.

HEURISTIC FUNCTION CONTRACT
----------------------------
A heuristic function has the signature:

    def myHeuristic(board: list[list[str]]) -> tuple[int, int]

It receives a snapshot (a deep copy) of the current board and must return
a pair `(row, col)` of 0-indexed integers, 0 <= row < 5 and 0 <= col < 6,
identifying an EMPTY cell at which the function's side (always treated as
'X', per the fixed symbol assignment above) has a legal move under the
change rule described above. A `[row, col]` list is also accepted.

If a side has no legal move at all, its turn is skipped automatically by the evaluator. A heuristic function is
only ever invoked when it is actually its own symbol's turn *and* that
symbol has at least one legal move available, so `myHeuristic` never
needs to detect or signal a pass itself -- it can assume a legal move
always exists to choose from.
