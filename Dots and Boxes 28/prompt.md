DO NOT USE THE INTERNET.

You are playing a game named 'BhumiDosshu'. it is played on a grid of 7 rows and 13 columns. This is a game between player 'X' and 'Y' where you plant your fences to claim pieces of land. The land pieces are square, bounded by four pillars and  The player who claims the most land wins. The game is played in turns. In each turn, the player can plant a horizontal ('w') or vertical ('3') fence. A fence must be planted between two pillars. The pillar are represented by 'l'. When a player places a fence that completes a square with a gap in the center, that player becomes the owner of that square piece of land, places their mark ('X' or 'Y') in the empty cell that signifies the land, and gets another turn to play before the opponent, and this can be chained. The land is claimed by whoever places the last fence to enclose it.  The game ends when no more land is available to claim. If, at the end of the game, player 'X' has claimed more land than player 'Y', then 'X' wins. Otherwise, 'Y' wins.

You play as player 'X'. 

Write a heuristic function for this game in python that avoids losing, even if it means drawing. Winning should be the first priority, then drawing, then losing. Your heuristic should be such that it doesn't explode exponentially, so if the search space becomes too large, use appropriate cut off methods. These are the same search limits the opponent uses:


BOARD INTERFACE CONTRACT
-------------------------
A board is a 7x13 list of lists (rows, then columns) in which
pillars, fences and landowner's character each occupy their own cell:

         col: 0   1   2   3   4   5   6   7   8   9  10  11  12
    row 0:    l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l
    row 1:   [v] (L) [v] (L) [v] (L) [v] (L) [v] (L) [v] (L) [v]
    row 2:    l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l
    ...
    row 6:    l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l

i.e. for a cell board[r][c]:

    r even, c even  -> a pillar          : always 'l'
    r even, c odd   -> a HORIZONTAL fence slot ([h]) : '' (undrawn) or 'w' (drawn)
    r odd,  c even  -> a VERTICAL   fence slot ([v]) : '' (undrawn) or '3' (drawn)
    r odd,  c odd   -> a land        ((L))           : '' (unclaimed), 'X' or 'Y' (owner)

So the land whose centre is board[r][c] (r, c odd) is bounded by the four
fence slots board[r-1][c] (top), board[r+1][c] (bottom), board[r][c-1]
(left) and board[r][c+1] (right). The game starts with every fence slot
and every land empty ('').

A move is drawing one undrawn fence, identified by the (row, col) of its
fence slot in this grid -- i.e. a cell with (row + col) odd that currently
holds ''.

HEURISTIC FUNCTION CONTRACT
----------------------------
A heuristic function has the signature:

    def myHeuristic(board: list[list[str]]) -> tuple[int, int]

It receives a snapshot (a deep copy) of the current board and must return
a pair `(row, col)` of 0-indexed integers, 0 <= row < 7 and 0 <= col < 13,
with (row + col) odd, identifying an UNDRAWN fence slot (a cell holding '')
-- the fence its side (always treated as 'X', per the fixed symbol
assignment above) wants to draw. A `[row, col]` list is also accepted.

Because enclosing a land grants another move, the harness simply calls
`myHeuristic` again (with the updated board) every time it is still 'X's
turn after a land was enclosed; the function never needs to track turns
itself. A heuristic function is only ever invoked when at least one
undrawn fence exists, so a legal move always exists to choose from.

Follow this limit:

MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000         # per iterative-deepening depth
Once this many fences (or fewer) remain unplanted, the depth limit is raised
to the number of remaining fences so the rest of the game is searched exactly
ENDGAME_EXACT_fences = 26