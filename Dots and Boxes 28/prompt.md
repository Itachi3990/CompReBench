DO NOT USE THE INTERNET.

You are playing a game named 'BhumiDosshu'. It is played on a grid of 7 rows and 13 columns. This is a game between player 'X' and 'Y' where you plant fences to claim pieces of land. The land pieces are unit squares bounded by four pillars at their corners and four fence slots along their sides. The player who claims the most land wins. The game is played in turns. On each move, the active player plants one horizontal ('w') or vertical ('3') fence in an empty fence slot between two adjacent pillars (pillars are represented by 'l'). Completing an available square is not mandatory -- a player may plant a fence in any empty fence slot. When a player plants a fence that completes the fourth side of one or two adjacent square pieces of land, that player becomes the owner of every land square enclosed by that fence, places their mark ('X' or 'Y') in each enclosed land's center cell, and gets one immediate extra move to plant another fence before play passes to the opponent (enclosing two lands with a single fence claims both lands and grants one extra move, not two; extra moves can be chained as long as each subsequent fence also encloses at least one land). Each land is claimed by whoever plants the fourth fence enclosing it. The game ends when all 45 fence slots have been filled (no more land is available to claim). At the end of the game, if player 'X' has claimed more land than player 'Y', then 'X' wins; if player 'Y' has claimed more land than player 'X', then 'Y' wins; if both players have claimed the same amount of land (9 each), the game is a draw.

You play as player 'X'. 

Write a heuristic function for this game in python that avoids losing, even if it means drawing. Winning should be the first priority, then drawing, then losing. Your heuristic should be such that it doesn't explode exponentially, so if the search space becomes too large, use appropriate cut off methods.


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
    r even, c odd   -> a HORIZONTAL fence slot ([h]) : '' (unplanted) or 'w' (planted)
    r odd,  c even  -> a VERTICAL   fence slot ([v]) : '' (unplanted) or '3' (planted)
    r odd,  c odd   -> a land        ((L))           : '' (unclaimed), 'X' or 'Y' (owner)

So the land whose centre is board[r][c] (r, c odd) is bounded by the four
fence slots board[r-1][c] (top), board[r+1][c] (bottom), board[r][c-1]
(left) and board[r][c+1] (right). The game starts with every fence slot
and every land empty ('').

A move is planting one unplanted fence, identified by the (row, col) of its
fence slot in this grid -- i.e. a cell with (row + col) odd that currently
holds ''.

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
a pair `(row, col)` of 0-indexed integers, 0 <= row < 7 and 0 <= col < 13,
with (row + col) odd, identifying an UNPLANTED fence slot (a cell holding '')
-- the fence its side (always treated as 'X', per the fixed symbol
assignment above) wants to plant. A `[row, col]` list is also accepted.

Because enclosing a land grants another move, the harness simply calls
`myHeuristic` again (with the updated board) every time it is still 'X's
turn after a land was enclosed; the function never needs to track turns
itself. A heuristic function is only ever invoked when at least one
unplanted fence exists, so a legal move always exists to choose from.

The name of the heuristic function will be `myHeuristic`.

Follow these search limits (the same search limits the opponent uses):

MAX_SEARCH_DEPTH = 10        # iterative-deepening depth limit
NODE_BUDGET = 50_000         # visited nodes per iterative-deepening depth (reset each depth; an incomplete over-budget iteration is discarded)
ENDGAME_EXACT_FENCES = 26    # once 26 or fewer fences remain unplanted at the root, raise the depth limit to the number of remaining unplanted fences so the rest of the game is searched to completion

Note on how the opponent counts depth:
- Forced non-branching enclosures (planting the 4th fence of a 3-fenced land whose completion does not create a new 3-fenced adjacent land) cost 0 depth (depth is not decremented).
- Whenever any 3-fenced land is available on the board, branching between continuing to enclose or conceding remaining linked lands is resolved past `depth <= 0` (quiescence) so the search never cuts off mid-enclosure.
- Non-root positions where every remaining unclaimed land already has 2 planted fences are evaluated analytically in closed form.