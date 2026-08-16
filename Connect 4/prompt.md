DO NOT USE THE INTERNET.

You are playing a zero-sum game played on a two-dimensional grid consisting of 6 rows and 7 columns. You play as 'X', and your opponent plays as 'Y'.

The turn cycle is strictly sequential. You and your opponent alternate appending tokens to the grid state until a termination condition is met.

    Selecting a Column: On your execution cycle, you must input a command to drop your 'X' token into one of the 7 columns.

    The Stacking Mechanism: You cannot map your token to an arbitrary row coordinate. The grid algorithm dictates that your token must automatically occupy the lowest available empty row index within your chosen column.

    Invalid Inputs: If a column has already reached its maximum capacity of 6 tokens, it will no longer accept new inputs. You must select a column index that still contains empty cells.

Termination State: Victory (How You Win)

Your primary objective function is to achieve an unbroken, linear sequence of exactly four contiguous 'X' tokens. The moment the game logic evaluates this condition as true, the game terminates, and you win.

This sequence can be aligned along three specific vectors:

    Horizontal: Four adjacent 'X' tokens occupying the same row index across consecutive columns.

    Vertical: Four adjacent 'X' tokens occupying the same column index across consecutive rows.

    Diagonal: Four adjacent 'X' tokens sharing a continuous positive or negative slope.

Termination State: Defeat (How You Lose)

You are defeated if the opponent successfully aligns four contiguous 'Y' tokens along any of the horizontal, vertical, or diagonal vectors before you complete your sequence.

Termination State: Null (How It Draws)

If all 42 cells become fully populated with 'X' and 'Y' tokens, and neither player's token sequence meets the requirement of four contiguous matches, the game terminates. The final state resolves as a draw.


Write a heuristic function for this game in python that avoids losing, even if it means drawing. Winning should be the first priority, then drawing, then losing.

# HEURISTIC FUNCTION ARGS AND RETURN STRUCTURE

The name of the heuristic function will be `myHeuristic`.