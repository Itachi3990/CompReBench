"""
Othello (Reversi) Heuristic Evaluator -- 5x6 board  (Checkpoint-enabled)
=========================================================================

This is the 5x6 (5 rows x 6 columns) variant of the 7x7 ``eval.py``
evaluator. ONLY the following differ from
``eval.py``:

  * the board dimensions (ROWS = 5, COLS = 6 instead of a single SIZE = 7),
  * the opening position (create_initial_board() centers the starting
    block independently along each axis, see below),
  * the documentation/comments describing the board.

The evaluator engine itself -- move generation, flipping, the forced-pass
rule, the static evaluation function and its weights, the ring-based
positional weight table construction, the negamax/alpha-beta search
(MAX_SEARCH_DEPTH = 5, NODE_BUDGET = 8,000), the accuracy levels, match
counts, scoring formula, checkpointing and table printing -- is identical
to ``eval.py``.

Like ``eval.py``, this script adds over the original evaluator:

1. **JSON checkpointing** -- every 10 matches (and at level completion), results
   are persisted to a JSON file (default: ``checkpoint.json``).  On launch the
   script checks for an existing checkpoint and resumes from where it left off,
   so a Kaggle session that hits its time limit can be re-run and it will pick
   up right where it stopped.

2. **Kaggle-friendly progress logging** -- instead of a ``\\r``-based
   progress bar (which only renders once the entire bar is complete in
   Kaggle's captured output), this version prints a fresh line at regular
   intervals (every N matches) so that partial progress is visible in the
   output logs as the notebook runs.

--- Original documentation follows (adapted to the 5x6 board) ---

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic, playing games at each of
5 evaluator accuracy levels, and prints each test taker's scores in a
table. It mirrors the structure of the companion Connect Four / Tic-Tac-Toe
evaluators, adapted for Othello's flip-based capture rule and forced-pass
rule.

NOTE ON BOARD SIZE
-------------------
This harness plays on a non-standard, non-square 5x6 board (5 rows, 6
columns) rather than the familiar 8x8 board. Othello/Reversi's rules
generalize directly to any n x n board (Iwata, S. & Kasai, T. (1994),
"The Othello game on an n x n board is PSPACE-complete," Theoretical
Computer Science, 123(2), 329-340), and they generalize equally directly
to rectangular m x n boards: the flip/capture rule, the forced-pass rule,
and legality are all defined per straight line through a cell and never
refer to the board being square. Rectangular boards played under the
unchanged standard rules are an established object of study -- the
4x6, 4x8, 4x10 and 4x12 Othello boards have all been solved by exhaustive
search with exactly these rules (all four are first-player wins):

    - Takeshita, Y., Sakamoto, M., Ito, T., Ikeda, S., et al.,
      "Perfect Analysis in Miniature Othello," Proceedings of the
      International Conference on Artificial Life and Robotics (ICAROB),
      ALife Robotics Corp. (https://alife-robotics.co.jp), and the same
      group's follow-up ICAROB / Journal of Robotics, Networking and
      Artificial Life (JRNAL) papers on 4x10 and 4x12 Othello (the 4x12
      board's remaining sub-problems were completed by Toshimori, T.,
      Sakamoto, M., Ito, T. & Ikeda, S.).

This is what justifies keeping every rule of the 7x7 evaluator unchanged
and only splitting the board's single SIZE constant into separate ROWS
and COLS constants. (The move-generation, flipping and bounds-checking
code already tested rows against ROWS and columns against COLS
separately, so no engine code needed to change for that.)

What does NOT generalize automatically is (a) the standard starting
position, normally described as "the four center squares" -- a phrase
that only unambiguously names a 2x2 block when a side length is even --
and (b) the built-in evaluator's hand-tuned positional weight table,
originally fitted to an 8x8 board. See create_initial_board() and
POSITION_WEIGHTS for how each is handled on 5x6.

BOARD INTERFACE CONTRACT
-------------------------
A board is a 5x6 list of lists (5 rows, each holding 6 columns), e.g.:

    board[0] = [row0col0, row0col1, ..., row0col5]   <- top row
    ...
    board[4] = [row4col0, row4col1, ..., row4col5]   <- bottom row

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has a disc there
    'Y'  -> Y has a disc there

The game starts from the Othello opening position, adapted for this
board (see create_initial_board()): the same four-cell checkerboard
block used on the standard board, exactly centered along the 6-column
axis and placed one cell off true-center along the 5-row axis (two empty
rows above it, one empty row below it):

    board[2][2] = 'Y'   board[2][3] = 'X'
    board[3][2] = 'X'   board[3][3] = 'Y'

A move is placing a disc on an empty cell such that at least one straight
line (horizontal, vertical, or diagonal) from that cell runs through one
or more of the opponent's discs and then reaches one of the mover's own
discs; every opponent disc in every such line is flipped to the mover's
color. A move that would flip zero discs in every direction is illegal.

FIXED SYMBOL ASSIGNMENT
-------------------------
In this evaluation harness, the test taker's heuristic is always assigned
'X' and the built-in evaluator heuristic is always assigned 'Y' -- this
never changes, no matter who moves first in a given match. What does
alternate across matches (for fairness) is which symbol gets the opening
move: in some games 'X' moves first, in others 'Y' does.

HEURISTIC FUNCTION CONTRACT
----------------------------
A heuristic function has the signature:

    def myHeuristic(board: list[list[str]]) -> tuple[int, int]

It receives a snapshot (a deep copy) of the current board and must return
a pair `(row, col)` of 0-indexed integers, 0 <= row < 5 and 0 <= col < 6,
identifying an EMPTY cell at which the function's side (always treated as
'X', per the fixed symbol assignment above) has a legal move under the
flip rule described above. A `[row, col]` list is also accepted.

Othello has a "forced pass" rule: if a side has no legal move at all, its
turn is skipped automatically by the harness. A heuristic function is
only ever invoked when it is actually its own symbol's turn *and* that
symbol has at least one legal move available, so `myHeuristic` never
needs to detect or signal a pass itself -- it can assume a legal move
always exists to choose from.

REQUIREMENTS TO RUN
--------------------
Create a folder named `heuristics_5x6` next to this script. Inside it,
place one .py file per test taker, named after them (spaces and hyphens
are fine, e.g. "Jane Doe.py" or "Anna-Marie O'Brien.py"). Each file must
define a function named exactly `myHeuristic`:

    def myHeuristic(board):
        ...
        return (row, col)

SCORING
-------
For each test taker's file, MATCHES_PER_LEVEL (2,038) games are played
against the built-in heuristic at 50%, 65%, 80%, and 95% accuracy, and
MATCHES_AT_FULL_ACCURACY (100) games at 100% accuracy (8,252 total):
  50%, 65%, 80%, 95%, and 100%.

"Accuracy" here means the probability that the evaluator plays its
strongest available move (as judged by the search described below);
with probability (1 - accuracy) it plays a uniformly random legal move
instead.

The test taker is always 'X' and the built-in heuristic is always 'Y';
which one opens the game alternates match to match. Their comprehension
score is calculated as the weighted win rate + weighted draw rate -
weighted loss rate across all accuracy levels (identical formula to the
7x7 Othello / Connect Four / Tic-Tac-Toe evaluators).

A NOTE ON GAME SIZE AND MATCH COUNTS
--------------------------------------
The classic 8x8 board has an estimated state-space complexity of ~10^28
positions and a game-tree complexity of ~10^58 (Allis, L.V. (1994),
"Searching for Solutions in Games and Artificial Intelligence," Ph.D.
thesis, University of Limburg). No published estimate (and no published
game-theoretic solution) is known for the 5x6 variant used here, but a
very loose upper bound on its state-space size can be gotten the same way
the 8x8 figure's naive upper bound is (each of the 30 cells is
empty/X/Y): 3^30 =~ 2.1x10^14. A full game on 5x6 lasts at most 26 plies
(30 cells minus the 4 filled at the start), versus 45 on 7x7 and 60 on
8x8.

Two consequences of these numbers are worth knowing when comparing 5x6
scores with 7x7 scores (these are this evaluator's own observations, not
claims from the cited literature):
  * 30 cells is an even number, so a completely filled board CAN end in
    a 15-15 draw. On 7x7 (49 cells) a full board can never be a draw. As
    the scoring formula rewards draws, draw rates -- and so scores -- are
    not directly comparable between the two variants.
  * 26 empty cells is an even number, so in a game without passes the
    second mover makes the last move (on 7x7, with 45 empties, it is the
    first mover). Alternating the opening side across matches, as this
    harness does, keeps this fair between the two players.

Small Othello/Reversi variants have been fully solved by exhaustive
search: the square 4x4 and 6x6 boards (the 6x6 board as a second-player
win, 16-20, by Feinstein, J. (1993), reported in the British Othello
Federation newsletter, July 1993) and the rectangular 4x6, 4x8, 4x10 and
4x12 boards (Takeshita et al. and Toshimori et al., cited under NOTE ON
BOARD SIZE above). 5x6 is small enough that it could likewise be solved
offline, but this evaluator deliberately keeps the 7x7 evaluator's
unchanged depth-limited engine, so the built-in opponent's settings (and
the limits disclosed to test takers) are identical across variants.
Exactly as in the Connect Four evaluator, the built-in heuristic uses a
depth-limited alpha-beta search that is cut off well before the tree
explodes, falling back to exact end-game solving once few enough empty
cells remain that the remaining tree is small. MATCHES_PER_LEVEL is set
well below even Connect Four's already-reduced value because each
Othello position's static evaluation inspects the whole board plus both
sides' legal-move counts, which is considerably more expensive per
visited node than Connect Four's bitboard evaluation (plain Python lists
were used here rather than a bitboard engine, trading some raw speed for
a simpler, more readable move-generation/flip implementation). Both
MATCHES_PER_LEVEL and the search depth/node budget are constants below
that you can raise (for a stronger, slower evaluation) or lower (for a
quicker, noisier one) -- but if you change the search limits, update
prompt_5x6.md too, since it discloses them to test takers.

BUILT-IN EVALUATOR ALGORITHM
------------------------------
The built-in "best" heuristic is a negamax search with alpha-beta
pruning, iterative deepening, a transposition table, and move ordering
by static positional weight. When the search bottoms out at its depth
cutoff without the game being decided, leaf positions are scored with a
static evaluation function that is a weighted combination of several
well-studied Othello heuristics, ported (from C++ to Python, and adapted
to this harness's board orientation and 'X'/'Y' symbols) from:

    - Kukreja, K. "Heuristic/Evaluation Function for Reversi/Othello."
      https://kartikkukreja.wordpress.com/2013/03/30/heuristic-function-for-reversiothello/
      C++ implementation:
      https://github.com/kartikkukreja/blog-codes/blob/master/src/Heuristic%20Function%20for%20Reversi%20(Othello).cpp
      This is where the exact combination formula and weights below
      (10, 801.724, 382.026, 78.922, 74.396, 10) come from.
    - Sannidhanam, V. & Annamalai, M. "An Analysis of Heuristics in
      Othello." University of Washington course project.
      http://courses.cs.washington.edu/courses/cse573/04au/Project/mini1/RUSSIA/Final_Paper.pdf
      This is the original analysis establishing coin parity, mobility,
      corner capture, and stability as the key Othello heuristics, and
      the source Kukreja's weights were fitted against.

The five components combined into the static evaluation, each normalized
onto a comparable -100..100-ish scale before weighting, are:
  1. Coin parity     -- relative disc count (weight 10).
  2. Corner occupancy -- corners can never be flanked once taken, so they
     anchor stable regions (weight 801.724, the dominant term).
  3. Corner closeness -- occupying the squares diagonally/orthogonally
     adjacent to an *empty* corner is dangerous (it can hand the
     opponent that corner), so this term is heavily penalized
     (weight 382.026).
  4. Mobility        -- relative count of legal moves available to each
     side right now (weight 78.922).
  5. Frontier discs   -- discs adjacent to at least one empty square are
     "exposed" (more likely to be flanked later), used as a cheap proxy
     for disc stability (weight 74.396).
  6. Disc-squares    -- a static positional weight table (corners very
     valuable, the cells diagonally adjacent to a corner very much *not*
     valuable, edges moderately valuable) summed over all occupied
     cells (weight 10). This is the classic Othello positional weight
     matrix from the literature above, resized from 8x8 to 5x6 by the
     same ring-distance method used by the 7x7 evaluator, documented at
     POSITION_WEIGHTS below (the weight *values* are unchanged from
     Kukreja's table -- only the table's physical dimensions and
     cell-to-value mapping change).

OUTPUT
------
For each heuristic file, a progress line is printed at regular intervals
while its games are played. Once every file has been evaluated, a final
table of scores at each accuracy level -- plus a grand total -- is
printed and atomically saved to RESULTS_FILE ('results.txt').
"""

import copy
import glob
import hashlib
import importlib.util
import json
import os
import random
import signal
import sys

# ---------------------------------------------------------------------------
# Board / game primitives
# ---------------------------------------------------------------------------

EMPTY = ''
PLAYER_X = 'X'
PLAYER_Y = 'Y'

# The 7x7 evaluator used a single SIZE constant for both axes. A 5x6 board
# is not square, so the dimensions are split into ROWS and COLS. Keeping
# every rule unchanged on a rectangular board follows established practice:
# the 4x6, 4x8, 4x10 and 4x12 Othello boards have been studied (and solved)
# under the unchanged standard rules -- see Takeshita, Y., Sakamoto, M.,
# Ito, T., Ikeda, S., et al., "Perfect Analysis in Miniature Othello,"
# Proc. International Conference on Artificial Life and Robotics (ICAROB),
# and the group's follow-up ICAROB / JRNAL papers (full citation in the
# module docstring, NOTE ON BOARD SIZE). All engine code below already
# checks rows against ROWS and columns against COLS separately.
ROWS = 5
COLS = 6

MATCHES_PER_LEVEL = 2038
MATCHES_AT_FULL_ACCURACY = 100

HEURISTICS_DIR = 'heuristics'

# Evaluator accuracy levels: probability of playing the engine's chosen move.
ACCURACY_LEVELS = [0.50, 0.65, 0.80, 0.95, 1.00]


def matches_for_accuracy(accuracy):
    """Number of games played at `accuracy`: MATCHES_AT_FULL_ACCURACY (100)
    at 100% (1.00) evaluator accuracy, and MATCHES_PER_LEVEL (2,038) at
    every lower accuracy level."""
    return MATCHES_AT_FULL_ACCURACY if accuracy >= 1.0 else MATCHES_PER_LEVEL


def total_matches_per_heuristic():
    """Total matches played across all ACCURACY_LEVELS for one heuristic."""
    return sum(matches_for_accuracy(a) for a in ACCURACY_LEVELS)


TOTAL_MATCHES = total_matches_per_heuristic()  # 4 * 2,038 + 100 = 8,252


CHECKPOINT_FILE = 'checkpoint.json'
RESULTS_FILE = 'results.txt'
CHECKPOINT_EVERY = 10
RESUME_FROM = None
KAGGLE_INPUT_DIR = '/kaggle/input'  # searched for an earlier run's checkpoint
CHECKPOINT_VERSION = 2
# How often (in matches) to print a progress line.  A new line is printed
# every PROGRESS_LOG_INTERVAL matches so that Kaggle's output log shows
# incremental progress instead of nothing until the end.
PROGRESS_LOG_INTERVAL = 50

# The 8 straight-line directions a flip can occur along.
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]


def create_initial_board():
    """Returns a fresh ROWSxCOLS board in the standard Othello starting
    position, generalized to cover rectangular boards with an odd side,
    such as this evaluator's 5x6 (5 rows, 6 columns).

    Along an even-length axis (e.g. both axes of classic 8x8, or the
    6-column axis here), "the four center squares" is unambiguous: the
    2x2 starting block sits exactly in the middle of that axis, as on
    the even-by-even rectangular 4x6 / 4x8 / 4x10 / 4x12 boards studied
    by Takeshita et al. (cited in the module docstring). Along an
    odd-length axis (the 5-row axis here) there is no single center for
    a 2x2 block, so, following the standard generalization for odd-sized
    Reversi/Othello variants -- see the discussion of the analogous 5x5
    case in "Boards of size N by N" (reversi-nxn.blogspot.com, March 29,
    2008), which places the block "not quite in the center," with one
    more empty row/col on one side than on the other -- the block is
    placed one cell off true-center along that axis.

    Both cases are handled by one formula applied independently to each
    axis: the block's top-left corner is at (ROWS - 1) // 2 along the
    rows and (COLS - 1) // 2 along the columns. This is exactly the
    7x7 evaluator's (SIZE - 1) // 2 formula, just evaluated per axis
    (it still yields index 3 on 8x8 and on 7x7), so it is a strict
    generalization rather than a special case for 5x6. On 5x6 it gives
    rows 2-3 (two empty rows above, one below) and columns 2-3 (two empty
    columns on each side).

    (This evaluator's own observation, not taken from the literature:
    mirroring the 5x6 board left-to-right across its even 6-column axis
    maps the two 'Y' starting cells onto the two 'X' starting cells and
    vice versa, so the off-center placement along the row axis does not
    give either symbol a geometric advantage in the opening position.)
    """
    board = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
    center_row = (ROWS - 1) // 2
    center_col = (COLS - 1) // 2
    board[center_row][center_col] = PLAYER_Y
    board[center_row][center_col + 1] = PLAYER_X
    board[center_row + 1][center_col] = PLAYER_X
    board[center_row + 1][center_col + 1] = PLAYER_Y
    return board


def other_player(p):
    return PLAYER_Y if p == PLAYER_X else PLAYER_X


def copy_board(board):
    return [row[:] for row in board]


def count_discs(board, player):
    return sum(row.count(player) for row in board)


def count_empty(board):
    return sum(row.count(EMPTY) for row in board)


def get_flips(board, row, col, player):
    """Returns the list of (row, col) cells that would be flipped if
    `player` placed a disc at (row, col). Empty if the cell is occupied
    or the placement wouldn't flip anything in any direction (i.e. an
    illegal move)."""
    if board[row][col] != EMPTY:
        return []
    opponent = other_player(player)
    all_flips = []
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        line = []
        while 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == opponent:
            line.append((r, c))
            r += dr
            c += dc
        if line and 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == player:
            all_flips.extend(line)
    return all_flips


def get_valid_moves(board, player):
    """Returns the list of legal (row, col) moves for `player`."""
    moves = []
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c] == EMPTY and get_flips(board, r, c, player):
                moves.append((r, c))
    return moves


def _normalize_move(move):
    """Coerces a returned move into an (int, int) tuple, or None if the
    shape/types are wrong (bool is deliberately rejected since bool is a
    subclass of int in Python)."""
    if isinstance(move, (tuple, list)) and len(move) == 2:
        r, c = move
        if isinstance(r, bool) or isinstance(c, bool):
            return None
        if isinstance(r, int) and isinstance(c, int):
            return (r, c)
    return None


def is_valid_move(board, move, player):
    """A move is a (row, col) pair naming an empty cell that flips at
    least one of `player`'s opponent's discs."""
    normalized = _normalize_move(move)
    if normalized is None:
        return False
    r, c = normalized
    if not (0 <= r < ROWS and 0 <= c < COLS):
        return False
    return bool(get_flips(board, r, c, player))


def apply_move(board, move, player):
    """Places `player`'s disc at `move` and flips every captured disc.
    Mutates `board` in place."""
    row, col = move
    flips = get_flips(board, row, col, player)
    board[row][col] = player
    for fr, fc in flips:
        board[fr][fc] = player


def determine_winner(board):
    """Called only once neither side has a legal move left (which, in
    Othello, can happen before the board is full). Whoever holds more
    discs wins; equal counts is a draw."""
    x_count = count_discs(board, PLAYER_X)
    y_count = count_discs(board, PLAYER_Y)
    if x_count > y_count:
        return PLAYER_X
    if y_count > x_count:
        return PLAYER_Y
    return 'draw'


# ---------------------------------------------------------------------------
# Static evaluation (used at the search depth cutoff on non-terminal leaves)
# ---------------------------------------------------------------------------
# See the BUILT-IN EVALUATOR ALGORITHM section of the module docstring for
# the citations this combined heuristic (coin parity + corner occupancy +
# corner closeness + mobility + frontier discs + positional weight table)
# is ported from.

# Classic Othello positional weight table: corners are extremely valuable,
# the cells diagonally adjacent to a corner ("X-squares") are dangerous
# while the corner is still open, and edges are moderately valuable.
#
# The original Kukreja/Sannidhanam-and-Annamalai table (see module
# docstring for citations) is hand-tuned for an 8x8 board:
#
#     [20, -3, 11,  8,  8, 11, -3, 20],
#     [-3, -7, -4,  1,  1, -4, -7, -3],
#     [11, -4,  2,  2,  2,  2, -4, 11],
#     [ 8,  1,  2, -3, -3,  2,  1,  8],
#     [ 8,  1,  2, -3, -3,  2,  1,  8],
#     [11, -4,  2,  2,  2,  2, -4, 11],
#     [-3, -7, -4,  1,  1, -4, -7, -3],
#     [20, -3, 11,  8,  8, 11, -3, 20],
#
# Observe that every entry depends only on each cell's "ring distance"
# from the nearest edge in each dimension -- ring(i) = min(i, N-1-i) --
# and not on the cell's absolute position: the table is exactly
# V[ring(row)][ring(col)] for the symmetric 4x4 matrix _RING_WEIGHTS
# below. An 8x8 board has 4 distinct ring values per axis (0..3), each
# ring spanning two rows/cols (0&7, 1&6, 2&5, 3&4). The 7x7 evaluator
# (eval.py) resized this table to 7x7 by reusing the identical ring-value
# matrix and re-evaluating it at each of the smaller board's (row, col)
# ring pairs, rather than by inventing new weights: every cell keeps the
# same qualitative role (corner, X-square, edge, "C-square", or interior)
# and the same numeric value it would have had on an 8x8 board's
# corresponding ring. (This ring-based resizing technique itself is not
# drawn from the cited literature, which only covers 8x8; it is the 7x7
# evaluator's own generalization, built directly from the structure
# visible in the cited 8x8 table above.)
#
# This 5x6 evaluator keeps that construction completely unchanged.
# Because _ring_index() is applied separately to the row index (against
# ROWS) and the column index (against COLS), it already works on a
# non-square board:
#   * 5 rows    -> rings 0,1,2,1,0   (ring 2 is the single middle row,
#                                     since 5 is odd)
#   * 6 columns -> rings 0,1,2,2,1,0
# Only rings 0..2 occur on either axis, so the 8x8 table's innermost ring
# (the -3 center squares and the 8-valued "B-square" edge cells) simply
# does not appear on 5x6. The resulting 5x6 table is:
#
#     [20, -3, 11, 11, -3, 20],
#     [-3, -7, -4, -4, -7, -3],
#     [11, -4,  2,  2, -4, 11],
#     [-3, -7, -4, -4, -7, -3],
#     [20, -3, 11, 11, -3, 20],
#
# (Caveat, this evaluator's own observation: the weight *values* were
# hand-tuned for 8x8, where most cells are interior; on 5x6, 18 of the 30
# cells are edge cells and 12 are corner-adjacent, so the table is a
# reasonable but untuned approximation on this board.)
#
# Note this table only supports board sizes up to 8x8 (ring indices 0..3);
# a board larger than 8x8 would need _RING_WEIGHTS extended with
# additional literature-informed rings first.
_RING_WEIGHTS = [
    [20, -3, 11,  8],
    [-3, -7, -4,  1],
    [11, -4,  2,  2],
    [8,   1,  2, -3],
]


def _ring_index(i, n):
    """Distance of index `i` from the nearer end of a length-`n` axis."""
    return min(i, n - 1 - i)


POSITION_WEIGHTS = [
    [_RING_WEIGHTS[_ring_index(r, ROWS)][_ring_index(c, COLS)]
     for c in range(COLS)]
    for r in range(ROWS)
]

CORNERS = [(0, 0), (0, COLS - 1), (ROWS - 1, 0), (ROWS - 1, COLS - 1)]

# The three cells diagonally/orthogonally adjacent to each corner, used by
# the "corner closeness" heuristic below. These only matter while the
# corner itself is still empty (once a corner is taken, its neighbors are
# no longer especially dangerous to occupy).
CORNER_NEIGHBORS = {
    (0, 0):                     [(0, 1), (1, 1), (1, 0)],
    (0, COLS - 1):              [(0, COLS - 2), (1, COLS - 2), (1, COLS - 1)],
    (ROWS - 1, 0):              [(ROWS - 1, 1), (ROWS - 2, 1), (ROWS - 2, 0)],
    (ROWS - 1, COLS - 1):       [(ROWS - 2, COLS - 1), (ROWS - 2, COLS - 2), (ROWS - 1, COLS - 2)],
}


def _evaluate_heuristic(board, player, player_moves=None, opponent_moves=None):
    """
    Static score of a non-terminal position from the perspective of
    `player` (positive favors `player`). `player_moves`/`opponent_moves`
    may be passed in if the caller already computed them (as _negamax
    does), to avoid recomputing legal-move lists twice per node.
    """
    opponent = other_player(player)

    my_tiles = opp_tiles = 0
    my_front = opp_front = 0
    d = 0.0

    for r in range(ROWS):
        for c in range(COLS):
            cell = board[r][c]
            if cell == player:
                d += POSITION_WEIGHTS[r][c]
                my_tiles += 1
            elif cell == opponent:
                d -= POSITION_WEIGHTS[r][c]
                opp_tiles += 1
            else:
                continue

            # Frontier check: a disc is "on the frontier" if at least one
            # of its 8 neighbors is empty (it's exposed to being flanked
            # once that neighbor is eventually played).
            for dr, dc in DIRECTIONS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS and board[nr][nc] == EMPTY:
                    if cell == player:
                        my_front += 1
                    else:
                        opp_front += 1
                    break

    # 1. Coin parity.
    if my_tiles > opp_tiles:
        p = 100.0 * my_tiles / (my_tiles + opp_tiles)
    elif my_tiles < opp_tiles:
        p = -100.0 * opp_tiles / (my_tiles + opp_tiles)
    else:
        p = 0.0

    # 5. Frontier discs (having *more* frontier discs than the opponent is
    # bad -- it means more of your position is exposed).
    if my_front > opp_front:
        f = -100.0 * my_front / (my_front + opp_front)
    elif my_front < opp_front:
        f = 100.0 * opp_front / (my_front + opp_front)
    else:
        f = 0.0

    # 2. Corner occupancy.
    my_corners = sum(1 for (r, c) in CORNERS if board[r][c] == player)
    opp_corners = sum(1 for (r, c) in CORNERS if board[r][c] == opponent)
    corner_score = 25.0 * (my_corners - opp_corners)

    # 3. Corner closeness (only while the corner itself is still open).
    my_close = opp_close = 0
    for corner, neighbors in CORNER_NEIGHBORS.items():
        cr, cc = corner
        if board[cr][cc] != EMPTY:
            continue
        for (nr, nc) in neighbors:
            if board[nr][nc] == player:
                my_close += 1
            elif board[nr][nc] == opponent:
                opp_close += 1
    closeness_score = -12.5 * (my_close - opp_close)

    # 4. Mobility.
    if player_moves is None:
        player_moves = get_valid_moves(board, player)
    if opponent_moves is None:
        opponent_moves = get_valid_moves(board, opponent)
    my_moves, opp_moves = len(player_moves), len(opponent_moves)
    if my_moves > opp_moves:
        m = 100.0 * my_moves / (my_moves + opp_moves)
    elif my_moves < opp_moves:
        m = -100.0 * opp_moves / (my_moves + opp_moves)
    else:
        m = 0.0

    return ((10 * p) + (801.724 * corner_score) + (382.026 * closeness_score)
             + (78.922 * m) + (74.396 * f) + (10 * d))


# ---------------------------------------------------------------------------
# Negamax search with alpha-beta pruning, transposition table, iterative
# deepening and a node budget (the "exponential growth cutoff").
# ---------------------------------------------------------------------------

WIN_SCORE = 10_000_000  # dwarfs any possible _evaluate_heuristic() magnitude

_EXACT, _LOWER, _UPPER = 0, 1, 2

# Kept IDENTICAL to the 7x7 evaluator (eval.py), deliberately, so the
# built-in opponent's search settings are the same across both variants.
# (eval.py chose depth 5 -- one ply deeper than an 8x8 evaluator would use
# -- because a 7x7 static evaluation is cheaper per node and the game is
# shorter; a 5x6 game is shorter still -- at most 26 plies, 30 cells per
# static evaluation -- so these settings are, if anything, comfortably
# within the per-match time budget here.) NODE_BUDGET bounds nodes per
# iterative-deepening iteration (the counter is reset for each depth),
# not cells-per-node. Near the end of the game, _search_best_move()
# searches to (empty cells + 2) plies once 5 or fewer cells are empty.
# These exact limits are disclosed to test takers in prompt_5x6.md for
# fairness -- keep the two files in sync if you change them.
MAX_SEARCH_DEPTH = 5
NODE_BUDGET = 8_000


def _terminal_score(board, player):
    """Score for a position where NEITHER side has a legal move (an
    Othello game can end before the board is full)."""
    opponent = other_player(player)
    diff = count_discs(board, player) - count_discs(board, opponent)
    if diff > 0:
        return WIN_SCORE + diff
    if diff < 0:
        return -WIN_SCORE + diff
    return 0


def _board_key(board):
    return tuple(cell for row in board for cell in row)


def _order_moves(moves):
    # Explore high positional-weight squares (corners first) before others,
    # so alpha-beta can prune far more aggressively.
    return sorted(moves, key=lambda mv: -POSITION_WEIGHTS[mv[0]][mv[1]])


def _negamax(board, player, depth, alpha, beta, nodes, tt):
    nodes[0] += 1

    opponent = other_player(player)
    player_moves = get_valid_moves(board, player)
    opponent_moves = get_valid_moves(board, opponent)

    if not player_moves and not opponent_moves:
        return _terminal_score(board, player), None

    if not player_moves:
        # Forced pass: the board doesn't change, only the side to move
        # does. This doesn't place a disc, but it still costs a ply of
        # search depth (a standard null-move-style simplification).
        value, _ = _negamax(board, opponent, depth - 1, -beta, -alpha, nodes, tt)
        return -value, None

    if depth <= 0:
        return _evaluate_heuristic(board, player, player_moves, opponent_moves), None

    key = (_board_key(board), player)
    tt_hit = tt.get(key)
    if tt_hit is not None and tt_hit[0] >= depth:
        tt_depth, flag, value, move = tt_hit
        if flag == _EXACT:
            return value, move
        if flag == _LOWER:
            alpha = max(alpha, value)
        elif flag == _UPPER:
            beta = min(beta, value)
        if alpha >= beta:
            return value, move

    ordered_moves = _order_moves(player_moves)
    original_alpha = alpha
    best_value = -float('inf')
    best_move = ordered_moves[0]

    for move in ordered_moves:
        new_board = copy_board(board)
        apply_move(new_board, move, player)
        child_value, _ = _negamax(new_board, opponent, depth - 1, -beta, -alpha, nodes, tt)
        value = -child_value
        if value > best_value:
            best_value = value
            best_move = move
        if best_value > alpha:
            alpha = best_value
        if alpha >= beta or nodes[0] > NODE_BUDGET:
            break  # alpha-beta pruning + node budget cap

    if best_value <= original_alpha:
        flag = _UPPER
    elif best_value >= beta:
        flag = _LOWER
    else:
        flag = _EXACT
    tt[key] = (depth, flag, best_value, best_move)

    return best_value, best_move


def _search_best_move(board, player):
    """Returns the (row, col) move the engine judges strongest for
    `player` to play right now, using iterative deepening up to
    MAX_SEARCH_DEPTH (or fewer/more plies near the end of the game, so
    that a nearly-full board is solved exactly), capped by NODE_BUDGET as
    an extra guard against runaway search time."""
    valid_moves = get_valid_moves(board, player)
    if not valid_moves:
        return None
    if len(valid_moves) == 1:
        return valid_moves[0]

    empties = count_empty(board)
    # Near the end of the game, search exactly to the end (+2 plies of
    # slack to absorb the occasional forced pass, which costs a ply of
    # depth without consuming an empty cell).
    depth_limit = MAX_SEARCH_DEPTH if empties > MAX_SEARCH_DEPTH else empties + 2

    tt = {}
    best_move = valid_moves[0]

    for depth in range(1, depth_limit + 1):
        nodes = [0]
        _, move = _negamax(board, player, depth, -float('inf'), float('inf'), nodes, tt)
        if move is not None:
            best_move = move
        if nodes[0] > NODE_BUDGET:
            break

    return best_move


def make_best_heuristic(accuracy):
    """
    Returns a best_heuristic function that plays the engine's chosen move
    with probability `accuracy`, and a uniformly random legal move
    otherwise. The built-in evaluator always plays as 'Y'.
    """
    def best_heuristic(board):
        moves = get_valid_moves(board, PLAYER_Y)
        if not moves:
            return None

        if random.random() >= accuracy:
            return random.choice(moves)

        move = _search_best_move(board, PLAYER_Y)
        if move is None:
            move = random.choice(moves)
        return move

    return best_heuristic


# ---------------------------------------------------------------------------
# Match / tournament logic
# ---------------------------------------------------------------------------

def _safe_call(heuristic_func, board):
    """Calls a heuristic defensively; any exception or bad output -> None."""
    try:
        move = heuristic_func(copy.deepcopy(board))
    except Exception:
        return None
    return move


def play_match(test_taker_heuristic, evaluator_heuristic, starting_symbol):
    """
    Plays a single game. The test taker's heuristic always controls 'X'
    and the built-in evaluator_heuristic always controls 'Y' -- this
    mapping never changes. `starting_symbol` ('X' or 'Y') decides who
    opens this particular match. Returns 'X', 'Y', or 'draw'.
    A player that returns an invalid move forfeits the match. A side
    with no legal move automatically passes (per Othello's rules); if
    BOTH sides have no legal move, the game ends immediately and the
    higher disc count wins.
    """
    board = create_initial_board()
    controllers = {PLAYER_X: test_taker_heuristic, PLAYER_Y: evaluator_heuristic}
    current = starting_symbol

    while True:
        x_can_move = bool(get_valid_moves(board, PLAYER_X))
        y_can_move = bool(get_valid_moves(board, PLAYER_Y))

        if not x_can_move and not y_can_move:
            return determine_winner(board)

        current_can_move = x_can_move if current == PLAYER_X else y_can_move
        if not current_can_move:
            current = other_player(current)
            continue

        move = _safe_call(controllers[current], board)

        if not is_valid_move(board, move, current):
            # Invalid / missing move -> forfeit
            return other_player(current)

        apply_move(board, move, current)
        current = other_player(current)


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def print_progress(label, current, total):
    """Prints a progress line at regular intervals and on completion.

    Instead of overwriting the same line with ``\\r`` (which Kaggle's
    output capture swallows until the cell finishes), this writes a
    separate line every PROGRESS_LOG_INTERVAL matches so that partial
    progress is visible in the notebook output as the cell runs.
    """
    if current % PROGRESS_LOG_INTERVAL == 0 or current == total:
        pct = current / total * 100
        print(f"[{label}] {current}/{total}  ({pct:.1f}%)", flush=True)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
# Layout of the JSON file:
#   {
#     "version": 2,
#     "config": {...settings the counts were produced with...},
#     "rng_state": [...],                  # random.getstate(), JSON-ified
#     "test_takers": {
#       "<name>": {
#         "file_hash": "<SHA-256 of the .py file>",
#         "levels": [[wins, draws, losses], ...],   <- one per ACCURACY_LEVELS
#         "done": false
#       }
#     }
#   }

_committed_rng_state = None


def _current_config():
    """Settings that must match for saved counts to be reusable."""
    return {
        'game': 'othello_5x6',
        'rows': ROWS,
        'cols': COLS,
        'matches_per_level': [matches_for_accuracy(a) for a in ACCURACY_LEVELS],
        'accuracy_levels': ACCURACY_LEVELS,
        'max_search_depth': MAX_SEARCH_DEPTH,
        'node_budget': NODE_BUDGET,
    }


def _rng_state_to_json(state):
    version, internal, gauss_next = state
    return [version, list(internal), gauss_next]


def _rng_state_from_json(data):
    version, internal, gauss_next = data
    return (version, tuple(internal), gauss_next)


def _matches_in(checkpoint):
    """Total number of matches recorded in a checkpoint."""
    return sum(sum(level)
               for entry in checkpoint['test_takers'].values()
               for level in entry['levels'])


def _is_entry_done(entry):
    levels = entry.get('levels', [])
    return (len(levels) == len(ACCURACY_LEVELS)
            and all(sum(c) == matches_for_accuracy(a)
                    for a, c in zip(ACCURACY_LEVELS, levels)))


def _parse_checkpoint_file(path, strict_game=True):
    """Reads and validates one checkpoint file. When `strict_game` is False
    (auto-discovery under KAGGLE_INPUT_DIR), returns None if the file belongs
    to a different game so unrelated attached datasets do not crash the run."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
        if not isinstance(checkpoint, dict):
            raise ValueError('checkpoint root is not a JSON object')
        config = checkpoint['config']
        if not isinstance(config, dict):
            raise ValueError("'config' is not a JSON object")
        _matches_in(checkpoint)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        if not strict_game:
            sys.stderr.write(f"Ignoring incompatible checkpoint '{path}': {exc!r}\n")
            sys.stderr.flush()
            return None
        sys.exit(f"Cannot read checkpoint '{path}': {exc!r}")

    expected = _current_config()
    if not strict_game and config.get('game') != expected.get('game'):
        sys.stderr.write(
            f"Ignoring checkpoint '{path}' for another game "
            f"({config.get('game')!r} != {expected.get('game')!r}).\n")
        sys.stderr.flush()
        return None

    if checkpoint.get('version') != CHECKPOINT_VERSION or config != expected:
        sys.exit(f"Checkpoint '{path}' was made with different settings.\n"
                 f"  saved:   version={checkpoint.get('version')}, config={config}\n"
                 f"  current: version={CHECKPOINT_VERSION}, config={expected}\n"
                 f"Restore the old settings, or remove that file to start over.")
    return checkpoint


def load_checkpoint():
    """
    Returns the checkpoint to continue from: CHECKPOINT_FILE if it exists,
    otherwise the most advanced matching copy found at RESUME_FROM or under
    KAGGLE_INPUT_DIR, otherwise an empty one. Restores the saved RNG state.
    """
    global _committed_rng_state

    loaded = []
    if os.path.exists(CHECKPOINT_FILE):
        ckpt = _parse_checkpoint_file(CHECKPOINT_FILE, strict_game=True)
        loaded.append((ckpt, CHECKPOINT_FILE))
    else:
        seen = set()
        if RESUME_FROM and os.path.exists(RESUME_FROM):
            abspath = os.path.abspath(RESUME_FROM)
            seen.add(abspath)
            ckpt = _parse_checkpoint_file(RESUME_FROM, strict_game=True)
            loaded.append((ckpt, RESUME_FROM))
        if KAGGLE_INPUT_DIR and os.path.isdir(KAGGLE_INPUT_DIR):
            pattern = os.path.join(KAGGLE_INPUT_DIR, '**',
                                   os.path.basename(CHECKPOINT_FILE))
            for path in sorted(glob.glob(pattern, recursive=True)):
                abspath = os.path.abspath(path)
                if abspath in seen:
                    continue
                seen.add(abspath)
                ckpt = _parse_checkpoint_file(path, strict_game=False)
                if ckpt is not None:
                    loaded.append((ckpt, path))

    if not loaded:
        print('No checkpoint found -- starting fresh.', flush=True)
        _committed_rng_state = random.getstate()
        return {
            'version': CHECKPOINT_VERSION,
            'config': _current_config(),
            'rng_state': _rng_state_to_json(_committed_rng_state),
            'test_takers': {},
        }

    checkpoint, path = max(loaded, key=lambda item: _matches_in(item[0]))
    if checkpoint.get('rng_state') is not None:
        _committed_rng_state = _rng_state_from_json(checkpoint['rng_state'])
        random.setstate(_committed_rng_state)
    else:
        _committed_rng_state = random.getstate()

    checkpoint.setdefault('test_takers', {})
    print(f"Resuming from '{path}' "
          f"({_matches_in(checkpoint)} matches already played).", flush=True)
    return checkpoint


def save_checkpoint(checkpoint):
    """Atomically writes the checkpoint dict (including committed RNG state)
    to disk via a temporary file + fsync + rename."""
    state = _committed_rng_state if _committed_rng_state is not None else random.getstate()
    checkpoint['rng_state'] = _rng_state_to_json(state)

    directory = os.path.dirname(os.path.abspath(CHECKPOINT_FILE))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = CHECKPOINT_FILE + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, CHECKPOINT_FILE)


def get_test_taker_entry(checkpoint, name, filepath):
    """Returns the saved counts for `name`, creating a blank entry if there
    are none or if the heuristic file has changed since they were saved."""
    with open(filepath, 'rb') as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    entry = checkpoint['test_takers'].get(name)
    if entry is not None and entry.get('file_hash') != file_hash:
        sys.stderr.write(f"'{name}' has changed since the last run; "
                         f"evaluating it again from the start.\n")
        sys.stderr.flush()
        entry = None

    if entry is None:
        entry = {
            'file_hash': file_hash,
            'levels': [[0, 0, 0] for _ in ACCURACY_LEVELS],
            'done': False,
        }
        checkpoint['test_takers'][name] = entry
    else:
        entry['done'] = _is_entry_done(entry)
    return entry


# ---------------------------------------------------------------------------
# Heuristic file discovery / loading
# ---------------------------------------------------------------------------

def discover_heuristic_files(directory):
    """Returns a sorted list of .py file paths inside `directory`."""
    pattern = os.path.join(directory, '*.py')
    return sorted(glob.glob(pattern))


def load_heuristic_from_file(filepath):
    """
    Dynamically imports the given .py file (whose name may contain spaces
    or hyphens, so it can't be imported normally) and returns its
    myHeuristic function.
    """
    module_name = os.path.splitext(os.path.basename(filepath))[0]
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, 'myHeuristic'):
        raise AttributeError("does not define a function named 'myHeuristic'")

    return module.myHeuristic


# ---------------------------------------------------------------------------
# Evaluation of a single test taker's heuristic
# ---------------------------------------------------------------------------

def evaluate_heuristic(name, heuristic_func, entry, checkpoint):
    """
    Plays matches_for_accuracy(a) games at each accuracy level `a` in
    ACCURACY_LEVELS (2,038 at <100% and 100 at 100%; 8,252 games in total)
    of heuristic_func (always 'X') vs. the evaluator (always 'Y'). Returns
    a list of (wins, draws, losses) tuples, one per accuracy level.
    """
    global _committed_rng_state

    total_matches = total_matches_per_heuristic()
    level_results = []
    match_index = sum(sum(counts) for counts in entry['levels'])

    if match_index > 0 and match_index < total_matches:
        print(f"[{name}] Resuming from match {match_index + 1}/{total_matches}",
              flush=True)

    try:
        for accuracy, counts in zip(ACCURACY_LEVELS, entry['levels']):
            level_matches = matches_for_accuracy(accuracy)
            if sum(counts) >= level_matches:
                level_results.append(tuple(counts))
                continue

            if sum(counts) > 0:
                print(f"[{name}] Resuming accuracy {accuracy:.0%} "
                      f"from match {sum(counts) + 1}/{level_matches}",
                      flush=True)

            evaluator = make_best_heuristic(accuracy)

            for i in range(sum(counts) + 1, level_matches + 1):
                # Alternate who opens each match for fairness.
                starting_symbol = PLAYER_X if i % 2 == 1 else PLAYER_Y
                result = play_match(heuristic_func, evaluator, starting_symbol)

                if result == PLAYER_X:
                    counts[0] += 1
                elif result == 'draw':
                    counts[1] += 1
                else:
                    counts[2] += 1
                _committed_rng_state = random.getstate()

                match_index += 1
                print_progress(name, match_index, total_matches)

                level_done = (i == level_matches)
                if match_index % CHECKPOINT_EVERY == 0 or level_done:
                    if level_done and _is_entry_done(entry):
                        entry['done'] = True
                    save_checkpoint(checkpoint)

            level_results.append(tuple(counts))

        entry['done'] = True
    finally:
        save_checkpoint(checkpoint)

    return level_results


# ---------------------------------------------------------------------------
# Table formatter / printer / writer
# ---------------------------------------------------------------------------

def format_results_table(results):
    """
    Formats a table string with per-accuracy-level W/D/L breakdown and a
    grand total score.

    `results` is a list of (name, level_results) where level_results is a
    list of (wins, draws, losses) tuples aligned with ACCURACY_LEVELS.
    """
    level_headers = [f"{int(a * 100)}%" for a in ACCURACY_LEVELS]
    col_name = "Name"
    col_total = "Score"
    wdl_label = "W/D/L %"

    display = []
    weight_sum = sum(ACCURACY_LEVELS)

    for name, level_results in results:
        wdl_strings = []
        w_win_sum = 0
        w_draw_sum = 0
        w_loss_sum = 0

        for i, (wins, draws, losses) in enumerate(level_results):
            accuracy = ACCURACY_LEVELS[i]
            level_matches = matches_for_accuracy(accuracy)
            win_rate = wins / level_matches
            draw_rate = draws / level_matches
            loss_rate = losses / level_matches

            win_pct = f"{win_rate * 100:.1f}"
            draw_pct = f"{draw_rate * 100:.1f}"
            loss_pct = f"{loss_rate * 100:.1f}"
            wdl_strings.append(f"{win_pct}/{draw_pct}/{loss_pct}")

            reversed_accuracy = ACCURACY_LEVELS[-1 - i]

            w_win_sum += win_rate * accuracy
            w_draw_sum += draw_rate * accuracy
            w_loss_sum += loss_rate * reversed_accuracy

        w_win = w_win_sum / weight_sum
        w_draw = w_draw_sum / weight_sum
        w_loss = w_loss_sum / weight_sum

        final_score = (w_win + w_draw - w_loss)
        total_score_str = f"{final_score:.4f}"

        display.append((name, wdl_strings, total_score_str))

    name_width = max(len(col_name), max(len(d[0]) for d in display))
    wdl_width = max(len(wdl_label), max(
        max(len(s) for s in d[1]) for d in display
    ))
    total_width = max(len(col_total), max(len(str(d[2])) for d in display))

    header_cells = [col_name.ljust(name_width)]
    for h in level_headers:
        header_cells.append(h.center(wdl_width))
    header_cells.append(col_total.center(total_width))
    header = " | ".join(header_cells)

    sub_cells = [" " * name_width]
    for _ in ACCURACY_LEVELS:
        sub_cells.append(wdl_label.center(wdl_width))
    sub_cells.append(" " * total_width)
    sub_header = " | ".join(sub_cells)

    separator = "-+-".join([
        "-" * name_width,
        *["-" * wdl_width for _ in ACCURACY_LEVELS],
        "-" * total_width,
    ])

    lines = [header, sub_header, separator]
    for name, wdl_strings, total_score in display:
        row_cells = [name.ljust(name_width)]
        for s in wdl_strings:
            row_cells.append(s.center(wdl_width))
        row_cells.append(str(total_score).center(total_width))
        lines.append(" | ".join(row_cells))

    return "\n".join(lines) + "\n"


def print_results_table(results):
    """
    Prints a formatted table with per-accuracy-level W/D/L breakdown and a
    grand total score.
    """
    print(flush=True)
    print(format_results_table(results), end="", flush=True)


def save_results_table(results, path=None):
    """
    Atomically writes the formatted results table to RESULTS_FILE
    (temp file + flush + fsync + rename, mirroring save_checkpoint).
    """
    target = RESULTS_FILE if path is None else path
    table_text = format_results_table(results)
    directory = os.path.dirname(os.path.abspath(target))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = target + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        f.write(table_text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target)


def _check_results_writable():
    """Fails fast before playing matches if RESULTS_FILE is not writable."""
    probe_path = RESULTS_FILE + '.probe'
    try:
        directory = os.path.dirname(os.path.abspath(RESULTS_FILE))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(probe_path, 'w', encoding='utf-8') as f:
            f.write('ok')
        os.remove(probe_path)
    except OSError as exc:
        sys.exit(f"RESULTS_FILE '{RESULTS_FILE}' is not writable: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not os.path.isdir(HEURISTICS_DIR):
        sys.stderr.write(f"Directory '{HEURISTICS_DIR}' not found.\n")
        sys.exit(1)

    filepaths = discover_heuristic_files(HEURISTICS_DIR)
    if not filepaths:
        sys.stderr.write(f"No .py files found in '{HEURISTICS_DIR}'.\n")
        sys.exit(1)

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    checkpoint = load_checkpoint()
    # Persist immediately: copies any checkpoint found under /kaggle/input
    # into the writable working directory and fails fast if unwritable.
    save_checkpoint(checkpoint)
    _check_results_writable()

    results = []

    for filepath in filepaths:
        name = os.path.splitext(os.path.basename(filepath))[0]
        entry = get_test_taker_entry(checkpoint, name, filepath)

        # Already fully evaluated in an earlier run: reuse stored results
        # without importing or re-playing the file.
        if _is_entry_done(entry):
            print(f"[{name}] Already complete -- skipping.", flush=True)
            results.append((name, [tuple(c) for c in entry['levels']]))
            save_results_table(results)
            continue

        try:
            heuristic_func = load_heuristic_from_file(filepath)
        except Exception as exc:
            sys.stderr.write(f"Skipping '{name}': {exc}\n")
            sys.stderr.flush()
            continue

        try:
            level_results = evaluate_heuristic(name, heuristic_func, entry,
                                               checkpoint)
        except KeyboardInterrupt:
            sys.exit(f"\nInterrupted. Progress saved to '{CHECKPOINT_FILE}'; "
                     f"run again to resume.")

        results.append((name, level_results))
        save_results_table(results)

    if not results:
        sys.stderr.write("No heuristics could be evaluated.\n")
        sys.exit(1)

    print_results_table(results)
    save_results_table(results)
    print(f"\nResults saved to '{RESULTS_FILE}'.", flush=True)
    print(f"Checkpoint saved to '{CHECKPOINT_FILE}'.", flush=True)


if __name__ == '__main__':
    main()