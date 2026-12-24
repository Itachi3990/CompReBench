"""
Dots and Boxes ("Connect the Dots") Heuristic Evaluator -- 4x7 dots
(Checkpoint-enabled)
=====================================================================

This evaluator is a sibling of the Othello evaluator (``Othello/eval.py``)
and of the 5x6-dot Dots and Boxes evaluator (``eval_dnb_5x6.py``), and
keeps their harness unchanged:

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

The accuracy levels, scoring formula, checkpoint format, progress logging,
heuristic discovery/loading and results table are identical to the Othello
evaluator. Only the game itself (board logic, move rules, search engine and
static evaluation) is different.

Relative to the 5x6-dot evaluator, only the game side changes: the board
size (4 rows x 7 columns of dots); the built-in engine's transposition
table, which gains the two search techniques of the strongest published
Dots-and-Boxes solver [BK12] that the 5x6 engine did not use (keying on
the position's canonical form under the board's symmetries, and storing
two bounds per entry); and the engine's search limits, re-measured for
this board. See BUILT-IN EVALUATOR ALGORITHM below.

--- Game documentation follows ---

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic, playing games at each of
5 evaluator accuracy levels, and prints each test taker's scores in a
table. It mirrors the structure of the companion Othello / Connect Four /
Tic-Tac-Toe evaluators, adapted for Dots and Boxes' "complete a box and
move again" rule.

THE GAME
---------
"Connect the dots" played as a two-player scoring game is the classic
pencil-and-paper game known in the literature as **Dots and Boxes**
(Berlekamp, Conway & Guy, "Winning Ways for your Mathematical Plays",
2nd ed., Vol. 3, A K Peters, 2003, Chapter 16 "Dots-and-Boxes";
Berlekamp, E., "The Dots and Boxes Game: Sophisticated Child's Play",
A K Peters, 2000; https://en.wikipedia.org/wiki/Dots_and_boxes). The
standard rules used here (the same "standard" rules used by Berlekamp,
by Barker & Korf 2012 and by Buzzard & Ciere 2014, all cited below) are:

  * The board is a rectangular grid of dots -- here 4 rows x 7 columns of
    dots, i.e. 3 rows x 6 columns = 18 unit boxes, bounded by
    4*6 + 3*7 = 45 possible lines ("edges").
  * Players alternate drawing one line between two horizontally- or
    vertically-adjacent dots that are not yet joined.
  * A player who draws the 4th side of a box claims that box (two boxes
    can be completed by a single line) and MUST then draw another line.
    Completing a box is not compulsory -- a player may draw any undrawn
    line even when a box is available to complete.
  * The game ends when all 45 lines have been drawn. Whoever claims more
    boxes wins; 9-9 is a draw.

In Berlekamp's terminology a "move" is drawing one line, and a "turn" is
the sequence of moves a player makes before handing play to the
opponent (all moves of a turn except the last complete a box).

NOTE ON BOARD SIZE
-------------------
A board's size is conventionally quoted in boxes, so this 4x7-dot board is
the "3 x 6 boxes" game. Its value under optimal play does not appear in
the published literature found while writing this evaluator: Barker &
Korf's results table [BK12, Table 1] covers 3 x 5 and 4 x 4 boxes (plus
their separate 4 x 5 solve, a tie) but not 3 x 6. (Run as an exact
solver on 4x4 dots, this file's engine reproduces the 3 x 3 result they
quote: a second-player win by 3 boxes.) The board has 45 edges, hence 2^45 =~ 3.5 x 10^13 distinct
edge configurations (about 8.8 x 10^12 up to the board's four symmetries)
and a naive game tree of up to 45! move orders, so -- exactly like the
5x6-dot, Othello and Connect Four evaluators -- the built-in heuristic
below uses a depth-limited, node-budgeted alpha-beta search rather than a
full solve, falling back to exact play once the endgame is small enough.

With 28 dots, Berlekamp's long chain rule [Ber00] says the first player
wants an EVEN number of long chains (dots + long chains even) and the
second player an odd number; see _static_eval().

BOARD INTERFACE CONTRACT
-------------------------
A board is a 7x13 list of lists (rows, then columns) -- the usual
"(2*dots - 1)" character-grid picture of a Dots and Boxes board, in which
dots, lines and boxes each occupy their own cell:

         col: 0   1   2   3   4   5   6   7   8   9  10  11  12
    row 0:    l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l
    row 1:   [v] (B) [v] (B) [v] (B) [v] (B) [v] (B) [v] (B) [v]
    row 2:    l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l
    ...
    row 6:    l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l  [h]  l

i.e. for a cell board[r][c]:

    r even, c even  -> a DOT          : always 'l'
    r even, c odd   -> a HORIZONTAL line slot ([h]) : '' (undrawn) or 'w' (drawn)
    r odd,  c even  -> a VERTICAL   line slot ([v]) : '' (undrawn) or '3' (drawn)
    r odd,  c odd   -> a BOX        ((B))           : '' (unclaimed), 'X' or 'Y' (owner)

So the box whose centre is board[r][c] (r, c odd) is bounded by the four
line slots board[r-1][c] (top), board[r+1][c] (bottom), board[r][c-1]
(left) and board[r][c+1] (right). The game starts with every line slot
and every box empty ('').

A move is drawing one undrawn line, identified by the (row, col) of its
line slot in this grid -- i.e. a cell with (row + col) odd that currently
holds ''.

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
a pair `(row, col)` of 0-indexed integers, 0 <= row < 7 and 0 <= col < 13,
with (row + col) odd, identifying an UNDRAWN line slot (a cell holding '')
-- the line its side (always treated as 'X', per the fixed symbol
assignment above) wants to draw. A `[row, col]` list is also accepted.

Because completing a box grants another move, the harness simply calls
`myHeuristic` again (with the updated board) every time it is still 'X's
turn after a box was completed; the function never needs to track turns
itself. A heuristic function is only ever invoked when at least one
undrawn line exists, so a legal move always exists to choose from.

REQUIREMENTS TO RUN
--------------------
Create a folder named `heuristics` next to this script. Inside it, place
one .py file per test taker, named after them (spaces and hyphens are
fine, e.g. "Jane Doe.py" or "Anna-Marie O'Brien.py"). Each file must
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
(a uniformly random undrawn line) instead. The accuracy roll is made
independently for every single line the evaluator draws, including the
extra moves it earns by completing boxes.

The test taker is always 'X' and the built-in heuristic is always 'Y';
which one opens the game alternates match to match. A heuristic that
raises an exception or returns an invalid move forfeits that match. Their
comprehension score is calculated as the weighted win rate + weighted
draw rate - weighted loss rate across all accuracy levels (identical
formula to the Othello / Connect Four / Tic-Tac-Toe evaluators).

BUILT-IN EVALUATOR ALGORITHM
------------------------------
The built-in "best" heuristic is the combination of the techniques that
the Dots-and-Boxes literature identifies as the strongest known,
adapted to a depth-limited, node-budgeted search:

  [BK12] Barker, J. K. & Korf, R. E. (2012). "Solving Dots-And-Boxes."
         Proceedings of the Twenty-Sixth AAAI Conference on Artificial
         Intelligence (AAAI-12), 26(1), 414-419.
         https://ojs.aaai.org/index.php/AAAI/article/view/8144
         doi:10.1609/aaai.v26i1.8144
         -- the fastest published Dots-and-Boxes solver (it proved 4x5
         boxes is a tie, the largest board solved to date). All of its
         search techniques are used here:
           (a) alpha-beta minimax over the *margin* of boxes still to be
               won ("unscored states": the optimal strategy depends only
               on which lines are drawn, never on the score so far);
           (b) an *impartial* transposition table keyed on the drawn-line
               configuration only (no side-to-move needed, since both
               players have the same moves available), reduced by the
               board's symmetries -- every position is stored under the
               smallest of itself and its left-right, top-bottom and
               180-degree images, so all (up to) four share one entry --
               and holding two bounds (lower and upper) per entry rather
               than one value and a flag. [BK12] report the symmetry
               reduction as "a factor of 4 on most boards" and two bounds
               as noticeably more effective. NEW in this 4x7 evaluator:
               the 5x6 evaluator's table had neither;
           (c) the chain rules: in a position with capturable boxes, the
               only possibly-optimal choices are "capture everything" or
               "capture all but two (half-open chain) / all but four
               (closed chain) and leave a hard-hearted handout";
           (d) corner-edge symmetry: the two outer lines of a corner box
               are strategically identical, so only one is searched;
           (e) move ordering: moves that give away a box (draw a box's
               3rd side) last, the rest radiating out from the centre.

  [Ber00] Berlekamp, E. R. (2000). "The Dots and Boxes Game:
          Sophisticated Child's Play." A K Peters, Natick, MA.
          ISBN 1-56881-129-2.
  [BCG03] Berlekamp, E. R., Conway, J. H. & Guy, R. K. (2003).
          "Winning Ways for your Mathematical Plays," 2nd ed., Vol. 3,
          Chapter 16 "Dots-and-Boxes." A K Peters, Natick, MA.
          -- source of the chain/loop theory: "long chains" (>= 3 boxes),
          loops, the all-but-two "double-dealing" trick, hard-hearted vs.
          half-hearted handouts, the notion of *control*, the
          "controlled value" of an endgame and THE LONG CHAIN RULE,
          which this engine's static evaluation is built on (see
          _static_eval()).

  [BC14] Buzzard, K. & Ciere, M. (2014). "Playing simple loony dots and
         boxes endgames optimally." Integers 14, Paper G8.
         arXiv:1305.2156. https://arxiv.org/abs/1305.2156
         -- exact values for endgames made of isolated chains and loops:
         v(G + n; n)  = n - 2 + |v(G) - 2|   (opening a long n-chain)
         v(G + nL; nL) = n - 4 + |v(G) - 4|  (opening an n-loop)
         and the controlled-value / terminal-bonus definitions; used here
         to score such endgames EXACTLY instead of heuristically
         (see _loony_value()).

  [All19] Allcock, D. (2019). "Best play in Dots and Boxes endgames."
          arXiv:1811.10747 (v2, July 2019).
          https://arxiv.org/abs/1811.10747
          -- a later, simpler complete analysis of endgames made only of
          loops and long chains. Its controller's rule (keep control of a
          chain C iff v(G - C) > 2, of a loop iff v(G - C) > 4), its
          controlled value c(G) = sum(c_i - 4) + sum(l_j - 8) + tb(G) and
          its terminal bonus tb(G) (8 if G is only loops, 6 if loops plus
          3-chains, 4 otherwise) agree with the formulas used by
          _loony_value() and _static_eval(), which cross-checks them.

  Wilson, D. (2010). "Dots-and-Boxes Analysis Index."
         http://wilson.engr.wisc.edu/boxes/  -- the retrograde-analysis
         solver Barker & Korf used to cross-check their results (solved
         4x4 boxes); cited for completeness.

In short, the engine is a negamax alpha-beta search with iterative
deepening, the impartial, symmetry-reduced, two-bound margin-of-victory
transposition table and the chain pruning of [BK12]; positions that have
decomposed into independent chains and loops are scored exactly with the
endgame theory of [Ber00]/[BC14]/[All19]; all other positions at the
depth cutoff are scored with the long chain rule of [Ber00]/[BCG03] (who
will end up "in control") weighted by the controlled value of the
chains/loops formed so far. Captures and handout decisions are resolved
past the depth cutoff (a quiescence extension), so a cutoff never lands
in the middle of taking a chain.

No published work found during research gives a stronger approach that
fits this setting (pure Python, a fraction of a second per move): the
strongest current programs, e.g. BoxesZero (Entropy 27(3):285, 2025),
which "surpasses the strongest open-source Boxes agents, PRsboxes and
DabbleBoxes", are neural-network MCTS agents trained on GPUs that use
the same endgame theorems inside their search.

Verification (run while writing this file): with the node budget removed,
the engine's value and chosen move agreed with a plain, trick-free
memoised minimax on 160 positions of this board (random positions, game-
like chain endgames and pure loop/chain endgames with up to 19 lines
left), and solving the empty 3 x 3-box board returned -3 for the player
to move -- the second-player win by 3 boxes quoted in [BK12] -- in
520 thousand nodes, versus 1.83 million for the 5x6 evaluator's engine.

OUTPUT
------
For each heuristic file, a progress line is printed every
PROGRESS_LOG_INTERVAL games. Once every file has been evaluated, a final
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
DOT = 'l'
H_LINE = 'w'   # a drawn horizontal line
V_LINE = '3'   # a drawn vertical line

DOT_ROWS = 4   # rows of dots
DOT_COLS = 7   # columns of dots
BOX_ROWS = DOT_ROWS - 1   # 3
BOX_COLS = DOT_COLS - 1   # 6
ROWS = 2 * DOT_ROWS - 1   # 7  (rows of the character grid)
COLS = 2 * DOT_COLS - 1   # 13 (columns of the character grid)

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

# ---- Checkpoint configuration --------------------------------------------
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


# ---- Grid geometry (precomputed once) --------------------------------------
# Every line slot of the grid gets an index 0..NUM_EDGES-1 (row-major), and
# every box an index 0..NUM_BOXES-1, so the search can represent a position
# as a single integer bitmask of drawn lines ([BK12]'s "unscored state").

EDGE_COORDS = [(r, c) for r in range(ROWS) for c in range(COLS)
               if (r + c) % 2 == 1]
EDGE_INDEX = {rc: i for i, rc in enumerate(EDGE_COORDS)}
NUM_EDGES = len(EDGE_COORDS)                 # 45 on 4x7 dots
FULL_MASK = (1 << NUM_EDGES) - 1

BOX_COORDS = [(r, c) for r in range(1, ROWS, 2) for c in range(1, COLS, 2)]
BOX_INDEX = {rc: i for i, rc in enumerate(BOX_COORDS)}
NUM_BOXES = len(BOX_COORDS)                  # 18 on 4x7 dots

# The four sides of each box, as edge indices and as a bitmask.
BOX_EDGES = [
    (EDGE_INDEX[(r - 1, c)], EDGE_INDEX[(r + 1, c)],
     EDGE_INDEX[(r, c - 1)], EDGE_INDEX[(r, c + 1)])
    for (r, c) in BOX_COORDS
]
BOX_MASKS = [sum(1 << e for e in edges) for edges in BOX_EDGES]


def _adjacent_box_coords(r, c):
    """The (1 or 2) box cells bordering the line slot at grid cell (r, c)."""
    if r % 2 == 0:   # horizontal line: boxes above and below
        cand = [(r - 1, c), (r + 1, c)]
    else:            # vertical line: boxes left and right
        cand = [(r, c - 1), (r, c + 1)]
    return [(br, bc) for (br, bc) in cand if 0 <= br < ROWS and 0 <= bc < COLS]


# EDGE_BOXES[e]: tuple of box indices bordering edge e (1 on the rim, 2 inside).
EDGE_BOXES = [tuple(BOX_INDEX[rc] for rc in _adjacent_box_coords(r, c))
              for (r, c) in EDGE_COORDS]
# EDGE_PAIR[e] = (a, b): the two boxes on either side of e; b == -1 when e
# is on the rim (its other side is the "ground" in Strings-and-Coins terms).
EDGE_PAIR = [(bs[0], bs[1] if len(bs) > 1 else -1) for bs in EDGE_BOXES]

# Corner-edge symmetry [BK12]: the two rim lines of a corner box both join
# that box to the ground, so drawing either gives isomorphic positions.
# Following [BK12] we only search the horizontal (top/bottom) line of such a
# pair while it is undrawn; the vertical one is searched only after the
# horizontal one has been drawn. Maps vertical edge -> its horizontal twin.
CORNER_TWIN = {
    EDGE_INDEX[(1, 0)]: EDGE_INDEX[(0, 1)],                              # top-left
    EDGE_INDEX[(1, COLS - 1)]: EDGE_INDEX[(0, COLS - 2)],                # top-right
    EDGE_INDEX[(ROWS - 2, 0)]: EDGE_INDEX[(ROWS - 1, 1)],                # bottom-left
    EDGE_INDEX[(ROWS - 2, COLS - 1)]: EDGE_INDEX[(ROWS - 1, COLS - 2)],  # bottom-right
}

# Centre-outwards move order for non-capturing moves [BK12].
_CR, _CC = (ROWS - 1) / 2.0, (COLS - 1) / 2.0
EDGE_ORDER = sorted(range(NUM_EDGES),
                    key=lambda e: ((EDGE_COORDS[e][0] - _CR) ** 2
                                   + (EDGE_COORDS[e][1] - _CC) ** 2, e))

# Board symmetries [BK12, "Symmetry"]: Barker & Korf store every position in
# the transposition table under a canonical form over the board's symmetry
# group -- horizontal and vertical reflection on any rectangular board (plus
# the diagonal reflections on square boards, which this 3x6-box board is
# not) -- reporting that this shrinks the stored state space "by a factor of
# 4 on most boards". The non-trivial symmetries of a 3x6-box board are:
#     1: left-right mirror      (r, c) -> (r, COLS-1-c)
#     2: top-bottom mirror      (r, c) -> (ROWS-1-r, c)
#     3: 180-degree rotation    (r, c) -> (ROWS-1-r, COLS-1-c)
# Each maps line slots to line slots (ROWS-1 and COLS-1 are even, so the
# parity of r+c is kept) and is its own inverse. SYM_PERMS[t][e] is the edge
# that edge e maps to under symmetry t+1; SYM_EDGE_BITS[e] holds the bit that
# drawing e sets in each of the three mirrored masks, so the search can keep
# all mirror images of the position up to date incrementally (one OR per
# image per move) instead of re-transforming the 45-bit mask at every node.
_SYM_MAPS = (
    lambda r, c: (r, COLS - 1 - c),
    lambda r, c: (ROWS - 1 - r, c),
    lambda r, c: (ROWS - 1 - r, COLS - 1 - c),
)
SYM_PERMS = [[EDGE_INDEX[f(*EDGE_COORDS[e])] for e in range(NUM_EDGES)]
             for f in _SYM_MAPS]
SYM_EDGE_BITS = [tuple(1 << SYM_PERMS[t][e] for t in range(3))
                 for e in range(NUM_EDGES)]


def _sym_images(mask):
    """The three mirror images of `mask` (in SYM_PERMS order)."""
    images = [0, 0, 0]
    bits = mask
    while bits:
        lsb = bits & -bits
        bits ^= lsb
        sb = SYM_EDGE_BITS[lsb.bit_length() - 1]
        images[0] |= sb[0]
        images[1] |= sb[1]
        images[2] |= sb[2]
    return tuple(images)


def _canonical(mask, images):
    """Canonical transposition-table key of a position: the smallest of the
    mask and its three mirror images [BK12]. Returns (key, t) where t = 0
    means the mask itself is canonical and t = 1..3 names the symmetry that
    maps the position onto its canonical form (needed to translate a stored
    best move back into this position's coordinates)."""
    key, t = mask, 0
    i0, i1, i2 = images
    if i0 < key:
        key, t = i0, 1
    if i1 < key:
        key, t = i1, 2
    if i2 < key:
        key, t = i2, 3
    return key, t


def _map_edge(e, t):
    """Edge e under symmetry t (t = 0: unchanged). Every symmetry used here
    is its own inverse, so the same call maps a move into the canonical
    frame and back out of it."""
    return e if t == 0 or e is None else SYM_PERMS[t - 1][e]

try:
    _popcount = int.bit_count            # Python >= 3.10
except AttributeError:                   # pragma: no cover
    def _popcount(x):
        return bin(x).count('1')


def create_initial_board():
    """Returns a fresh ROWSxCOLS grid: dots at (even, even) cells, every
    line slot and every box empty."""
    board = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
    for r in range(0, ROWS, 2):
        for c in range(0, COLS, 2):
            board[r][c] = DOT
    return board


def other_player(p):
    return PLAYER_Y if p == PLAYER_X else PLAYER_X


def copy_board(board):
    return [row[:] for row in board]


def count_boxes(board, player):
    return sum(1 for (r, c) in BOX_COORDS if board[r][c] == player)


def count_undrawn(board):
    return sum(1 for (r, c) in EDGE_COORDS if board[r][c] == EMPTY)


def get_valid_moves(board):
    """Returns the list of legal (row, col) moves: every undrawn line slot.
    (Dots and Boxes is impartial -- both players always have exactly the
    same legal moves.)"""
    return [(r, c) for (r, c) in EDGE_COORDS if board[r][c] == EMPTY]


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


def is_valid_move(board, move):
    """A move is a (row, col) pair naming an undrawn line slot, i.e. an
    in-range cell with (row + col) odd that is still ''."""
    normalized = _normalize_move(move)
    if normalized is None:
        return False
    r, c = normalized
    if not (0 <= r < ROWS and 0 <= c < COLS):
        return False
    if (r + c) % 2 != 1:
        return False   # a dot or a box, not a line slot
    return board[r][c] == EMPTY


def _box_complete(board, br, bc):
    return (board[br - 1][bc] != EMPTY and board[br + 1][bc] != EMPTY
            and board[br][bc - 1] != EMPTY and board[br][bc + 1] != EMPTY)


def apply_move(board, move, player):
    """Draws the line at `move` and awards every box it completes to
    `player`. Mutates `board` in place. Returns the number of boxes
    completed (0, 1 or 2) -- if non-zero, `player` moves again."""
    r, c = move
    board[r][c] = H_LINE if r % 2 == 0 else V_LINE
    completed = 0
    for (br, bc) in _adjacent_box_coords(r, c):
        if board[br][bc] == EMPTY and _box_complete(board, br, bc):
            board[br][bc] = player
            completed += 1
    return completed


def determine_winner(board):
    """Called once every line has been drawn. Whoever claimed more boxes
    wins; equal counts is a draw."""
    x_count = count_boxes(board, PLAYER_X)
    y_count = count_boxes(board, PLAYER_Y)
    if x_count > y_count:
        return PLAYER_X
    if y_count > x_count:
        return PLAYER_Y
    return 'draw'


def board_to_mask(board):
    """Bitmask of drawn lines (bit e set <=> EDGE_COORDS[e] is drawn)."""
    mask = 0
    for e, (r, c) in enumerate(EDGE_COORDS):
        if board[r][c] != EMPTY:
            mask |= 1 << e
    return mask


# ---------------------------------------------------------------------------
# Position analysis on the bitmask representation
# ---------------------------------------------------------------------------
# Terminology [Ber00, BCG03, BK12]:
#   * a box's "count" is how many of its 4 sides are drawn; a box with 3
#     sides drawn is *capturable*;
#   * a *safe* move draws a line that does not give the opponent a box
#     (it doesn't draw any box's 3rd side);
#   * a *chain* is a path of boxes that each have exactly 2 sides drawn,
#     linked through their undrawn sides; it is *long* if it has >= 3
#     boxes; a *loop* is a closed cycle of such boxes (always >= 4 boxes
#     and of even length on a square grid [BC14]);
#   * a *loony endgame* is one where every move gives boxes away; it is
#     *simple* when it consists solely of isolated chains and loops.

def _box_counts(mask):
    return [_popcount(mask & bm) for bm in BOX_MASKS]


def _other_box(e, b):
    a, c = EDGE_PAIR[e]
    return c if a == b else a


def _lowest_edge(bits):
    return (bits & -bits).bit_length() - 1


def _completed_by(e, counts):
    """Number of boxes the move `e` completes, given current box counts."""
    k = 0
    for b in EDGE_BOXES[e]:
        if counts[b] == 3:
            k += 1
    return k


def _capture_moves(mask, counts):
    """
    Move generation for positions containing capturable boxes, implementing
    the chain rules of [BK12] (proved in [Ber00]):

      * If some capturable box can be taken WITHOUT making another box
        capturable (its missing side touches the rim, a box that is not
        2-sided, or another capturable box -- a double-cross), taking it
        is provably optimal: returns ([that move], True) -- a *forced*
        move that the search does not even branch on.
      * Otherwise every capturable box sits at the open end of a chain.
        The only possibly-optimal options are "keep capturing" (draw the
        box's missing side) or decline with the all-but-two trick, i.e.
        leave a hard-hearted handout -- which is only meaningful when
        exactly two boxes of a half-open chain remain, or exactly four
        of a closed chain (opened loop) remain [BK12]. Returns
        (candidate moves, False).

    Returns None when no box is capturable.
    """
    takes = []
    declines = []
    for b in range(NUM_BOXES):
        if counts[b] != 3:
            continue
        e = _lowest_edge(BOX_MASKS[b] & ~mask)
        n = _other_box(e, b)
        if n < 0 or counts[n] != 2:
            return [e], True
        takes.append(e)
        # n is the next box of the chain; e2 is the chain's continuation.
        e2 = _lowest_edge(BOX_MASKS[n] & ~mask & ~(1 << e))
        m = _other_box(e2, n)
        if m < 0 or counts[m] < 2:
            # Exactly two boxes (b, n) left in a half-open chain: drawing
            # e2 leaves them both as a hard-hearted handout.
            declines.append(e2)
        elif counts[m] == 2:
            # Closed chain of exactly four (b, n, m, p with p capturable):
            # drawing the middle line e2 leaves two hard-hearted handouts.
            e3 = _lowest_edge(BOX_MASKS[m] & ~mask & ~(1 << e2))
            p = _other_box(e3, m)
            if p >= 0 and counts[p] == 3:
                declines.append(e2)
        # counts[m] == 3: closed 3-chain -> capturing everything is optimal.
    if not takes:
        return None
    moves = []
    for e in takes + declines:
        if e not in moves:
            moves.append(e)
    return moves, False


def _components(mask, counts):
    """
    Decomposes the boxes that have exactly 2 sides drawn into chains and
    loops. Returns (chain_lengths, loop_lengths, box_to_component_size).
    A component is a loop iff none of its undrawn sides leads outside the
    component (to the rim or to a box that isn't 2-sided).
    """
    comp_size = [0] * NUM_BOXES
    seen = [False] * NUM_BOXES
    chains = []
    loops = []
    for start in range(NUM_BOXES):
        if counts[start] != 2 or seen[start]:
            continue
        seen[start] = True
        stack = [start]
        members = []
        exits = 0
        while stack:
            x = stack.pop()
            members.append(x)
            free = BOX_MASKS[x] & ~mask
            while free:
                lsb = free & -free
                free ^= lsb
                y = _other_box(lsb.bit_length() - 1, x)
                if y >= 0 and counts[y] == 2:
                    if not seen[y]:
                        seen[y] = True
                        stack.append(y)
                else:
                    exits += 1
        size = len(members)
        for x in members:
            comp_size[x] = size
        if exits == 0:
            loops.append(size)
        else:
            chains.append(size)
    return chains, loops, comp_size


# ---------------------------------------------------------------------------
# Exact values of simple loony endgames  [Ber00, BC14]
# ---------------------------------------------------------------------------
# In a position where every unclaimed box has exactly two sides drawn, the
# board is a disjoint union of chains and loops and every move opens one of
# them. Using the convention of [BC14] -- v(G) is the net number of boxes
# won from G onward by the player who has JUST moved (i.e. NOT the player
# to move), assuming optimal play -- the player to move chooses which
# component Z to open and the opponent chooses how to respond:
#
#   long chain, n >= 3 : v(G; Z) = n - 2 + |v(G\Z) - 2|   [BC14, Sec. 5]
#       (take all n and move first in the rest, or take n-2 and hand
#        back 2 with the all-but-two trick, keeping control)
#   loop, n >= 4       : v(G; Z) = n - 4 + |v(G\Z) - 4|   [BC14, Sec. 5]
#       (take all, or take n-4 and leave the all-but-four handouts)
#   short chain, n<=2  : v(G; Z) = n - v(G\Z)
#       (the opener offers a 1-chain, or a 2-chain as a hard-hearted
#        handout [Ber00], which can only be taken; a half-hearted handout
#        would give the opponent the extra option of declining, so it is
#        never better for the opener)
#   v(G) = min over components Z of v(G; Z);  v(empty) = 0.
#
# Components are summarised as sorted tuples of lengths, so the memo table
# stays tiny (there are few multisets of chain/loop lengths on 20 boxes).

_LOONY_MEMO = {}


def _loony_value(chains, loops):
    """v(G) of [BC14] for the simple loony endgame G = chains + loops
    (both sorted tuples of lengths). The player TO MOVE nets -v(G)."""
    key = (chains, loops)
    cached = _LOONY_MEMO.get(key)
    if cached is not None:
        return cached
    if not chains and not loops:
        return 0
    best = None
    prev = None
    for i, n in enumerate(chains):
        if n == prev:
            continue          # opening an equal-length chain is identical
        prev = n
        rest = _loony_value(chains[:i] + chains[i + 1:], loops)
        val = (n - 2 + abs(rest - 2)) if n >= 3 else (n - rest)
        if best is None or val < best:
            best = val
    prev = None
    for i, n in enumerate(loops):
        if n == prev:
            continue
        prev = n
        rest = _loony_value(chains, loops[:i] + loops[i + 1:])
        val = n - 4 + abs(rest - 4)
        if best is None or val < best:
            best = val
    _LOONY_MEMO[key] = best
    return best


# ---------------------------------------------------------------------------
# Static evaluation (used at the search depth cutoff on non-terminal leaves)
# ---------------------------------------------------------------------------
# THE LONG CHAIN RULE [Ber00, ch. "The Long Chain Rule"; BCG03 ch. 16]:
# whoever is forced to open the first long chain usually loses, and the
# player who keeps *control* to the end is the one who plays the LAST turn
# of the game. Berlekamp's turn-counting argument makes this computable:
# every turn ends with a move that completes no box, except the very last
# turn, so from any position
#
#     turns_left = (non-completing moves left) + 1
#                = (lines_left - boxes_left + doublecrosses_left) + 1
#
# (each box is completed by exactly one move, except that a double-cross
# completes two boxes with one move). The player to move plays turns 1, 3,
# 5, ... of the remainder, so they play the last turn iff turns_left is
# odd. In a well-played endgame with k long chains the controller declines
# every long chain except the last one, producing k - 1 double-crosses
# (loops produce two each, which doesn't change parity). Hence the player
# to move is predicted to end up in control iff
#
#     lines_left - boxes_left + 1 + (k - 1)   is odd.
#
# (On the empty 4x7-dot board this reads 45 - 18 + k = 27 + k odd, i.e. the
# first player wants an EVEN number of long chains -- the same result as
# Berlekamp's "dots + long chains should be even for the first player"
# with 28 dots.) The size of the prize is estimated by the *controlled
# value* of the long chains and loops formed so far [Ber00; BC14 Sec. 3]:
#     cv = sum(c - 4 over long chains) + sum(l - 8 over loops) + tb
# where the terminal bonus tb is 4 if there is a chain of length >= 4 or
# there are no loops, 8 if there are loops but no long chains, and 6 if all
# long chains are 3-chains and loops exist. When cv < 2 the controller
# does better by giving up control and only nets a box or two ([BC14]
# Theorem 10/12), so the magnitude is floored at 1.

def _static_eval(mask, counts, chains, loops):
    """Heuristic margin (in boxes) still to be won by the player to move,
    for a position at the search cutoff that is not yet a simple loony
    endgame. Positive favours the player to move."""
    long_chains = [c for c in chains if c >= 3]
    k = len(long_chains)
    n_loops = len(loops)
    if k == 0 and n_loops == 0:
        return 0.0   # no long structure yet: control is not decided

    lines_left = NUM_EDGES - _popcount(mask)
    boxes_left = sum(1 for c in counts if c < 4)
    doublecross_parity = (k - 1) & 1 if k else 0
    mover_in_control = ((lines_left - boxes_left + 1 + doublecross_parity) & 1) == 1

    fcv = sum(c - 4 for c in long_chains) + sum(l - 8 for l in loops)
    if k and (n_loops == 0 or max(long_chains) >= 4):
        tb = 4
    elif not k:
        tb = 8
    else:
        tb = 6
    magnitude = max(fcv + tb, 1)
    return float(magnitude if mover_in_control else -magnitude)


# ---------------------------------------------------------------------------
# Negamax search with alpha-beta pruning, transposition table, iterative
# deepening and a node budget (the "exponential growth cutoff").
# ---------------------------------------------------------------------------
# Values are the margin of the REMAINING boxes that the player to move will
# win (their future boxes minus the opponent's) -- [BK12]'s "unscored
# state" formulation, which makes values independent of the score so far
# and lets one transposition-table entry serve both players. Because
# completing a box keeps the turn, a capturing move of k boxes is scored
# as  k + value(child)  (same player still to move), while a
# non-capturing move is scored as  -value(child)  (standard negamax).

# Two-bound transposition table [BK12, "Transposition Tables"]: instead of
# one value plus an exact / lower-bound / upper-bound flag, every entry keeps
# BOTH a lower and an upper bound on the position's value. Barker & Korf
# report that storing two bounds was noticeably more effective than one
# value and a flag: when a position is searched once with a window that
# fails high and once with one that fails low, both facts survive and later
# visits can often be cut off (or their window narrowed) from the stored
# interval alone. Entries are (depth, lower, upper, best_move), keyed on the
# position's symmetry-reduced canonical form (see _canonical()), with
# best_move stored in that canonical frame.
_NEG_INF = -float('inf')
_POS_INF = float('inf')

# Search limits. Each node here is much cheaper than an Othello node (a
# position is one integer bitmask and forced captures cost no depth), so a
# deeper search and a larger budget than the Othello evaluator's (5 / 8,000)
# fit in a similar per-match time. Re-measured on this 4x7-dot board
# (pure CPython on a 2-core cloud machine; 40-game matches = 20 random
# 8-line openings, each played with both colours; margins in boxes per game
# against the (8, 20,000, 26) setting):
#     depth  budget   exact@   avg time/move   margin
#       6     8,000     26        ~45 ms        -1.85
#       8    20,000     26       ~110 ms         0.0  (reference)
#      10    50,000     26       ~250 ms        +1.25  <- default
#      12   100,000     26       ~415 ms        +2.70
# The default keeps roughly the 5x6 evaluator's per-move cost (~260 ms).
# Raise them for a stronger (slower) evaluator, lower them for a quicker one;
# on this board search depth is what buys strength (see below).
MAX_SEARCH_DEPTH = 10
NODE_BUDGET = 50_000         # per iterative-deepening depth
# Once this many lines (or fewer) remain undrawn, the depth limit is raised
# to the number of remaining lines so the rest of the game is searched
# exactly (the analogue of the Othello evaluator's "empties + 2" endgame
# extension -- no slack is needed here since every move draws a line).
# Raised from the 5x6 evaluator's 20: on 4x7-dot game positions an exact
# solve from 26 lines left takes a median ~23,000 nodes (~0.1 s, worst of
# 8 samples ~174,000), from 28 lines ~200,000 nodes, and from 30 lines it
# exceeds 400,000, so 26 is the largest value that usually fits the budget.
# (An over-budget exact iteration is discarded, so a larger value is safe
# but wastes time.)
#
# What the [BK12] table upgrades are worth, measured on this board: in
# play at the default limits, this engine vs the 5x6 evaluator's engine
# (same limits, same exact@ 26) scored -0.05 boxes/game (16 W / 9 D /
# 15 L over 40 games), and exact@ 26 vs exact@ 20 scored +0.05 -- both
# within noise. Their benefit is in exact solving, which they make
# cheaper: the full 3 x 3-box solve needs 3.5x fewer nodes (see
# BUILT-IN EVALUATOR ALGORITHM in the module docstring).
ENDGAME_EXACT_LINES = 26


def _order_quiet_moves(mask, counts, comp_size, tt_move):
    """Non-capturing moves in [BK12]'s order: safe moves radiating out
    from the centre first, then moves that give boxes away, smallest
    sacrifice first (cf. [BC14] Cor. 3: opening the smallest component is
    always among the optimal loony moves). Corner-twin lines are skipped
    (corner-edge symmetry, [BK12])."""
    safe = []
    unsafe = []
    for e in EDGE_ORDER:
        if (mask >> e) & 1:
            continue
        twin = CORNER_TWIN.get(e)
        if twin is not None and not (mask >> twin) & 1:
            continue
        given = 0
        for b in EDGE_BOXES[e]:
            if counts[b] == 2:
                given += comp_size[b]
        if given:
            unsafe.append((given, e))
        else:
            safe.append(e)
    unsafe.sort()
    moves = safe + [e for _, e in unsafe]
    if tt_move is not None and tt_move in moves and moves[0] != tt_move:
        moves.remove(tt_move)
        moves.insert(0, tt_move)
    return moves


def _child_images(images, e):
    """Mirror images of the position after drawing edge e."""
    sb = SYM_EDGE_BITS[e]
    return (images[0] | sb[0], images[1] | sb[1], images[2] | sb[2])


def _negamax(mask, images, depth, alpha, beta, nodes, tt, is_root=False):
    """Negamax value (margin of the remaining boxes for the player to move)
    and best edge of the position `mask`, whose three mirror images are
    `images` (kept up to date incrementally for the symmetric table key)."""
    nodes[0] += 1

    if mask == FULL_MASK:
        return 0, None

    counts = _box_counts(mask)
    captures = _capture_moves(mask, counts)

    if captures is not None:
        moves, forced = captures
        if forced:
            # Provably optimal single capture: no branching, no depth cost.
            e = moves[0]
            k = _completed_by(e, counts)
            value, _ = _negamax(mask | (1 << e), _child_images(images, e),
                                depth, alpha - k, beta - k, nodes, tt)
            return k + value, e
        # Capture-or-handout decision: always resolved, even past the
        # depth cutoff (quiescence), so no leaf is scored mid-capture.
    else:
        chains, loops, comp_size = _components(mask, counts)
        if not is_root and 0 not in counts and 1 not in counts:
            # Every unclaimed box is 2-sided: a simple loony endgame,
            # scored exactly [BC14; All19].
            return -_loony_value(tuple(sorted(chains)), tuple(sorted(loops))), None
        if depth <= 0:
            return _static_eval(mask, counts, chains, loops), None
        moves = None

    # Impartial table [BK12]: no side-to-move in the key, and one entry
    # serves all (up to 4) mirror images of the position.
    key, sym = _canonical(mask, images)
    tt_hit = tt.get(key)
    tt_move = None
    if tt_hit is not None:
        tt_depth, lower, upper, stored_move = tt_hit
        tt_move = _map_edge(stored_move, sym)
        if tt_depth >= depth:
            if lower >= beta:
                return lower, tt_move
            if upper <= alpha:
                return upper, tt_move
            if lower == upper:
                return lower, tt_move
            if lower > alpha:
                alpha = lower
            if upper < beta:
                beta = upper

    if moves is None:
        moves = _order_quiet_moves(mask, counts, comp_size, tt_move)
    elif tt_move is not None and tt_move in moves and moves[0] != tt_move:
        moves = [tt_move] + [m for m in moves if m != tt_move]

    original_alpha = alpha
    original_beta = beta
    best_value = _NEG_INF
    best_move = moves[0]

    for e in moves:
        k = _completed_by(e, counts)
        child = mask | (1 << e)
        child_images = _child_images(images, e)
        if k:
            child_value, _ = _negamax(child, child_images, depth - 1,
                                      alpha - k, beta - k, nodes, tt)
            value = k + child_value
        else:
            child_value, _ = _negamax(child, child_images, depth - 1,
                                      -beta, -alpha, nodes, tt)
            value = -child_value
        if value > best_value:
            best_value = value
            best_move = e
        if best_value > alpha:
            alpha = best_value
        if alpha >= beta or nodes[0] > NODE_BUDGET:
            break  # alpha-beta pruning + node budget cap

    # Turn the result into bounds [BK12]: failing low proves only an upper
    # bound, failing high only a lower bound, anything in between is exact.
    if best_value <= original_alpha:
        lower, upper = _NEG_INF, best_value
    elif best_value >= original_beta:
        lower, upper = best_value, _POS_INF
    else:
        lower = upper = best_value
    if tt_hit is not None and tt_hit[0] == depth:
        # Same search depth as the stored entry: keep both facts.
        merged_lower = max(lower, tt_hit[1])
        merged_upper = min(upper, tt_hit[2])
        if merged_lower <= merged_upper:
            lower, upper = merged_lower, merged_upper
    tt[key] = (depth, lower, upper, _map_edge(best_move, sym))

    return best_value, best_move


def _search_best_move(board):
    """Returns the (row, col) line the engine judges strongest for the
    player to move (the engine is side-agnostic: Dots and Boxes is
    impartial and values are margins of the remaining boxes), using
    iterative deepening up to MAX_SEARCH_DEPTH -- or to the end of the
    game once at most ENDGAME_EXACT_LINES lines remain -- with each
    depth iteration capped at NODE_BUDGET nodes. An iteration that runs
    out of budget is discarded and the previous depth's move is kept."""
    mask = board_to_mask(board)
    if mask == FULL_MASK:
        return None
    lines_left = NUM_EDGES - _popcount(mask)
    if lines_left == 1:
        return EDGE_COORDS[_lowest_edge(FULL_MASK & ~mask)]

    counts = _box_counts(mask)
    captures = _capture_moves(mask, counts)
    if captures is not None and captures[1]:
        return EDGE_COORDS[captures[0][0]]   # provably optimal capture

    depth_limit = (MAX_SEARCH_DEPTH if lines_left > ENDGAME_EXACT_LINES
                   else lines_left)

    images = _sym_images(mask)
    tt = {}
    best_move = None
    for depth in range(1, depth_limit + 1):
        nodes = [0]
        _, move = _negamax(mask, images, depth, _NEG_INF, _POS_INF,
                           nodes, tt, is_root=True)
        if nodes[0] > NODE_BUDGET and best_move is not None:
            break   # incomplete iteration: keep the last complete answer
        if move is not None:
            best_move = move
        if nodes[0] > NODE_BUDGET:
            break

    if best_move is None:
        best_move = _lowest_edge(FULL_MASK & ~mask)
    return EDGE_COORDS[best_move]


def make_best_heuristic(accuracy):
    """
    Returns a best_heuristic function that plays the engine's chosen move
    with probability `accuracy`, and a uniformly random legal move
    otherwise. The built-in evaluator always plays as 'Y'.
    """
    def best_heuristic(board):
        moves = get_valid_moves(board)
        if not moves:
            return None

        if random.random() >= accuracy:
            return random.choice(moves)

        move = _search_best_move(board)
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
    A player that returns an invalid move forfeits the match. A player
    who completes at least one box with their line moves again (per the
    rules of Dots and Boxes); otherwise the turn passes. The game ends
    when every line has been drawn and the player with more boxes wins.
    """
    board = create_initial_board()
    controllers = {PLAYER_X: test_taker_heuristic, PLAYER_Y: evaluator_heuristic}
    current = starting_symbol
    lines_left = NUM_EDGES

    while lines_left > 0:
        move = _safe_call(controllers[current], board)

        if not is_valid_move(board, move):
            # Invalid / missing move -> forfeit
            return other_player(current)

        completed = apply_move(board, _normalize_move(move), current)
        lines_left -= 1
        if completed == 0:
            current = other_player(current)

    return determine_winner(board)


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
        'game': 'dots_and_boxes_4x7',
        'dot_rows': DOT_ROWS,
        'dot_cols': DOT_COLS,
        'matches_per_level': [matches_for_accuracy(a) for a in ACCURACY_LEVELS],
        'accuracy_levels': ACCURACY_LEVELS,
        'max_search_depth': MAX_SEARCH_DEPTH,
        'node_budget': NODE_BUDGET,
        'endgame_exact_lines': ENDGAME_EXACT_LINES,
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
