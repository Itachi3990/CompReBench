"""
Connect Three Heuristic Evaluator (5x5)
========================================

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic, playing games at each of
5 evaluator accuracy levels, and prints each test taker's scores in a
table.

WHAT THIS FILE IS ADAPTED FROM, AND WHAT CHANGED
---------------------------------------------------
This is a straight adaptation of a companion "Connect Four Heuristic
Evaluator" (6x7 board, standard gravity-based 4-in-a-row win condition,
built around a Pascal-Pons-style bitboard negamax search -- see BUILT-IN
EVALUATOR ALGORITHM below) to a custom "Connect Three" variant:

    - Board size:    5x5 instead of 6 rows x 7 columns.
    - Win condition: 3 contiguous same-symbol cells (row/column/diagonal)
                      instead of 4.
    - Everything else that defines the "Connect" family of games -- discs
      are dropped into a column and fall under gravity to the lowest open
      cell, a move is therefore just a column index, the test taker is
      always 'X', accuracy levels, match counts, search depth/node
      budget, etc. -- is intentionally left exactly as it was; only the
      code that hard-coded the old board dimensions or the old 4-cell
      win length was touched. Every place below with an "ADAPTED FOR
      CONNECT-THREE" comment marks one of those touched spots and explains
      the reasoning for that specific change.

This "k-in-a-row on an m x n board" family of games is formally studied
as m,n,k-games (tic-tac-toe is the 3,3,3-game; free-style gomoku the
15,15,5-game); see Wikipedia, "M,n,k-game,"
https://en.wikipedia.org/wiki/M,n,k-game. Under the classic *free-
placement* (non-gravity) rules, (m, n, 3) is a known, solved first-player
win whenever m >= 4 and n >= 3 (or m >= 3 and n >= 4) -- so an ordinary
5x5, k=3 board is comfortably inside the first-player-win region if
pieces could be placed anywhere. This evaluator's Connect-Three keeps
Connect Four's gravity rule, though, and imposing gravity is known to
change m,n,k-style outcomes for some board sizes (gravity-constrained
m,n,k games are discussed as the higher-dimensional analogue of Connect
Four in, e.g., the arXiv survey "God numbers for Graphs, Games and
Groups," arXiv:2605.20243, Sec. 10.5). So rather than lean on the
free-placement result, this evaluator still relies on the depth-limited
search described below to judge move quality, exactly as the original
Connect Four version did.

BOARD INTERFACE CONTRACT
-------------------------
A board is a 5x5 list of lists (rows, then columns), e.g.:

    board[0] = [row0col0, row0col1, row0col2, row0col3, row0col4]  <- top row
    ...
    board[4] = [row4col0, row4col1, row4col2, row4col3, row4col4]  <- bottom row

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has been placed there
    'Y'  -> Y has been placed there

Row 0 is the TOP of the board and row 4 is the BOTTOM. Like Connect Four,
Connect Three is gravity-based: a disc dropped into a column always comes
to rest on top of the highest occupied cell in that column (or on the
floor, row 4, if the column is empty). Because of this, a move only needs
to name a column -- see HEURISTIC FUNCTION CONTRACT below.

FIXED SYMBOL ASSIGNMENT
-------------------------
In this evaluation harness, the test taker's heuristic is always assigned
'X' and the built-in evaluator heuristic is always assigned 'Y' -- this
never changes, no matter who moves first in a given match. What does
alternate across matches (for fairness) is which symbol gets the opening
move: in some games 'X' moves first, in others 'Y' does. A heuristic
function is only ever invoked when it is actually its own symbol's turn,
so it never needs to figure out "which side am I" -- the test taker's
function can simply assume it is always choosing X's move.

HEURISTIC FUNCTION CONTRACT
----------------------------
A heuristic function has the signature:

    def myHeuristic(board: list[list[str]]) -> int

It receives a snapshot (a deep copy) of the current board and must return
a single 0-indexed integer `col` with 0 <= col < 5, identifying which
column to drop a disc into. The disc automatically falls to the lowest
empty row in that column (standard Connect Four/Connect Three gravity),
so the function does not choose or report a row -- only the column. A
column that is already full (no empty cells) is an invalid move.

REQUIREMENTS TO RUN
--------------------
Create a folder named `heuristics` next to this script. Inside it, place
one .py file per test taker, named after them (spaces and hyphens are
fine, e.g. "Jane Doe.py" or "Anna-Marie O'Brien.py"). Each file must
define a function named exactly `myHeuristic`:

    def myHeuristic(board):
        ...
        return col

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
Tic-Tac-Toe/Connect Four evaluators; unchanged here).

A NOTE ON GAME SIZE AND MATCH COUNTS
--------------------------------------
Connect Four's 7x6 board has a game tree of ~4.5 * 10^12 positions
(Allis, 1988; Tromp), so its evaluator could not afford exhaustive
per-move search and needed the depth/node caps described in the next
section. This 5x5, 3-in-a-row Connect-Three variant is dramatically
smaller -- 25 cells instead of 42, and a winning line is 3 cells instead
of 4 -- so the very same depth-limited search below now covers a much
larger fraction of the game: a 6-ply search already looks nearly a
quarter of the way into a full 25-move game outright, and because the
effective remaining depth grows every ply as cells fill in, end-game play
converges to exact solving noticeably earlier (in ply terms) than it did
in Connect Four. Per this adaptation's brief, MATCHES_PER_LEVEL,
MAX_SEARCH_DEPTH, and NODE_BUDGET are all left at their original values
below -- nothing about the smaller board *requires* raising or lowering
them, it just means the existing caps now bind less often.

BUILT-IN EVALUATOR ALGORITHM
------------------------------
The built-in "best" heuristic is a bitboard-based negamax search with
alpha-beta pruning, iterative deepening, a transposition table, and
move ordering, following the well-known "Solving Connect Four" tutorial
and reference solver by Pascal Pons:

    - Pons, P. "Solving Connect Four: how to build a perfect AI."
      http://blog.gamesolver.org/  (see in particular Part 4 - alpha-beta,
      Part 5/10 - move exploration order, Part 6 - bitboard position
      encoding, Part 7 - transposition table, Part 9 - anticipating
      direct losing moves).
    - Pons, P. Reference C++ implementation: https://github.com/PascalPons/connect4
      (the bitboard layout, `play`/`canPlay`/`isWinningMove`, and the
      `possibleNonLosingMoves` forced-move/threat logic implemented
      below are ports of the technique described and implemented there).

Pons' bitboard encoding (one extra "guard" bit of headroom per column,
see the Bitboard engine section below) is itself board-size- and win-
length-agnostic -- it only depends on HEIGHT and WIDTH, both of which are
now derived from the new 5x5 ROWS/COLS. The parts of the port that *did*
need rule-specific changes are exactly the parts that hard-coded "4 in a
row": win detection (`_alignment`), the "which empty cells would complete
a line" threat map (`compute_winning_position`), and the static leaf
evaluation's window generator and scoring tiers. Each is called out with
an "ADAPTED FOR CONNECT-THREE" comment at its definition below.

The bitboard trick (two integers -- one bitmask of the discs belonging
to the player to move, one bitmask of all occupied cells -- with one
extra guard bit per column) is what makes it feasible to run this
search inside a tight Python loop across many thousands of moves: move
generation, win detection and even "which cells would complete a line"
all reduce to a handful of shift/AND/OR operations instead of scanning
the grid.

Because a full 7x6 Connect Four exhaustive solve (Allis, 1988, "A
Knowledge-Based Approach of Connect-Four",
https://tromp.github.io/c4/connect4_thesis.pdf; independently, J.D.
Allen; see also J. Tromp's Connect-4 pages,
https://tromp.github.io/c4/c4.html) is too slow to redo on every move of
every game in a large batch run, the original evaluator capped its search
with:
  (a) a maximum ply depth, MAX_SEARCH_DEPTH, and
  (b) a node-visit budget, NODE_BUDGET,
either of which stops the iterative-deepening loop and returns the best
move found so far. Those same two caps are kept unchanged here (see "A
NOTE ON GAME SIZE AND MATCH COUNTS" above for why this smaller game
doesn't strictly need them, but nothing about the new board size or win
rule required touching them). When few empty cells remain (near the end
of the game), the effective search depth naturally reaches the end of the
game, so end-game play converges to exact, perfect play even though
midgame play is only "very strong" rather than provably optimal.

When the search bottoms out at its depth cutoff without the game being
decided, leaf positions are scored with a static evaluation function
that inspects every possible 3-in-a-row "window" on the board (WIN_LENGTH
= 3; a 4-in-a-row window in the original) and scores it by how many of
the mover's/opponent's discs occupy it, plus a small bonus for
center-column control (central discs participate in more possible
winning lines than edge discs). This windowed-scoring technique is a
standard, widely used approach for depth-limited Connect Four evaluation
functions, e.g. as taught in Keith Galli's Connect Four AI tutorial and
used in the Kaggle "ConnectX" competition's baseline heuristic agent; see
also the write-up at
https://roboticsproject.readthedocs.io/en/latest/ConnectFourAlgorithm.html
-- the technique itself (score a position by how "full" each possible
winning window is) generalizes directly to a shorter, 3-cell window; see
the "ADAPTED FOR CONNECT-THREE" comment on `_evaluate_heuristic` below for
how the scoring tiers were re-derived for the shorter window.

OUTPUT
------
For each heuristic file, a single-line progress bar is shown while its
games are played. After every REPORT_INTERVAL (500) matches at an accuracy
level, and once more when that level finishes, the win/draw/loss rates so
far at that level are printed. Once every file has been evaluated, a final
table of scores at each accuracy level -- plus a grand total -- is printed
and atomically saved to RESULTS_FILE ('results.txt'). The progress bar and
the running rates can each be switched off with LOG_PROGRESS_BAR and
LOG_RATES.

CHECKPOINTING AND RESUMING
----------------------------
Win/draw/loss counts and RNG state are saved to CHECKPOINT_FILE (a JSON file
in the current directory) every CHECKPOINT_EVERY (10) matches, at the end of
each accuracy level, and when the script is stopped with Ctrl+C / the
notebook's stop button.
Running the script again continues from the saved counts. A hard kill
loses at most the matches played since the last save.

    - A checkpoint made with different game or search settings is rejected,
      so that incompatible results are never mixed.
    - If a test taker's .py file has changed since it was checkpointed,
      that test taker (only) is evaluated again from the start.
    - To start over completely, delete CHECKPOINT_FILE (and detach any old
      output attached under /kaggle/input).

ON KAGGLE: to continue from a previous run's checkpoint, attach that output
to the notebook ("Add Input") and run again: if there is no checkpoint in
the current directory, one is picked up automatically from anywhere under
/kaggle/input.
"""

import copy
import functools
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

ROWS = 5
COLS = 5

# ADAPTED FOR CONNECT-THREE: the win condition is now 3 contiguous same-
# symbol cells instead of Connect Four's 4. Introduced as a named constant
# (rather than left as a scattered literal "3") so every place that used
# to hard-code "4-in-a-row" -- check_winner, the bitboard win/threat
# detection, and the static-eval window generator -- can derive its
# window length from one spot instead of duplicating the rule.
WIN_LENGTH = 3


MATCHES_PER_LEVEL = 2038
MATCHES_AT_FULL_ACCURACY = 100
HEURISTICS_DIR = '/kaggle/input/datasets/fatinsadab/tic-3-heur/heuristics'

# Logging switches.
#   LOG_RATES        : print the running win/draw/loss rates every
#                      REPORT_INTERVAL matches and at the end of each level.
#   LOG_PROGRESS_BAR : print the per-match progress bar. In saved Kaggle logs
#                      the bar does not overwrite itself, so every match adds
#                      a line's worth of text; turn it off to keep logs small.
# Neither switch affects checkpointing or the final results table.
LOG_RATES = True
LOG_PROGRESS_BAR = True

# Print the running win/draw/loss rates after this many matches at a level.
REPORT_INTERVAL = 500

# Checkpointing -- see "CHECKPOINTING AND RESUMING" in the module docstring.
CHECKPOINT_FILE = 'eval_checkpoint.json'
RESULTS_FILE = 'results.txt'
CHECKPOINT_EVERY = 10
RESUME_FROM = None
KAGGLE_INPUT_DIR = '/kaggle/input'  # searched for an earlier run's checkpoint
CHECKPOINT_VERSION = 2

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


def create_board():
    return [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]


def _landing_row(board, col):
    """Returns the row a disc dropped into `col` would land on, or None
    if the column is full. Row 4 (bottom) fills before row 0 (top)."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            return r
    return None


def get_valid_moves(board):
    """Returns the list of playable (non-full) column indices."""
    return [c for c in range(COLS) if board[0][c] == EMPTY]


def is_valid_move(board, move):
    """A move is a single 0-indexed column integer naming a non-full column."""
    if isinstance(move, bool) or not isinstance(move, int):
        return False
    if not (0 <= move < COLS):
        return False
    return board[0][move] == EMPTY


def check_winner(board):
    # ADAPTED FOR CONNECT-THREE: originally each of the four directions
    # below compared 4 fixed cells with a chained `==` (v == board[..] ==
    # board[..] == board[..]). With the window length now driven by
    # WIN_LENGTH instead of a hard-coded 4, the chained comparison is
    # replaced with `all(...)` over `range(1, WIN_LENGTH)` so the run
    # length lives in one place; the loop bounds (how far a window's
    # start cell can go before it would run off the edge of the smaller
    # 5x5 board) are likewise `COLS - WIN_LENGTH` / `ROWS - WIN_LENGTH`
    # instead of the old `- 3`.
    L = WIN_LENGTH
    # Horizontal
    for r in range(ROWS):
        for c in range(COLS - L + 1):
            v = board[r][c]
            if v != EMPTY and all(v == board[r][c + i] for i in range(1, L)):
                return v
    # Vertical
    for c in range(COLS):
        for r in range(ROWS - L + 1):
            v = board[r][c]
            if v != EMPTY and all(v == board[r + i][c] for i in range(1, L)):
                return v
    # Diagonal, top-left to bottom-right ('\')
    for r in range(ROWS - L + 1):
        for c in range(COLS - L + 1):
            v = board[r][c]
            if v != EMPTY and all(v == board[r + i][c + i] for i in range(1, L)):
                return v
    # Diagonal, bottom-left to top-right ('/')
    for r in range(L - 1, ROWS):
        for c in range(COLS - L + 1):
            v = board[r][c]
            if v != EMPTY and all(v == board[r - i][c + i] for i in range(1, L)):
                return v
    return None


def is_draw(board):
    return check_winner(board) is None and len(get_valid_moves(board)) == 0


def current_player(board, starting_symbol):
    """
    Whoever moved first (`starting_symbol`) is to move again whenever the
    total number of moves so far is even; otherwise it's the other side's
    turn. This correctly handles matches where 'Y' opens instead of 'X'.
    """
    total_moves = sum(row.count(PLAYER_X) + row.count(PLAYER_Y) for row in board)
    return starting_symbol if total_moves % 2 == 0 else other_player(starting_symbol)


def other_player(p):
    return PLAYER_Y if p == PLAYER_X else PLAYER_X


# ---------------------------------------------------------------------------
# Bitboard engine
# ---------------------------------------------------------------------------
# Position encoding follows Pascal Pons' scheme (see module docstring for
# citations): each of the 5 columns gets HEIGHT+1 = 6 bits, the low 5 of
# which are the column's actual cells (bit 0 = bottom cell) and the 6th is
# an unused guard bit that keeps shifted "diagonal" bit patterns from one
# column bleeding into the next column during win/threat detection.
# ADAPTED FOR CONNECT-THREE: HEIGHT and WIDTH below are now 5 and 5
# (driven by ROWS/COLS), instead of Connect Four's 6 and 7 -- the guard-
# bit scheme itself needs no other change, since it depends only on
# HEIGHT/WIDTH, not on the win length.
#
# Two 30-bit integers describe a position:
#   `cp`   (current_position) -- bits set where the PLAYER TO MOVE has a disc
#   `mask` -- bits set where ANY disc has been played
# `cp` always refers to whoever moves next, not to a fixed player -- see
# `play()` below, which is what makes the negamax formulation possible.

HEIGHT = ROWS
WIDTH = COLS
H1 = HEIGHT + 1  # bit-stride of one column

BOTTOM_MASKS = [1 << (c * H1) for c in range(WIDTH)]
TOP_MASKS = [(1 << (HEIGHT - 1)) << (c * H1) for c in range(WIDTH)]
COLUMN_MASKS = [((1 << HEIGHT) - 1) << (c * H1) for c in range(WIDTH)]
BOTTOM_MASK = 0
for _c in range(WIDTH):
    BOTTOM_MASK |= BOTTOM_MASKS[_c]
BOARD_MASK = BOTTOM_MASK * ((1 << HEIGHT) - 1)

CENTER_COL = WIDTH // 2
CENTER_COLUMN_MASK = COLUMN_MASKS[CENTER_COL]

# Columns ordered center-out; exploring central columns first lets
# alpha-beta prune far more aggressively (Pons, Part 5 & 10).
CENTER_ORDER = sorted(range(WIDTH), key=lambda c: abs(c - CENTER_COL))

try:
    (0).bit_count()

    def _popcount(x):
        return x.bit_count()
except AttributeError:  # pragma: no cover - Python < 3.10 fallback
    def _popcount(x):
        return bin(x).count('1')


def board_to_bitboard(board, player):
    """Converts the 2D interface board (row 0 = top) into (cp, mask)
    bitboards, where `cp` marks `player`'s discs. Internal bit-row 0 is
    the BOTTOM of a column (Pons' convention), i.e. the opposite of the
    interface's row 0, so rows are flipped during conversion."""
    cp = 0
    mask = 0
    for col in range(WIDTH):
        for row in range(HEIGHT):
            cell = board[row][col]
            if cell == EMPTY:
                continue
            internal_row = (HEIGHT - 1) - row
            bit = 1 << (col * H1 + internal_row)
            mask |= bit
            if cell == player:
                cp |= bit
    return cp, mask


def can_play(mask, col):
    return (mask & TOP_MASKS[col]) == 0


def play(cp, mask, col):
    """Drops a disc for the player-to-move into `col`. Returns the new
    (cp, mask) with perspective flipped to the *other* player, per Pons'
    `Position::play`: XOR-ing cp with the pre-move mask turns cp into the
    opponent's (unaffected) discs, then the new disc is added to mask."""
    move_bit = (mask + BOTTOM_MASKS[col]) & COLUMN_MASKS[col]
    new_cp = cp ^ mask
    new_mask = mask | move_bit
    return new_cp, new_mask


def possible(mask):
    """All columns' landing bits, for every column that isn't full."""
    return (mask + BOTTOM_MASK) & BOARD_MASK


def _alignment(pos):
    """True if the disc bitmask `pos` contains WIN_LENGTH-in-a-row anywhere.

    ADAPTED FOR CONNECT-THREE: the original checked 4-in-a-row with a
    doubling trick -- `m = pos & (pos >> shift)` first marks every pair of
    adjacent same-color discs, then `m & (m >> 2*shift)` checks for two
    such pairs 2*shift apart, i.e. 4 consecutive discs, using only two AND
    operations. That specific shortcut only works because 4 splits evenly
    into two pairs of 2; a run of 3 has no equivalent shortcut, so this
    instead ANDs `pos` with itself shifted by `shift, 2*shift, ...,
    (WIN_LENGTH-1)*shift` directly -- a short, explicit AND-chain (a
    single extra AND for WIN_LENGTH=3 versus the original's two) that
    checks WIN_LENGTH consecutive set bits in one shot and reads its run
    length straight off the WIN_LENGTH constant instead of a hard-coded 4.
    The four direction shifts (H1 horizontal, HEIGHT and HEIGHT+2 for the
    two diagonals, 1 vertical) are unchanged -- they come from the bit
    layout (H1 = HEIGHT+1 bits per column), not from the win length.
    """
    def _run(shift):
        run = pos
        for k in range(1, WIN_LENGTH):
            run &= (pos >> (k * shift))
        return run

    # Horizontal
    if _run(H1):
        return True
    # Diagonal '/'
    if _run(HEIGHT):
        return True
    # Diagonal '\'
    if _run(HEIGHT + 2):
        return True
    # Vertical
    if _run(1):
        return True
    return False


def is_winning_move(cp, mask, col):
    pos = cp | ((mask + BOTTOM_MASKS[col]) & COLUMN_MASKS[col])
    return _alignment(pos)


def compute_winning_position(position, mask):
    """Bitmask of every EMPTY cell that, if `position`'s owner played
    there, would complete a WIN_LENGTH-in-a-row (a "threat" map). Pure
    bit-shift trick, generalized from Pons, Part 9.

    ADAPTED FOR CONNECT-THREE: the original was written out by hand for a
    4-cell window, with one `p =` / `r |=` block per direction covering
    the 4 ways a single empty cell can sit inside a 4-window (first,
    second, third, or last of the 4 cells) -- e.g. for horizontal, the
    four `r |=` lines correspond to the empty cell being at offset 0, 1,
    2, or 3 cells into the window. Rewriting that by hand for a 3-cell
    window would just mean dropping one of the four cases per direction
    (an empty cell can now only be the first, middle, or last of 3 cells),
    but rather than hand-duplicate 3 near-identical cases per direction,
    this reimplements the same idea as an explicit small loop parameterized
    by WIN_LENGTH: for every direction `shift` and every possible position
    `gap` (0..WIN_LENGTH-1) of the empty cell within the window, AND
    together the bits of `position` at the window's other WIN_LENGTH-1
    offsets (each offset relative to the empty cell is `(k - gap) *
    shift`; a positive offset is read via a right-shift by that amount,
    since `position >> d` has a bit set at index i exactly when `position`
    has a bit set at index i+d, and a negative offset via the matching
    left-shift). This produces the same bitmask the original's hand-written
    cases produced for WIN_LENGTH=4, and stays correct if WIN_LENGTH is
    changed again in the future.
    """
    r = 0
    for shift in (1, H1, HEIGHT, HEIGHT + 2):
        for gap in range(WIN_LENGTH):
            term = None
            for k in range(WIN_LENGTH):
                if k == gap:
                    continue
                offset = (k - gap) * shift
                piece = (position >> offset) if offset > 0 else (position << -offset)
                term = piece if term is None else (term & piece)
            r |= term

    return r & (BOARD_MASK ^ mask)


def possible_non_losing_moves(cp, mask):
    """Columns that don't hand the opponent an immediate win next turn.
    If the opponent already threatens two different winning columns, no
    move can stop both, so this returns 0 (position is lost). Also masks
    out playing directly beneath a cell that would let the opponent win
    on top of it. Direct port of Pons' `possibleNonLosingMoves` (Part 9).
    Caller must ensure the player to move cannot already win this turn."""
    possible_mask = possible(mask)
    opponent_position = cp ^ mask
    opponent_win = compute_winning_position(opponent_position, mask)
    forced_moves = possible_mask & opponent_win
    if forced_moves:
        if forced_moves & (forced_moves - 1):
            # More than one forced move -> opponent has two threats, unstoppable.
            return 0
        possible_mask = forced_moves
    return possible_mask & ~(opponent_win >> 1)


def _order_moves(moves_mask):
    return [c for c in CENTER_ORDER if moves_mask & COLUMN_MASKS[c]]


# ---------------------------------------------------------------------------
# Static evaluation (used at the search depth cutoff on non-terminal leaves)
# ---------------------------------------------------------------------------
# GRAVITY-AWARE THREAT SCORING
# The original eval scored every 4-in-a-row window equally by disc count,
# ignoring Connect Four's gravity rule. A 3-in-a-row window whose empty
# cell is on the bottom row (or directly above an occupied cell) is an
# IMMEDIATE threat — the opponent must block it right now. A window whose
# empty cell floats above empty space isn't playable yet and is far less
# dangerous. This distinction is critical for tactical accuracy at the
# depth-6 search horizon. The improved eval also counts distinct live
# (immediately playable) threats for each side; 2+ simultaneous live
# threats are usually unstoppable and receive a large bonus.
#
# ADAPTED FOR CONNECT-THREE: this gravity-aware, live-threat-counting
# design is kept in full (it's the existing heuristic this adaptation
# builds on, and none of it is specific to a 4-cell window). What changed
# is the WINDOW LENGTH it operates on, which shifts which disc-counts
# count as "a threat" versus "just developing" -- see the ADAPTED FOR
# CONNECT-THREE note on `_evaluate_heuristic` below for the details.
# ---------------------------------------------------------------------------

def _generate_all_lines_with_cells():
    """Pre-compute every possible WIN_LENGTH-in-a-row window.
    Returns a list of (line_bitmask, cell_list) tuples.
    Each cell in cell_list is (bit_position, col, internal_row) where
    internal_row 0 = bottom of the column (Pons' convention).

    ADAPTED FOR CONNECT-THREE: every `range(4)` (cells per window) below
    became `range(WIN_LENGTH)`, and every `- 3` in a loop bound (how far a
    window's start row/col can go before the window would run past the
    edge of the board) became `- WIN_LENGTH + 1` -- e.g. on the 5-wide
    board a horizontal 3-window's start column can be 0, 1, or 2
    (`range(WIDTH - WIN_LENGTH + 1)` = `range(3)`), versus 4-windows on
    the old 7-wide board whose start column could be 0..3. The diagonal
    '\\' loop's starting row bound is likewise `WIN_LENGTH - 1` (the
    smallest row from which a WIN_LENGTH-tall upward run still fits on
    the board) instead of the old hard-coded 3.
    """
    lines = []
    L = WIN_LENGTH
    # Horizontal
    for row in range(HEIGHT):
        for col in range(WIDTH - L + 1):
            bits = 0
            cells = []
            for i in range(L):
                c = col + i
                bp = c * H1 + row
                bits |= 1 << bp
                cells.append((bp, c, row))
            lines.append((bits, cells))
    # Vertical
    for col in range(WIDTH):
        for row in range(HEIGHT - L + 1):
            bits = 0
            cells = []
            for i in range(L):
                bp = col * H1 + row + i
                bits |= 1 << bp
                cells.append((bp, col, row + i))
            lines.append((bits, cells))
    # Diagonal '/'
    for col in range(WIDTH - L + 1):
        for row in range(HEIGHT - L + 1):
            bits = 0
            cells = []
            for i in range(L):
                c = col + i
                bp = c * H1 + row + i
                bits |= 1 << bp
                cells.append((bp, c, row + i))
            lines.append((bits, cells))
    # Diagonal '\'
    for col in range(WIDTH - L + 1):
        for row in range(L - 1, HEIGHT):
            bits = 0
            cells = []
            for i in range(L):
                c = col + i
                bp = c * H1 + row - i
                bits |= 1 << bp
                cells.append((bp, c, row - i))
            lines.append((bits, cells))
    return lines


ALL_LINES_WITH_CELLS = _generate_all_lines_with_cells()
# Keep the simple bitmask list for backward compatibility with _alignment etc.
ALL_LINES = [line for line, _ in ALL_LINES_WITH_CELLS]


def _is_playable(mask, col, internal_row):
    """Check if a cell at (col, internal_row) is the next landing spot in
    its column given the current `mask`. In Pons' bitboard convention,
    internal_row 0 is the bottom of the column. A cell is immediately
    playable if it's the lowest empty cell in its column, i.e. the next
    disc dropped would land exactly there."""
    # The landing bit for a column is (mask + BOTTOM_MASKS[col]) & COLUMN_MASKS[col]
    landing_bit = (mask + BOTTOM_MASKS[col]) & COLUMN_MASKS[col]
    cell_bit = 1 << (col * H1 + internal_row)
    return landing_bit == cell_bit


def _evaluate_heuristic(cp, mask):
    """
    Gravity-aware static score of a non-terminal position from the
    perspective of the player to move (positive favors `cp`'s owner).

    Improvements over the basic windowed-scoring approach:
      1. WIN_LENGTH-in-a-row windows are scored differently depending on
         whether the empty cell is IMMEDIATELY PLAYABLE (gravity-aware).
         Playable threats are scored much higher because they require an
         immediate response from the opponent.
      2. Distinct live (playable) threats for each side are counted;
         2+ simultaneous live threats receive a large bonus because they
         are typically unstoppable within the search depth.
      3. All symmetric weights (negamax sign-flip invariant preserved).

    ADAPTED FOR CONNECT-THREE: the original 4-cell-window version scored
    three tiers -- own == 3 (one disc short of winning: the gravity-aware
    "live" threat, 200/30 depending on playability), own == 2 ("developing"
    pair, +10), and own == 1 (lone disc, +1). A WIN_LENGTH=3 window only
    has room for TWO non-terminal tiers, not three: 2 of 3 discs filled
    *is* the one-move-from-winning threat (own == WIN_LENGTH - 1 == 2), and
    1 of 3 filled is the only remaining, less urgent, signal (there's no
    space left over for a separate "developing pair" tier the way there
    was with a 4-cell window). So:
      - own == WIN_LENGTH - 1 (2): kept as the immediate-threat tier, with
        the same gravity-aware live/dead split and the same 200/30 point
        values as the original's own == 3 tier -- a one-move-from-winning
        threat is just as urgent regardless of window length.
      - own == 1: reusing the original's own == 1 weight (+1) here would
        under-value this signal -- 1 of 3 cells claimed (33% of the
        window) is proportionally *more* progress than 1 of 4 cells (25%)
        was in the original game -- so this reuses the original's old
        own == 2 "developing pair" weight (+10) instead.
    The "2+ simultaneous live threats" fork bonus (+/-500) and the
    center-column control bonus (weight 3) are both left unchanged: forks
    are, if anything, more common and more decisive on a small 5x5 win-3
    board (double/open-three threats are a well-known winning pattern in
    short-run connection games such as Gomoku), and the center cell of a
    5x5 board still sits on the middle row, middle column, and both full
    diagonals, so it's still the single most-connected cell on the board
    -- the same reasoning that motivated the original weights still holds.
    """
    opponent_position = cp ^ mask

    # Center-column control bonus: central discs participate in more
    # possible winning lines than edge discs.
    score = 3 * (_popcount(cp & CENTER_COLUMN_MASK)
                 - _popcount(opponent_position & CENTER_COLUMN_MASK))

    # Track live (immediately playable) threat count for each side.
    own_live_threats = 0
    opp_live_threats = 0

    THREAT_FILL = WIN_LENGTH - 1  # discs filled == one move from winning

    for line, cells in ALL_LINES_WITH_CELLS:
        own = _popcount(cp & line)
        opp = _popcount(opponent_position & line)

        # Contested window: contains discs from both sides, can never be
        # completed by either — skip.
        if own and opp:
            continue

        if own == THREAT_FILL:
            # Own one-move-from-winning window: find the empty cell and
            # check if it's playable right now.
            for bp, c, irow in cells:
                if not (mask & (1 << bp)):  # this is the empty cell
                    if _is_playable(mask, c, irow):
                        # LIVE THREAT: empty cell is the next landing
                        # spot — opponent must block immediately.
                        score += 200
                        own_live_threats += 1
                    else:
                        # Non-playable threat: potential but not urgent.
                        score += 30
                    break
        elif own == 1:
            score += 10
        elif opp == THREAT_FILL:
            # Opponent one-move-from-winning window: same gravity-aware
            # check.
            for bp, c, irow in cells:
                if not (mask & (1 << bp)):
                    if _is_playable(mask, c, irow):
                        # LIVE OPPONENT THREAT: must be blocked.
                        score -= 200
                        opp_live_threats += 1
                    else:
                        score -= 30
                    break
        elif opp == 1:
            score -= 10

    # Multiple simultaneous live threats bonus: 2+ live threats are
    # usually unstoppable because the opponent can only block one column
    # per turn. This large bonus signals the position is likely winning
    # (or losing) regardless of what happens in the next few plies.
    if own_live_threats >= 2:
        score += 500
    if opp_live_threats >= 2:
        score -= 500

    return score


# ---------------------------------------------------------------------------
# Negamax search with alpha-beta pruning, transposition table, iterative
# deepening and a node budget (the "exponential growth cutoff").
# ---------------------------------------------------------------------------

WIN_SCORE = 10_000_000  # dwarfs any possible _evaluate_heuristic() magnitude

_EXACT, _LOWER, _UPPER = 0, 1, 2

# Left unchanged from the Connect Four version -- see "A NOTE ON GAME SIZE
# AND MATCH COUNTS" in the module docstring. Nothing about the smaller
# 5x5/WIN_LENGTH=3 board requires touching these; they just bind less
# often now.
MAX_SEARCH_DEPTH = 8
NODE_BUDGET = 150_000

# Most positions whose search result is remembered (least recently used ones
# are dropped beyond this), which keeps memory use bounded.
SEARCH_CACHE_SIZE = 1_000_000


def _negamax(cp, mask, depth, alpha, beta, moves_played, tt, nodes):
    nodes[0] += 1

    if moves_played == WIDTH * HEIGHT:
        return 0, None

    valid_cols = [c for c in CENTER_ORDER if can_play(mask, c)]

    winning_cols = [c for c in valid_cols if is_winning_move(cp, mask, c)]
    if winning_cols:
        return WIN_SCORE - moves_played, winning_cols[0]

    if depth == 0:
        return _evaluate_heuristic(cp, mask), None

    moves_mask = possible_non_losing_moves(cp, mask)
    if moves_mask == 0:
        # Every legal reply lets the opponent win on their very next move.
        return -(WIN_SCORE - moves_played - 1), valid_cols[0]

    key = (cp, mask)   # tuple key: collision-free (addition is not injective)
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

    ordered_cols = _order_moves(moves_mask)
    original_alpha = alpha
    best_value = -float('inf')
    best_col = ordered_cols[0]

    for col in ordered_cols:
        new_cp, new_mask = play(cp, mask, col)
        child_value, _ = _negamax(new_cp, new_mask, depth - 1, -beta, -alpha, moves_played + 1, tt, nodes)
        value = -child_value
        if value > best_value:
            best_value = value
            best_col = col
        if best_value > alpha:
            alpha = best_value
        if alpha >= beta or nodes[0] > NODE_BUDGET:
            break  # alpha-beta pruning + node budget cap (matches student's behavior)

    if best_value <= original_alpha:
        flag = _UPPER
    elif best_value >= beta:
        flag = _LOWER
    else:
        flag = _EXACT
    tt[key] = (depth, flag, best_value, best_col)

    return best_value, best_col


def _search_best_move(board, player):
    """Returns the column (int) the bitboard engine judges strongest for
    `player` to play right now, using iterative deepening up to
    MAX_SEARCH_DEPTH (or fewer plies if the board is nearly full), capped
    by NODE_BUDGET as an extra guard against runaway search time."""
    cp, mask = board_to_bitboard(board, player)
    moves_played = _popcount(mask)

    valid_cols = [c for c in range(WIDTH) if can_play(mask, c)]
    if not valid_cols:
        return None
    if len(valid_cols) == 1:
        return valid_cols[0]

    remaining = WIDTH * HEIGHT - moves_played
    depth_limit = min(MAX_SEARCH_DEPTH, remaining)

    tt = {}
    best_col = valid_cols[0]

    for depth in range(1, depth_limit + 1):
        # Reset nodes per depth so each iteration gets its full budget.
        # Sharing a counter across depths was the root cause of the evaluator
        # cutting off at shallow depth in complex midgame positions.
        nodes = [0]
        _, move = _negamax(cp, mask, depth, -float('inf'), float('inf'), moves_played, tt, nodes)
        if move is not None:
            best_col = move
        # If this depth's search hit the budget, going deeper isn't useful.
        if nodes[0] > NODE_BUDGET:
            break

    return best_col


@functools.lru_cache(maxsize=SEARCH_CACHE_SIZE)
def _cached_best_move(rows, player):
    """
    _search_best_move with its result remembered per position. `rows` is the
    board as a tuple of tuples (so it can be used as a cache key).

    This does not change how the evaluator plays: the search uses no
    randomness, starts with an empty transposition table on every call and
    is capped by node count rather than time, so a given position always
    yields the same move. The accuracy roll happens outside this function.
    The cache is shared by all accuracy levels and test takers; it is held
    in memory only, so it starts empty again after a restart.
    """
    return _search_best_move(rows, player)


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

        move = _cached_best_move(tuple(map(tuple, board)), PLAYER_Y)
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
    and the built-in evaluator_heuristic always controls 'Y' -- this mapping
    never changes. `starting_symbol` ('X' or 'Y') decides who opens this
    particular match. Returns 'X', 'Y', or 'draw'.
    A player that returns an invalid move forfeits the match.
    """
    board = create_board()
    controllers = {PLAYER_X: test_taker_heuristic, PLAYER_Y: evaluator_heuristic}

    while True:
        winner = check_winner(board)
        if winner is not None:
            return winner
        if is_draw(board):
            return 'draw'

        player = current_player(board, starting_symbol)
        move = _safe_call(controllers[player], board)

        if not is_valid_move(board, move):
            # Invalid / missing move -> forfeit
            return other_player(player)

        col = move
        row = _landing_row(board, col)
        board[row][col] = player


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def print_progress(label, current, total, bar_length=30):
    if not LOG_PROGRESS_BAR:
        return
    fraction = current / total
    filled = int(bar_length * fraction)
    bar = '#' * filled + '-' * (bar_length - filled)
    sys.stdout.write(f'\r{label}: [{bar}] {current}/{total}')
    sys.stdout.flush()
    if current == total:
        sys.stdout.write('\n')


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
# Checkpointing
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
# The number of matches already played at a level is wins + draws + losses,
# which also tells us who opens the next one, so nothing else is needed.

_committed_rng_state = None


def _current_config():
    """Settings that must match for saved counts to be reusable."""
    return {
        'game': 'connect_3_5x5',
        'rows': ROWS,
        'cols': COLS,
        'win_length': WIN_LENGTH,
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
        print('No checkpoint found; starting from scratch.', flush=True)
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
    """Writes to a temporary file first and then renames it over the old
    one, so an interruption mid-write cannot corrupt the checkpoint."""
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


def print_rates(name, accuracy, counts):
    """Prints the running win/draw/loss rates at one accuracy level."""
    level_matches = matches_for_accuracy(accuracy)
    played = sum(counts)
    win_pct, draw_pct, loss_pct = (100 * n / played for n in counts)
    print(f"{name} | level {int(accuracy * 100)}% | "
          f"{played}/{level_matches} matches | win {win_pct:.2f}% | "
          f"draw {draw_pct:.2f}% | loss {loss_pct:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Evaluation of a single test taker's heuristic
# ---------------------------------------------------------------------------

def evaluate_heuristic(name, heuristic_func, entry, checkpoint):
    """
    Plays matches_for_accuracy(a) games at each accuracy level `a` in
    ACCURACY_LEVELS (2,038 at <100% and 100 at 100%; 8,252 games in total)
    of heuristic_func (always 'X') vs. the evaluator (always 'Y'). Returns
    a list of (wins, draws, losses) tuples, one per accuracy level.

    Games already counted in `entry` (this test taker's part of
    `checkpoint`) are not replayed.
    """
    global _committed_rng_state

    total_matches = total_matches_per_heuristic()
    level_results = []
    match_index = sum(sum(counts) for counts in entry['levels'])

    if match_index > 0 and match_index < total_matches:
        print(f"Resuming '{name}' from match {match_index}/{total_matches}.",
              flush=True)

    try:
        for accuracy, counts in zip(ACCURACY_LEVELS, entry['levels']):
            level_matches = matches_for_accuracy(accuracy)
            if sum(counts) >= level_matches:
                level_results.append(tuple(counts))
                continue

            evaluator = make_best_heuristic(accuracy)

            for i in range(sum(counts) + 1, level_matches + 1):
                # Alternate who opens each match for fairness.
                starting_symbol = PLAYER_X if i % 2 == 1 else PLAYER_Y
                result = play_match(heuristic_func, evaluator, starting_symbol)

                # `counts` is [wins, draws, losses], inside the checkpoint.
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
                report_due = (i % REPORT_INTERVAL == 0 or level_done)
                if report_due and LOG_RATES:
                    # Move off the progress bar's line (the bar has already
                    # ended its line after the very last match). With the bar
                    # switched off there is no line to move off.
                    if LOG_PROGRESS_BAR and match_index < total_matches:
                        print(flush=True)
                    print_rates(name, accuracy, counts)

                if match_index % CHECKPOINT_EVERY == 0 or level_done:
                    if level_done and _is_entry_done(entry):
                        entry['done'] = True
                    save_checkpoint(checkpoint)

            level_results.append(tuple(counts))

        entry['done'] = True
    finally:
        # Also runs on Ctrl+C / SIGTERM.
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
    # Write it straight away: this copies a checkpoint found under
    # /kaggle/input into this run's output, and fails early if unwritable.
    save_checkpoint(checkpoint)
    _check_results_writable()

    results = []

    for filepath in filepaths:
        name = os.path.splitext(os.path.basename(filepath))[0]
        entry = get_test_taker_entry(checkpoint, name, filepath)

        if _is_entry_done(entry):
            print(f"'{name}': already evaluated (loaded from checkpoint).",
                  flush=True)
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