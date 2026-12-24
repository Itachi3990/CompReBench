"""
Connect Four Heuristic Evaluator
=================================

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic, playing MATCHES_PER_LEVEL
games at each of 5 evaluator accuracy levels, and prints each test
taker's scores in a table. Progress is checkpointed to a JSON file so an
interrupted run (e.g. on Kaggle) can be resumed. It mirrors the structure of the companion Tic-Tac-Toe evaluator,
adapted for Connect Four's 6x7 board, gravity-based moves, and much
larger game tree.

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

Row 0 is the TOP of the board and row 5 is the BOTTOM. Connect Four is
gravity-based: a disc dropped into a column always comes to rest on top
of the highest occupied cell in that column (or on the floor, row 5, if
the column is empty). Because of this, a move only needs to name a
column -- see HEURISTIC FUNCTION CONTRACT below.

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
a single 0-indexed integer `col` with 0 <= col < 7, identifying which
column to drop a disc into. The disc automatically falls to the lowest
empty row in that column (standard Connect Four gravity), so the
function does not choose or report a row -- only the column. A column
that is already full (no empty cells) is an invalid move.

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
Tic-Tac-Toe evaluator).

A NOTE ON GAME SIZE AND MATCH COUNTS
--------------------------------------
Tic-Tac-Toe has only 9 cells and a trivial game tree, so the original
script could afford tens of thousands of games per test taker with an
exhaustive (perfect-play) minimax evaluator. Connect Four's 7x6 board
has a game tree of ~4.5 * 10^12 positions (Allis, 1988; Tromp), so an
exhaustive search on every single move is not practical inside a batch
evaluation loop. Instead, the built-in evaluator below uses a
depth-limited alpha-beta search (see next section) that is cut off well
before the tree explodes, falling back to exact end-game solving once
few enough cells remain that the remaining tree is small. MATCHES_PER_LEVEL
is therefore set much lower by default than in the Tic-Tac-Toe script.
Both MATCHES_PER_LEVEL and the search depth/node budget are constants
below that you can raise (for a stronger, slower evaluation) or lower
(for a quicker, noisier one).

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

The bitboard trick (two integers -- one bitmask of the discs belonging
to the player to move, one bitmask of all occupied cells -- with one
extra guard bit per column) is what makes it feasible to run this
search inside a tight Python loop across many thousands of moves: move
generation, win detection and even "which cells would complete a line"
all reduce to a handful of shift/AND/OR operations instead of scanning
the grid.

Because a full 7x6 exhaustive solve (Allis, 1988, "A Knowledge-Based
Approach of Connect-Four", https://tromp.github.io/c4/connect4_thesis.pdf;
independently, J.D. Allen; see also J. Tromp's Connect-4 pages,
https://tromp.github.io/c4/c4.html) is too slow to redo on every move
of every game in a large batch run, the search here is capped with:
  (a) a maximum ply depth, MAX_SEARCH_DEPTH, and
  (b) a node-visit budget, NODE_BUDGET,
either of which stops the iterative-deepening loop and returns the best
move found so far -- this is the "cut off the exponential growth"
mechanism requested for this evaluator, implemented via alpha-beta
pruning plus these two explicit caps. When few empty cells remain
(near the end of the game), the effective search depth naturally
reaches the end of the game, so end-game play converges to exact,
perfect play even though midgame play is only "very strong" rather
than provably optimal.

When the search bottoms out at its depth cutoff without the game being
decided, leaf positions are scored with a static evaluation function
that inspects every possible 4-in-a-row "window" on the board and
scores it by how many of the mover's/opponent's discs occupy it, plus a
small bonus for center-column control (central discs participate in
more possible winning lines than edge discs). This windowed-scoring
technique is a standard, widely used approach for depth-limited Connect
Four evaluation functions, e.g. as taught in Keith Galli's Connect Four
AI tutorial and used in the Kaggle "ConnectX" competition's baseline
heuristic agent; see also the write-up at
https://roboticsproject.readthedocs.io/en/latest/ConnectFourAlgorithm.html

OUTPUT
------
For each heuristic file, a single-line progress bar is shown while its
games are played. Every REPORT_EVERY (500) matches within an accuracy
level -- and at the end of each level -- the running win / draw / loss
rates for that level are printed on their own line. Once every file has
been evaluated, a final table of scores at each accuracy level -- plus a
grand total -- is printed and atomically saved to RESULTS_FILE
('results.txt'). The progress bar and the running rates can each be
switched off with LOG_PROGRESS_BAR and LOG_RATES.

CHECKPOINTING
-------------
Progress is written to CHECKPOINT_FILE (JSON) every CHECKPOINT_EVERY (10)
matches and at the end of every accuracy level. Re-running the script picks
up where it left off: finished test takers are not re-played, and a test
taker interrupted mid-level resumes from its last checkpointed match. The
random number generator state is saved too, so a resumed run continues the
same random sequence it would have used had it not been interrupted.

  - Writes are atomic (temp file + rename), so a kill mid-write cannot
    corrupt the checkpoint.
  - Each test taker's file is fingerprinted (SHA-256). If a file changes
    after it was checkpointed, that test taker is re-evaluated from scratch.
  - If MATCHES_PER_LEVEL, ACCURACY_LEVELS, MAX_SEARCH_DEPTH or NODE_BUDGET
    change, the old checkpoint is incompatible and the script stops rather
    than mixing results; delete the checkpoint file to start over.
  - On Kaggle, /kaggle/working is wiped when a session ends. To resume in a
    new session, download the checkpoint (or save it as a dataset) and point
    RESUME_FROM at the uploaded copy; it is only read when CHECKPOINT_FILE
    does not exist yet. CHECKPOINT_FILE itself must stay writable (under
    /kaggle/working) -- /kaggle/input is read-only, and the script checks
    this at startup before playing any matches.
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

ROWS = 6
COLS = 7


HEURISTICS_DIR = '/kaggle/input/datasets/fatinsadab/conn-4-heur/heuristics'

# Evaluator accuracy levels: probability of playing the engine's chosen move.
ACCURACY_LEVELS = [0.50, 0.65, 0.80, 0.95, 1.00]

# Fixed number of games played at every accuracy level. Raise it for a
# more precise (slower) evaluation, lower it for a quicker, noisier one.
# At 2,038 games the standard error of a rate is at most
# sqrt(0.25/2038) ≈ 1.11 percentage points.
MATCHES_PER_LEVEL = 2038
MATCHES_AT_FULL_ACCURACY = 100


def matches_for_accuracy(accuracy):
    """Number of games played at `accuracy`: MATCHES_AT_FULL_ACCURACY (100)
    at 100% (1.00) evaluator accuracy, and MATCHES_PER_LEVEL (2,038) at
    every lower accuracy level."""
    return MATCHES_AT_FULL_ACCURACY if accuracy >= 1.0 else MATCHES_PER_LEVEL


def total_matches_per_heuristic():
    """Total matches played across all ACCURACY_LEVELS for one heuristic."""
    return sum(matches_for_accuracy(a) for a in ACCURACY_LEVELS)


TOTAL_MATCHES = total_matches_per_heuristic()  # 4 * 2,038 + 100 = 8,252

# Logging switches.
#   LOG_RATES        : print the running W/D/L rates every REPORT_EVERY
#                      matches and at the end of each level.
#   LOG_PROGRESS_BAR : print the per-match progress bar. In saved Kaggle logs
#                      the bar does not overwrite itself, so every match adds
#                      a line's worth of text; turn it off to keep logs small.
# Neither switch affects checkpointing or the final results table.
LOG_RATES = True
LOG_PROGRESS_BAR = True

# How often (in matches, within a single accuracy level) to print interim
# W/D/L rates and to write a checkpoint. The last match of each level always
# triggers both, even when it doesn't land on a multiple of these numbers.
REPORT_EVERY = 500
CHECKPOINT_EVERY = 10

# JSON file progress is saved to. Must be writable -- on Kaggle use a path
# under /kaggle/working (falls back to a relative path when /kaggle/working
# is absent on a local machine).
# NEVER point this at /kaggle/input: Kaggle mounts input datasets read-only.
CHECKPOINT_FILE = ('/kaggle/working/eval_checkpoint.json'
                   if os.path.isdir('/kaggle/working')
                   else 'eval_checkpoint.json')

# Text file the final formatted scores table is atomically written to.
RESULTS_FILE = ('/kaggle/working/results.txt'
                if os.path.isdir('/kaggle/working')
                else 'results.txt')

# Optional read-only checkpoint to seed from when CHECKPOINT_FILE does not
# exist yet, e.g. one saved from a previous Kaggle session and attached as a
# dataset. KAGGLE_INPUT_DIR is also searched automatically and the most
# advanced matching checkpoint is selected.
RESUME_FROM = '/kaggle/input/datasets/fatinsadab/conn-4-heur/eval_checkpoint.json'
KAGGLE_INPUT_DIR = '/kaggle/input'

# Bump if the checkpoint layout ever changes.
CHECKPOINT_VERSION = 2


def create_board():
    return [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]


def _landing_row(board, col):
    """Returns the row a disc dropped into `col` would land on, or None
    if the column is full. Row 5 (bottom) fills before row 0 (top)."""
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
    # Horizontal
    for r in range(ROWS):
        for c in range(COLS - 3):
            v = board[r][c]
            if v != EMPTY and v == board[r][c + 1] == board[r][c + 2] == board[r][c + 3]:
                return v
    # Vertical
    for c in range(COLS):
        for r in range(ROWS - 3):
            v = board[r][c]
            if v != EMPTY and v == board[r + 1][c] == board[r + 2][c] == board[r + 3][c]:
                return v
    # Diagonal, top-left to bottom-right ('\')
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            v = board[r][c]
            if v != EMPTY and v == board[r + 1][c + 1] == board[r + 2][c + 2] == board[r + 3][c + 3]:
                return v
    # Diagonal, bottom-left to top-right ('/')
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            v = board[r][c]
            if v != EMPTY and v == board[r - 1][c + 1] == board[r - 2][c + 2] == board[r - 3][c + 3]:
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
# citations): each of the 7 columns gets HEIGHT+1 = 7 bits, the low 6 of
# which are the column's actual cells (bit 0 = bottom cell) and the 7th is
# an unused guard bit that keeps shifted "diagonal" bit patterns from one
# column bleeding into the next column during win/threat detection.
#
# Two 49-bit integers describe a position:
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
    """True if the disc bitmask `pos` contains 4-in-a-row anywhere."""
    # Horizontal
    m = pos & (pos >> H1)
    if m & (m >> (2 * H1)):
        return True
    # Diagonal '/'
    m = pos & (pos >> HEIGHT)
    if m & (m >> (2 * HEIGHT)):
        return True
    # Diagonal '\'
    m = pos & (pos >> (HEIGHT + 2))
    if m & (m >> (2 * (HEIGHT + 2))):
        return True
    # Vertical
    m = pos & (pos >> 1)
    if m & (m >> 2):
        return True
    return False


def is_winning_move(cp, mask, col):
    pos = cp | ((mask + BOTTOM_MASKS[col]) & COLUMN_MASKS[col])
    return _alignment(pos)


def compute_winning_position(position, mask):
    """Bitmask of every EMPTY cell that, if `position`'s owner played
    there, would complete a 4-in-a-row (a "threat" map). Pure bit-shift
    trick from Pons, Part 9."""
    # Vertical
    r = (position << 1) & (position << 2) & (position << 3)

    # Horizontal
    p = (position << H1) & (position << 2 * H1)
    r |= p & (position << 3 * H1)
    r |= p & (position >> H1)
    p = (position >> H1) & (position >> 2 * H1)
    r |= p & (position << H1)
    r |= p & (position >> 3 * H1)

    # Diagonal '/'
    p = (position << HEIGHT) & (position << 2 * HEIGHT)
    r |= p & (position << 3 * HEIGHT)
    r |= p & (position >> HEIGHT)
    p = (position >> HEIGHT) & (position >> 2 * HEIGHT)
    r |= p & (position << HEIGHT)
    r |= p & (position >> 3 * HEIGHT)

    # Diagonal '\'
    p = (position << (HEIGHT + 2)) & (position << 2 * (HEIGHT + 2))
    r |= p & (position << 3 * (HEIGHT + 2))
    r |= p & (position >> (HEIGHT + 2))
    p = (position >> (HEIGHT + 2)) & (position >> 2 * (HEIGHT + 2))
    r |= p & (position << (HEIGHT + 2))
    r |= p & (position >> 3 * (HEIGHT + 2))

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
# ---------------------------------------------------------------------------

def _generate_all_lines_with_cells():
    """Pre-compute every possible 4-in-a-row window.
    Returns a list of (line_bitmask, cell_list) tuples.
    Each cell in cell_list is (bit_position, col, internal_row) where
    internal_row 0 = bottom of the column (Pons' convention)."""
    lines = []
    # Horizontal
    for row in range(HEIGHT):
        for col in range(WIDTH - 3):
            bits = 0
            cells = []
            for i in range(4):
                c = col + i
                bp = c * H1 + row
                bits |= 1 << bp
                cells.append((bp, c, row))
            lines.append((bits, cells))
    # Vertical
    for col in range(WIDTH):
        for row in range(HEIGHT - 3):
            bits = 0
            cells = []
            for i in range(4):
                bp = col * H1 + row + i
                bits |= 1 << bp
                cells.append((bp, col, row + i))
            lines.append((bits, cells))
    # Diagonal '/'
    for col in range(WIDTH - 3):
        for row in range(HEIGHT - 3):
            bits = 0
            cells = []
            for i in range(4):
                c = col + i
                bp = c * H1 + row + i
                bits |= 1 << bp
                cells.append((bp, c, row + i))
            lines.append((bits, cells))
    # Diagonal '\'
    for col in range(WIDTH - 3):
        for row in range(3, HEIGHT):
            bits = 0
            cells = []
            for i in range(4):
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
      1. 3-in-a-row windows are scored differently depending on whether
         the empty cell is IMMEDIATELY PLAYABLE (gravity-aware). Playable
         threats are scored much higher because they require an immediate
         response from the opponent.
      2. Distinct live (playable) threats for each side are counted;
         2+ simultaneous live threats receive a large bonus because they
         are typically unstoppable within the search depth.
      3. All symmetric weights (negamax sign-flip invariant preserved).
    """
    opponent_position = cp ^ mask

    # Center-column control bonus: central discs participate in more
    # possible winning lines than edge discs.
    score = 3 * (_popcount(cp & CENTER_COLUMN_MASK)
                 - _popcount(opponent_position & CENTER_COLUMN_MASK))

    # Track live (immediately playable) threat count for each side.
    own_live_threats = 0
    opp_live_threats = 0

    for line, cells in ALL_LINES_WITH_CELLS:
        own = _popcount(cp & line)
        opp = _popcount(opponent_position & line)

        # Contested window: contains discs from both sides, can never be
        # completed by either — skip.
        if own and opp:
            continue

        if own == 3:
            # Own 3-in-a-row: find the empty cell and check if playable.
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
        elif own == 2:
            score += 10
        elif own == 1:
            score += 1
        elif opp == 3:
            # Opponent 3-in-a-row: same gravity-aware check.
            for bp, c, irow in cells:
                if not (mask & (1 << bp)):
                    if _is_playable(mask, c, irow):
                        # LIVE OPPONENT THREAT: must be blocked.
                        score -= 200
                        opp_live_threats += 1
                    else:
                        score -= 30
                    break
        elif opp == 2:
            score -= 10
        elif opp == 1:
            score -= 1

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

MAX_SEARCH_DEPTH = 6
NODE_BUDGET = 150_000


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


def print_interim_report(name, accuracy, played, wins, draws, losses, bar_finished):
    """
    Prints the running W/D/L rates for one accuracy level on its own line.
    `bar_finished` is True when the progress bar has already ended its line
    (i.e. this was the test taker's very last match), so we don't emit an
    extra blank line.

    Does nothing when LOG_RATES is off. When LOG_PROGRESS_BAR is off there is
    no bar line to step off, so no leading newline is written either.
    """
    if not LOG_RATES:
        return
    if LOG_PROGRESS_BAR and not bar_finished:
        sys.stdout.write('\n')  # step off the progress bar's line
    level_matches = matches_for_accuracy(accuracy)
    win_pct = wins / played * 100
    draw_pct = draws / played * 100
    loss_pct = losses / played * 100
    tag = '  (level complete)' if played == level_matches else ''
    print(f"  {name} | evaluator {int(accuracy * 100)}% | "
          f"{played}/{level_matches} matches | "
          f"W {win_pct:.1f}%  D {draw_pct:.1f}%  L {loss_pct:.1f}%{tag}")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
#
# Checkpoint layout (JSON):
#
#   {
#     "version": 2,
#     "config": {"game": "connect_4_6x7", "rows": 6, "cols": 7,
#                "matches_per_level": [2038, 2038, 2038, 2038, 100],
#                "accuracy_levels": [...],
#                "max_search_depth": 6, "node_budget": 150000},
#     "rng_state": [...],                  # random.getstate(), JSON-ified
#     "test_takers": {
#       "Jane Doe": {
#         "file_hash": "<sha256 of Jane Doe.py>",
#         "levels": [[w, d, l], ...],      # one [wins, draws, losses] per level
#         "done": false
#       }
#     }
#   }

_committed_rng_state = None


def _current_config():
    # Engine strength settings are included because changing them mid-run
    # would mix results from two different evaluators.
    return {
        'game': 'connect_4_6x7',
        'rows': ROWS,
        'cols': COLS,
        'matches_per_level': [matches_for_accuracy(a) for a in ACCURACY_LEVELS],
        'accuracy_levels': ACCURACY_LEVELS,
        'max_search_depth': MAX_SEARCH_DEPTH,
        'node_budget': NODE_BUDGET,
    }


def _rng_state_to_json(state):
    # random.getstate() -> (version, tuple_of_625_ints, gauss_next)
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
    Loads CHECKPOINT_FILE if it exists; otherwise searches RESUME_FROM and
    KAGGLE_INPUT_DIR and picks the most advanced matching checkpoint. Also
    restores the saved RNG state so resumed runs continue the exact random
    sequence.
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
    print(f"Resuming from checkpoint '{path}' "
          f"({_matches_in(checkpoint)} matches already played).", flush=True)
    return checkpoint


def save_checkpoint(checkpoint):
    """
    Atomically writes the checkpoint (including committed RNG state) to
    CHECKPOINT_FILE: data goes to a temp file first, is flushed and fsynced,
    and then replaces the real file in one step.
    """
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


def check_checkpoint_writable():
    """
    Fails fast if CHECKPOINT_FILE or RESULTS_FILE can't be written, by
    creating and deleting a small probe file next to each.
    """
    for label, target in (('CHECKPOINT_FILE', CHECKPOINT_FILE),
                          ('RESULTS_FILE', RESULTS_FILE)):
        probe_path = target + '.probe'
        try:
            directory = os.path.dirname(os.path.abspath(target))
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(probe_path, 'w', encoding='utf-8') as f:
                f.write('ok')
            os.remove(probe_path)
        except OSError as exc:
            sys.stderr.write(
                f"{label} '{target}' is not writable: {exc}\n"
                f"Point {label} at a writable location (on Kaggle, under "
                f"/kaggle/working). To resume from a checkpoint stored in a "
                f"read-only dataset, set RESUME_FROM to that path instead.\n")
            sys.exit(1)


def get_test_taker_entry(checkpoint, name, filepath):
    """
    Returns the checkpoint entry for `name`, creating a fresh one if there is
    none, or if the heuristic file has changed since it was checkpointed.
    """
    with open(filepath, 'rb') as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    entry = checkpoint['test_takers'].get(name)
    if entry is not None and entry.get('file_hash') != file_hash:
        sys.stderr.write(f"'{name}' has changed since it was checkpointed; "
                         f"re-evaluating it from scratch.\n")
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
                # Alternate who opens each match for fairness. (Uses the match
                # number within the level, so the pattern survives a resume.)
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
                if i % REPORT_EVERY == 0 or level_done:
                    print_interim_report(
                        name, accuracy, i, counts[0], counts[1], counts[2],
                        bar_finished=(match_index == total_matches))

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
    Atomically writes the formatted results table to RESULTS_FILE: data goes
    to a temp file first, is flushed and fsynced, and then replaces the real
    file in one step (mirroring save_checkpoint).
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

    # Make sure progress and results can actually be saved before playing.
    check_checkpoint_writable()

    # Load previous progress (if any) -- also restores the RNG state.
    checkpoint = load_checkpoint()
    save_checkpoint(checkpoint)

    results = []

    for filepath in filepaths:
        name = os.path.splitext(os.path.basename(filepath))[0]
        entry = get_test_taker_entry(checkpoint, name, filepath)

        # Already fully evaluated in an earlier run: reuse stored results
        # without importing or re-playing the file.
        if _is_entry_done(entry):
            print(f"'{name}': already evaluated (loaded from checkpoint).",
                  flush=True)
            results.append((name, [tuple(r) for r in entry['levels']]))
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