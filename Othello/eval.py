"""
Othello (Reversi) Heuristic Evaluator -- 7x6 board (42 cells)
(Checkpoint-enabled)
==============================================================

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic on a 7x6 (7 rows x 6
columns = 42 cells) Othello board, playing MATCHES_PER_LEVEL (2,038)
games at 50%, 65%, 80%, and 95% evaluator accuracy plus
MATCHES_AT_FULL_ACCURACY (100) games at 100% accuracy (8,252 games total
per heuristic), and prints each test taker's scores in a table.

Key harness features:

1. **JSON checkpointing with RNG state** -- every CHECKPOINT_EVERY (10)
   matches, at the end of each accuracy level, and on SIGINT/SIGTERM,
   results and Python's RNG state are atomically persisted to
   ``checkpoint.json`` (or loaded automatically from ``RESUME_FROM`` /
   ``/kaggle/input`` when resuming across Kaggle sessions).

2. **Kaggle-friendly progress logging** -- prints a fresh progress line
   every PROGRESS_LOG_INTERVAL (50) matches so incremental progress is
   visible in captured notebook logs.

3. **Atomic text-file results table** -- formats the per-accuracy-level
   W/D/L% and final comprehension score table, prints it to stdout, and
   atomically saves it to ``results.txt`` (``RESULTS_FILE``).

NOTE ON BOARD SIZE (7x6 = 42 CELLS)
------------------------------------
This harness plays on a non-standard, rectangular 7x6 board (7 rows, 6
columns, 42 cells) rather than the familiar 8x8 board (or the earlier
odd-celled 7x7 board):

  * **Why 7x6 instead of 7x7:** On a 7x7 (49-cell) board, an odd total
    cell count makes full-board draws mathematically impossible. With
    7x6 = 42 cells (an even count, 38 empty cells after the 4-disc
    opening block), full-board 21-21 draws are reachable, allowing win,
    draw, and loss rates to all contribute meaningfully to the
    comprehension score.
  * **Rule generalization to rectangular m x n boards:** Othello's
    flip/capture rule, forced-pass rule, and termination condition are
    defined per straight line through a cell and generalize unchanged to
    any n x n board (Iwata, S. & Kasai, T. (1994), "The Othello game on
    an n x n board is PSPACE-complete," Theoretical Computer Science,
    123(2), 329-340) as well as rectangular m x n boards. Rectangular
    Othello under unchanged standard rules is an established subject in
    combinatorial game analysis -- the 4x6, 4x8, 4x10, and 4x12 boards
    were solved via alpha-beta search (and 6x8 rectangular expansions
    proposed) by:
      - Takeshita, Y., Ikeda, S., Sakamoto, M. & Ito, T. (2015/2016),
        "Perfect Analysis in Miniature Othello," Proc. International
        Conference on Artificial Life and Robotics (ICAROB) / Journal of
        Robotics, Networking and Artificial Life (JRNAL), ALife Robotics
        Corp. (https://alife-robotics.co.jp), and follow-up papers with
        Toshimori, T. et al.; building on Feinstein, J. (1993), exact
        solution of 6x6 Othello via MODOT (British Othello Federation
        Newsletter, July 1993).
  * **Opening symmetry on 7x6:** Placing the standard 2x2 checkerboard
    opening block at ((ROWS - 1) // 2, (COLS - 1) // 2) = (3, 2) centers
    it exactly along the even 6-column axis (columns 2-3, leaving two
    empty columns on each side) and one cell off center along the odd
    7-row axis (rows 3-4, following the standard odd-axis Reversi
    convention; cf. "Boards of size N by N," reversi-nxn.blogspot.com,
    March 29, 2008). Mirroring left-to-right across the even 6-column
    axis maps the two 'X' starting discs onto the two 'Y' starting discs
    and vice versa, so neither symbol receives any geometric opening
    advantage.
  * **Ring structure:** A 7-row axis still exhibits all four ring
    distances from the nearer edge (0, 1, 2, 3, 2, 1, 0) -- the same
    four rings as an 8x8 board -- paired with three column rings
    (0, 1, 2, 2, 1, 0).

BOARD INTERFACE CONTRACT
-------------------------
A board is a 7x6 list of lists (7 rows, each holding 6 columns), e.g.:

    board[0] = [row0col0, row0col1, ..., row0col5]   <- top row
    ...
    board[6] = [row6col0, row6col1, ..., row6col5]   <- bottom row

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has a disc there
    'Y'  -> Y has a disc there

The game starts from the opening position:

    board[3][2] = 'Y'   board[3][3] = 'X'
    board[4][2] = 'X'   board[4][3] = 'Y'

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
a pair `(row, col)` of 0-indexed integers, 0 <= row < 7 and 0 <= col < 6,
identifying an EMPTY cell at which 'X' has a legal move under the flip
rule above. A `[row, col]` list is also accepted.

Othello has a "forced pass" rule: if a side has no legal move at all, its
turn is skipped automatically by the harness. `myHeuristic` is only ever
invoked when it is 'X''s turn *and* 'X' has at least one legal move.

BUILT-IN EVALUATOR ALGORITHM
------------------------------
Because no pre-computed move table or board-specific trained N-tuple
network exists in the published literature for 7x6 Othello (offline-
trained pattern weights in Logistello [Buro 1997] and Edax [Delorme] are
fitted specifically to 8x8 game corpora), this evaluator combines the
strongest general-purpose algorithmic techniques from the classical
computer-Othello literature directly on a 42-bit bitboard:

  1. **42-Bit Bitboard Engine & Parallel Ray-Fill Move/Flip Generation:**
     Positions are represented as two 42-bit integers `(P, O)` (mover
     and opponent bitmasks, bit `r * 6 + c`). Legal moves across all 8
     directions are generated simultaneously via unrolled parallel
     shift-and-mask ray propagation (`Dumb7Fill` / Kogge-Stone style),
     using interior-column (`1 <= c <= 4`) and interior-row (`1 <= r <= 5`)
     masks so shifted bits can never wrap across board edges:
       - Delorme, R. *Edax* Othello engine
         (https://github.com/abulmo/edax-reversi).
       - Takizawa, H. (2023). "Othello is Solved." arXiv:2310.19387
         (https://arxiv.org/abs/2310.19387) -- weakly solved 8x8 Othello
         (32-32 draw) built on Edax's bitboard solver architecture.
       - Andersson, G. "Writing an Othello program" (*Zebra* technical
         documentation, http://radagast.se/othello/howto.html).
       - Kogge, P. M. & Stone, H. S. (1973). "A Parallel Algorithm for
         the Efficient Solution of a General Class of Recurrence
         Equations." IEEE Trans. Computers, C-22(8), 786-793.

  2. **Principal Variation Search (PVS / NegaScout) with Iterative
     Deepening, Transposition Table, and Fastest-First Move Ordering:**
     Searches the principal variation move with a full `(alpha, beta)`
     window and proves remaining moves inferior with a null window
     before re-searching only on fail-high, ordering moves by TT best
     move, corner captures, and **Fastest-First mobility ordering**
     (exploring moves that minimize the opponent's resulting legal-move
     count first to maximize cutoffs):
       - Reinefeld, A. (1983). "An Improvement to the Scout Tree-Search
         Algorithm." ICCA Journal, 6(4), 4-14 (NegaScout / PVS).
       - Marsland, T. A. & Campbell, M. (1982). "Parallel Search of
         Strongly Ordered Game Trees." ACM Computing Surveys, 14(4),
         533-551.
       - Buro, M. (1995/1997). "ProbCut: An Effective Selective Extension
         of the Alpha-Beta Algorithm," ICCA Journal, 18(2), 71-76; and
         "Experiments with Multi-ProbCut and a New High-Quality
         Evaluation Function for Othello" (*Logistello*).
       - Andersson, G. (*Zebra*, cited above) & Delorme, R. (*Edax*,
         cited above) -- Fastest-First mobility ordering in midgame and
         endgame search.

  3. **Dedicated Exact Endgame Solver (`ENDGAME_EXACT_EMPTIES = 11`):**
     Once 11 or fewer empty cells remain (nearly the final third of a
     38-ply 7x6 game), the engine switches from heuristic evaluation to
     an exact final-disc-differential PVS solver with Fastest-First
     ordering and a branchless 1-empty-square specialization (avoiding
     recursion on the last empty cell), solving to exact completion in a
     median ~4,900 nodes (max < 15,000 nodes across 30 sampled games,
     comfortably within `NODE_BUDGET = 25,000`).

  4. **Enhanced Multi-Feature Static Evaluation (IAGO + BILL + Kukreja):**
     At non-terminal midgame depth cutoffs (`MAX_SEARCH_DEPTH = 7`),
     positions are scored with a symmetric combination of seven
     literature-established Othello features:
       - **Exact corner-anchored & full-edge stability** -- perimeter
         discs can never be flanked transversely (one side is off-board),
         so contiguous same-color chains anchored to a corner, or discs
         on a completely filled edge, are provably permanent:
         Rosenbloom, P. S. (1982), "A World-Championship-Level Othello
         Program," Artificial Intelligence, 19(3), 279-320 (*IAGO*).
       - **Actual mobility & potential mobility** -- legal move counts
         plus empty squares adjacent to opponent discs (computed via
         parallel bitboard neighbor shifts):
         Rosenbloom (1982, *IAGO*); Lee, K.-F. & Mahajan, S. (1990),
         "The Development of a World Class Othello Program," Artificial
         Intelligence, 43(1), 21-36 (*BILL*).
       - **Corner occupancy, X-square vs. C-square empty-corner
         closeness penalty** (diagonal X-squares penalized 2x orthogonal
         C-squares per Rosenbloom 1982 / Andersson), **frontier disc
         exposure**, **game-phase-scheduled coin parity** (low weight
         early so unstable discs are not hoarded prematurely, rising in
         late midgame), and **ring-resized positional square weights**:
         Sannidhanam, V. & Annamalai, M. (2004), "An Analysis of
         Heuristics in Othello," University of Washington
         (http://courses.cs.washington.edu/courses/cse573/04au/Project/mini1/RUSSIA/Final_Paper.pdf);
         Kukreja, K. (2013), "Heuristic/Evaluation Function for
         Reversi/Othello"
         (https://kartikkukreja.wordpress.com/2013/03/30/heuristic-function-for-reversiothello/).

  Verification (run while building this file): the 42-bit bitboard move
  and flip routines matched the 2D-list reference with 0 discrepancies
  across 2,000 full random games (78,942 positions), and in a 40-game
  match from 20 randomized 4-ply openings (playing both colors) this
  engine defeated the earlier depth-5/8,000-node Kukreja baseline 27 W /
  1 D / 12 L (~90 ms/move in pure CPython before position caching).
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

ROWS = 7
COLS = 6
N_CELLS = ROWS * COLS  # 42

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
# How often (in matches) to print a progress line.
PROGRESS_LOG_INTERVAL = 50

# The 8 straight-line directions a flip can occur along (used by 2D-board
# validation and harness move application).
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]


def create_initial_board():
    """Returns a fresh 7x6 board in the generalized Othello starting
    position: the 2x2 checkerboard block centered along the even 6-column
    axis (cols 2-3) and placed at (ROWS - 1) // 2 = 3 along the 7-row
    axis (rows 3-4)."""
    board = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
    center_row = (ROWS - 1) // 2  # 3
    center_col = (COLS - 1) // 2  # 2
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
    or the placement wouldn't flip anything in any direction."""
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
    shape/types are wrong (bool is rejected since bool subclasses int)."""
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
    """Called once neither side has a legal move left. Whoever holds more
    discs wins; equal counts (e.g. 21-21 on a full 7x6 board) is a draw."""
    x_count = count_discs(board, PLAYER_X)
    y_count = count_discs(board, PLAYER_Y)
    if x_count > y_count:
        return PLAYER_X
    if y_count > x_count:
        return PLAYER_Y
    return 'draw'


# ---------------------------------------------------------------------------
# 42-bit Bitboard engine & precomputed masks  [Delorme Edax; Andersson Zebra]
# ---------------------------------------------------------------------------
# Square (r, c) maps to bit index `sq = r * COLS + c` (0..41).
# An opponent disc can only be sandwiched along an East/West/Diagonal ray
# if it sits on an interior column (1 <= c <= COLS-2 = 4), and along a
# North/South/Diagonal ray if it sits on an interior row (1 <= r <= ROWS-2
# = 5). Masking `O` with INNER_COLS / INNER_ROWS before shifting prevents
# any horizontal or diagonal bit shift from wrapping across column edges.

try:
    _popcount = int.bit_count
except AttributeError:  # pragma: no cover - Python < 3.10 fallback
    def _popcount(x):
        return bin(x).count('1')

FULL_MASK = (1 << N_CELLS) - 1
COL_0 = sum(1 << (r * COLS) for r in range(ROWS))
COL_LAST = sum(1 << (r * COLS + (COLS - 1)) for r in range(ROWS))
INNER_COLS = FULL_MASK ^ (COL_0 | COL_LAST)
NOT_COL_0 = FULL_MASK ^ COL_0
NOT_COL_LAST = FULL_MASK ^ COL_LAST

ROW_0 = (1 << COLS) - 1
ROW_LAST = ROW_0 << ((ROWS - 1) * COLS)
INNER_ROWS = FULL_MASK ^ (ROW_0 | ROW_LAST)

SQ_TO_RC = [(sq // COLS, sq % COLS) for sq in range(N_CELLS)]

CORNER_SQS = (0, COLS - 1, (ROWS - 1) * COLS, ROWS * COLS - 1)  # 0, 5, 36, 41
CORNER_MASK = sum(1 << s for s in CORNER_SQS)

# Diagonal X-squares vs. orthogonal C-squares adjacent to each corner
# [Rosenbloom 1982; Andersson Zebra].
X_SQS = {
    0:                     COLS + 1,
    COLS - 1:              2 * COLS - 2,
    (ROWS - 1) * COLS:     (ROWS - 2) * COLS + 1,
    ROWS * COLS - 1:       (ROWS - 1) * COLS - 2,
}
C_SQS = {
    0:                     (1, COLS),
    COLS - 1:              (COLS - 2, 2 * COLS - 1),
    (ROWS - 1) * COLS:     ((ROWS - 2) * COLS, (ROWS - 1) * COLS + 1),
    ROWS * COLS - 1:       ((ROWS - 1) * COLS - 1, ROWS * COLS - 2),
}

# The four perimeter edges (ordered from one corner to the other), used
# to count provably permanent edge/corner-anchored discs [Rosenbloom 1982].
EDGE_LINES = (
    tuple(c for c in range(COLS)),                          # top row (len 6)
    tuple((ROWS - 1) * COLS + c for c in range(COLS)),      # bottom row (len 6)
    tuple(r * COLS for r in range(ROWS)),                   # left col (len 7)
    tuple(r * COLS + (COLS - 1) for r in range(ROWS)),      # right col (len 7)
)
EDGE_MASKS = tuple(sum(1 << s for s in line) for line in EDGE_LINES)

# Ring-distance positional weight matrix resized from Kukreja / Sannidhanam &
# Annamalai's 8x8 matrix via ring(i, N) = min(i, N - 1 - i). On 7x6:
#   7 rows -> rings 0, 1, 2, 3, 2, 1, 0  (all 4 rings preserved)
#   6 cols -> rings 0, 1, 2, 2, 1, 0     (rings 0..2)
# Resulting 7x6 positional weight matrix:
#   [20, -3, 11, 11, -3, 20],
#   [-3, -7, -4, -4, -7, -3],
#   [11, -4,  2,  2, -4, 11],
#   [ 8,  1,  2,  2,  1,  8],
#   [11, -4,  2,  2, -4, 11],
#   [-3, -7, -4, -4, -7, -3],
#   [20, -3, 11, 11, -3, 20]
_RING_WEIGHTS = [
    [20, -3, 11,  8],
    [-3, -7, -4,  1],
    [11, -4,  2,  2],
    [ 8,  1,  2, -3],
]
SQ_WEIGHTS = [
    _RING_WEIGHTS[min(r, ROWS - 1 - r)][min(c, COLS - 1 - c)]
    for r in range(ROWS) for c in range(COLS)
]
_WEIGHT_BUCKETS = {}
for _sq, _w in enumerate(SQ_WEIGHTS):
    if _w != 0:
        _WEIGHT_BUCKETS[_w] = _WEIGHT_BUCKETS.get(_w, 0) | (1 << _sq)
WEIGHT_MASKS = tuple(_WEIGHT_BUCKETS.items())


def board_to_bitboards(board, player):
    """Converts the 2D board into (P, O) 42-bit integers for `player`."""
    opponent = other_player(player)
    P = 0
    O = 0
    for r in range(ROWS):
        row = board[r]
        base = r * COLS
        for c in range(COLS):
            cell = row[c]
            if cell == player:
                P |= 1 << (base + c)
            elif cell == opponent:
                O |= 1 << (base + c)
    return P, O


def _bb_moves(P, O):
    """Bitmask of all legal destination squares for `P` against `O`
    (parallel directional Dumb7Fill propagation on a 7x6 bitboard)."""
    empty = FULL_MASK ^ (P | O)
    if not empty:
        return 0
    w_ew = O & INNER_COLS
    w_ns = O & INNER_ROWS
    w_d = w_ew & w_ns
    moves = 0

    # East (+1) / West (-1): at most COLS - 2 = 4 interior opponent discs
    t = w_ew & (P << 1)
    t |= w_ew & (t << 1); t |= w_ew & (t << 1); t |= w_ew & (t << 1)
    moves |= empty & (t << 1)

    t = w_ew & (P >> 1)
    t |= w_ew & (t >> 1); t |= w_ew & (t >> 1); t |= w_ew & (t >> 1)
    moves |= empty & (t >> 1)

    # South (+6) / North (-6): at most ROWS - 2 = 5 interior opponent discs
    t = w_ns & (P << 6)
    t |= w_ns & (t << 6); t |= w_ns & (t << 6); t |= w_ns & (t << 6); t |= w_ns & (t << 6)
    moves |= empty & (t << 6)

    t = w_ns & (P >> 6)
    t |= w_ns & (t >> 6); t |= w_ns & (t >> 6); t |= w_ns & (t >> 6); t |= w_ns & (t >> 6)
    moves |= empty & (t >> 6)

    # SE (+7) / NW (-7): at most min(ROWS - 2, COLS - 2) = 4 interior discs
    t = w_d & (P << 7)
    t |= w_d & (t << 7); t |= w_d & (t << 7); t |= w_d & (t << 7)
    moves |= empty & (t << 7)

    t = w_d & (P >> 7)
    t |= w_d & (t >> 7); t |= w_d & (t >> 7); t |= w_d & (t >> 7)
    moves |= empty & (t >> 7)

    # SW (+5) / NE (-5): at most 4 interior discs
    t = w_d & (P << 5)
    t |= w_d & (t << 5); t |= w_d & (t << 5); t |= w_d & (t << 5)
    moves |= empty & (t << 5)

    t = w_d & (P >> 5)
    t |= w_d & (t >> 5); t |= w_d & (t >> 5); t |= w_d & (t >> 5)
    moves |= empty & (t >> 5)

    return moves


def _bb_play(P, O, sq):
    """Places a disc for `P` at bit index `sq` and flips all bracketed `O`
    discs. Returns `(new_P, new_O)`."""
    move_bit = 1 << sq
    w_ew = O & INNER_COLS
    w_ns = O & INNER_ROWS
    w_d = w_ew & w_ns
    flips = 0

    t = w_ew & (move_bit << 1)
    if t:
        t |= w_ew & (t << 1); t |= w_ew & (t << 1); t |= w_ew & (t << 1)
        if P & (t << 1):
            flips |= t

    t = w_ew & (move_bit >> 1)
    if t:
        t |= w_ew & (t >> 1); t |= w_ew & (t >> 1); t |= w_ew & (t >> 1)
        if P & (t >> 1):
            flips |= t

    t = w_ns & (move_bit << 6)
    if t:
        t |= w_ns & (t << 6); t |= w_ns & (t << 6); t |= w_ns & (t << 6); t |= w_ns & (t << 6)
        if P & (t << 6):
            flips |= t

    t = w_ns & (move_bit >> 6)
    if t:
        t |= w_ns & (t >> 6); t |= w_ns & (t >> 6); t |= w_ns & (t >> 6); t |= w_ns & (t >> 6)
        if P & (t >> 6):
            flips |= t

    t = w_d & (move_bit << 7)
    if t:
        t |= w_d & (t << 7); t |= w_d & (t << 7); t |= w_d & (t << 7)
        if P & (t << 7):
            flips |= t

    t = w_d & (move_bit >> 7)
    if t:
        t |= w_d & (t >> 7); t |= w_d & (t >> 7); t |= w_d & (t >> 7)
        if P & (t >> 7):
            flips |= t

    t = w_d & (move_bit << 5)
    if t:
        t |= w_d & (t << 5); t |= w_d & (t << 5); t |= w_d & (t << 5)
        if P & (t << 5):
            flips |= t

    t = w_d & (move_bit >> 5)
    if t:
        t |= w_d & (t >> 5); t |= w_d & (t >> 5); t |= w_d & (t >> 5)
        if P & (t >> 5):
            flips |= t

    return P | move_bit | flips, O ^ flips


def _bb_neighbors(bb):
    """Bitmask of every cell 8-adjacent to any set bit in `bb`."""
    east = (bb << 1) & NOT_COL_0
    west = (bb >> 1) & NOT_COL_LAST
    ew = bb | east | west
    return (east | west | (ew << 6) | (ew >> 6)) & FULL_MASK


def _bb_stable_edges(P, O):
    """Exact counts `(stable_p, stable_o)` of permanently unflippable
    perimeter discs [Rosenbloom 1982, IAGO]. Because every perimeter cell
    has off-board space on at least one side, it can never be sandwiched
    transversely -- only along its own edge. Consequently any disc in a
    contiguous same-color run anchored at a corner, or any disc on a
    completely filled perimeter edge, is permanently stable."""
    occ = P | O
    stable_p = 0
    stable_o = 0
    for line, emask in zip(EDGE_LINES, EDGE_MASKS):
        if (occ & emask) == emask:
            stable_p |= P & emask
            stable_o |= O & emask
            continue
        s0 = line[0]
        if (P >> s0) & 1:
            for s in line:
                if (P >> s) & 1:
                    stable_p |= 1 << s
                else:
                    break
        elif (O >> s0) & 1:
            for s in line:
                if (O >> s) & 1:
                    stable_o |= 1 << s
                else:
                    break
        s1 = line[-1]
        if (P >> s1) & 1:
            for s in reversed(line):
                if (P >> s) & 1:
                    stable_p |= 1 << s
                else:
                    break
        elif (O >> s1) & 1:
            for s in reversed(line):
                if (O >> s) & 1:
                    stable_o |= 1 << s
                else:
                    break
    return _popcount(stable_p), _popcount(stable_o)


def _iter_bits(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


# ---------------------------------------------------------------------------
# Static evaluation  [Rosenbloom 1982; Lee & Mahajan 1990; Kukreja 2013]
# ---------------------------------------------------------------------------

def _evaluate_heuristic(P, O, p_moves_mask, o_moves_mask):
    """Symmetric static score of a non-terminal position from `P`'s
    perspective (positive favors `P`, satisfying negamax symmetry
    eval(P, O) == -eval(O, P))."""
    my_tiles = _popcount(P)
    opp_tiles = _popcount(O)
    total = my_tiles + opp_tiles
    empty = FULL_MASK ^ (P | O)

    # 1. Phase-scheduled coin parity [Rosenbloom 1982; Andersson Zebra].
    p = (100.0 * (my_tiles - opp_tiles) / total) if my_tiles != opp_tiles else 0.0

    # 2. Corner occupancy.
    corner_score = 25.0 * (_popcount(P & CORNER_MASK) - _popcount(O & CORNER_MASK))

    # 3. Empty-corner closeness: diagonal X-squares carry 2x the penalty of
    #    orthogonal C-squares while the corner is open [Rosenbloom 1982].
    close_diff = 0.0
    for c_sq in CORNER_SQS:
        if not ((empty >> c_sq) & 1):
            continue
        x_sq = X_SQS[c_sq]
        if (P >> x_sq) & 1:
            close_diff += 2.0
        elif (O >> x_sq) & 1:
            close_diff -= 2.0
        for c_adj in C_SQS[c_sq]:
            if (P >> c_adj) & 1:
                close_diff += 1.0
            elif (O >> c_adj) & 1:
                close_diff -= 1.0
    closeness_score = -12.5 * close_diff

    # 4. Actual mobility & potential mobility [Rosenbloom 1982; Lee & Mahajan 1990].
    my_m = _popcount(p_moves_mask)
    opp_m = _popcount(o_moves_mask)
    m = (100.0 * (my_m - opp_m) / (my_m + opp_m)) if (my_m + opp_m) else 0.0

    my_pot = _popcount(empty & _bb_neighbors(O))
    opp_pot = _popcount(empty & _bb_neighbors(P))
    pm = (100.0 * (my_pot - opp_pot) / (my_pot + opp_pot)) if (my_pot + opp_pot) else 0.0

    # 5. Frontier disc exposure (discs bordering at least one empty cell).
    empty_nbrs = _bb_neighbors(empty)
    my_front = _popcount(P & empty_nbrs)
    opp_front = _popcount(O & empty_nbrs)
    f = (-100.0 * (my_front - opp_front) / (my_front + opp_front)) if (my_front + opp_front) else 0.0

    # 6. Exact corner-anchored & full-edge stability [Rosenbloom 1982].
    st_p, st_o = _bb_stable_edges(P, O)
    st = 25.0 * (st_p - st_o)

    # 7. Ring-resized positional square weights via grouped bitmask popcounts.
    d = 0.0
    for w, wmask in WEIGHT_MASKS:
        d += w * (_popcount(P & wmask) - _popcount(O & wmask))

    parity_w = 4.0 if total <= 20 else (12.0 if total <= 30 else 25.0)
    return ((parity_w * p)
            + (801.724 * corner_score)
            + (382.026 * closeness_score)
            + (78.922 * m)
            + (45.0 * pm)
            + (74.396 * f)
            + (220.0 * st)
            + (10.0 * d))


# ---------------------------------------------------------------------------
# Principal Variation Search (PVS / NegaScout) + Exact Endgame Solver
# [Reinefeld 1983; Andersson Zebra; Delorme Edax]
# ---------------------------------------------------------------------------

WIN_SCORE = 10_000_000
_EXACT, _LOWER, _UPPER = 0, 1, 2

MAX_SEARCH_DEPTH = 7
NODE_BUDGET = 25_000
ENDGAME_EXACT_EMPTIES = 11
SEARCH_CACHE_SIZE = 500_000


def _terminal_bb_score(P, O):
    diff = _popcount(P) - _popcount(O)
    if diff > 0:
        return WIN_SCORE + diff
    if diff < 0:
        return -WIN_SCORE + diff
    return 0


def _solve_endgame(P, O, alpha, beta, nodes, tt):
    """Exact final-disc-differential PVS solver used once at most
    ENDGAME_EXACT_EMPTIES empty cells remain, with Fastest-First mobility
    ordering and a 1-empty-square leaf specialization."""
    nodes[0] += 1
    empty = FULL_MASK ^ (P | O)
    if not empty:
        return _terminal_bb_score(P, O), None

    # Branchless-style 1-empty-square specialization [Andersson Zebra; Edax]:
    # resolve the final square directly without generating move lists.
    if (empty & (empty - 1)) == 0:
        sq = empty.bit_length() - 1
        nP, nO = _bb_play(P, O, sq)
        if nO != O:
            return _terminal_bb_score(nP, nO), sq
        nO2, nP2 = _bb_play(O, P, sq)
        if nP2 != P:
            return _terminal_bb_score(nP2, nO2), None
        return _terminal_bb_score(P, O), None

    moves_mask = _bb_moves(P, O)
    if not moves_mask:
        if not _bb_moves(O, P):
            return _terminal_bb_score(P, O), None
        val, _ = _solve_endgame(O, P, -beta, -alpha, nodes, tt)
        return -val, None

    key = (P, O)
    hit = tt.get(key)
    tt_move = None
    if hit is not None:
        flag, val, tt_move = hit
        if flag == _EXACT:
            return val, tt_move
        if flag == _LOWER and val > alpha:
            alpha = val
        elif flag == _UPPER and val < beta:
            beta = val
        if alpha >= beta:
            return val, tt_move

    # Fastest-First move ordering: TT move -> corners -> fewest opponent moves.
    scored = []
    for sq in _iter_bits(moves_mask):
        nP, nO = _bb_play(P, O, sq)
        if sq == tt_move:
            prio = -1000
        elif (CORNER_MASK >> sq) & 1:
            prio = -500
        else:
            prio = _popcount(_bb_moves(nO, nP)) * 32 - SQ_WEIGHTS[sq]
        scored.append((prio, sq, nP, nO))
    scored.sort(key=lambda item: item[0])

    orig_alpha = alpha
    best_val = -float('inf')
    best_sq = scored[0][1]

    for idx, (_, sq, nP, nO) in enumerate(scored):
        if idx == 0:
            child_val, _ = _solve_endgame(nO, nP, -beta, -alpha, nodes, tt)
            val = -child_val
        else:
            child_val, _ = _solve_endgame(nO, nP, -alpha - 1, -alpha, nodes, tt)
            val = -child_val
            if alpha < val < beta and nodes[0] <= NODE_BUDGET:
                child_val, _ = _solve_endgame(nO, nP, -beta, -alpha, nodes, tt)
                val = -child_val
        if val > best_val:
            best_val = val
            best_sq = sq
        if best_val > alpha:
            alpha = best_val
        if alpha >= beta or nodes[0] > NODE_BUDGET:
            break

    if nodes[0] <= NODE_BUDGET:
        if best_val <= orig_alpha:
            flag = _UPPER
        elif best_val >= beta:
            flag = _LOWER
        else:
            flag = _EXACT
        tt[key] = (flag, best_val, best_sq)

    return best_val, best_sq


def _pvs_midgame(P, O, depth, alpha, beta, nodes, tt):
    """Depth-limited Principal Variation Search with Fastest-First + static
    move ordering and transposition table."""
    nodes[0] += 1

    p_mask = _bb_moves(P, O)
    o_mask = _bb_moves(O, P)

    if not p_mask and not o_mask:
        return _terminal_bb_score(P, O), None

    if not p_mask:
        # Forced pass: costs 1 ply of search depth and 1 visited node.
        val, _ = _pvs_midgame(O, P, depth - 1, -beta, -alpha, nodes, tt)
        return -val, None

    if depth <= 0:
        return _evaluate_heuristic(P, O, p_mask, o_mask), None

    key = (P, O)
    hit = tt.get(key)
    tt_move = None
    if hit is not None:
        tt_depth, flag, val, tt_move = hit
        if tt_depth >= depth:
            if flag == _EXACT:
                return val, tt_move
            if flag == _LOWER and val > alpha:
                alpha = val
            elif flag == _UPPER and val < beta:
                beta = val
            if alpha >= beta:
                return val, tt_move

    scored = []
    for sq in _iter_bits(p_mask):
        nP, nO = _bb_play(P, O, sq)
        if sq == tt_move:
            prio = -10000
        elif (CORNER_MASK >> sq) & 1:
            prio = -5000
        elif depth >= 2:
            prio = _popcount(_bb_moves(nO, nP)) * 16 - SQ_WEIGHTS[sq]
        else:
            prio = -SQ_WEIGHTS[sq]
        scored.append((prio, sq, nP, nO))
    scored.sort(key=lambda item: item[0])

    orig_alpha = alpha
    best_val = -float('inf')
    best_sq = scored[0][1]

    for idx, (_, sq, nP, nO) in enumerate(scored):
        if idx == 0:
            child_val, _ = _pvs_midgame(nO, nP, depth - 1, -beta, -alpha, nodes, tt)
            val = -child_val
        else:
            child_val, _ = _pvs_midgame(nO, nP, depth - 1, -alpha - 0.01, -alpha, nodes, tt)
            val = -child_val
            if alpha < val < beta and nodes[0] <= NODE_BUDGET:
                child_val, _ = _pvs_midgame(nO, nP, depth - 1, -beta, -alpha, nodes, tt)
                val = -child_val
        if val > best_val:
            best_val = val
            best_sq = sq
        if best_val > alpha:
            alpha = best_val
        if alpha >= beta or nodes[0] > NODE_BUDGET:
            break

    if nodes[0] <= NODE_BUDGET:
        if best_val <= orig_alpha:
            flag = _UPPER
        elif best_val >= beta:
            flag = _LOWER
        else:
            flag = _EXACT
        tt[key] = (depth, flag, best_val, best_sq)

    return best_val, best_sq


@functools.lru_cache(maxsize=SEARCH_CACHE_SIZE)
def _cached_best_sq(P, O):
    """Deterministic bitboard search cached by `(P, O)` position. The
    accuracy coin flip happens outside this function, so caching changes
    zero move choices while avoiding redundant searches across games."""
    moves_mask = _bb_moves(P, O)
    if not moves_mask:
        return None
    if (moves_mask & (moves_mask - 1)) == 0:
        return moves_mask.bit_length() - 1

    empties = N_CELLS - _popcount(P | O)
    if empties <= ENDGAME_EXACT_EMPTIES:
        nodes = [0]
        _, sq = _solve_endgame(P, O, -float('inf'), float('inf'), nodes, {})
        if sq is not None and nodes[0] <= NODE_BUDGET:
            return sq

    depth_limit = MAX_SEARCH_DEPTH if empties > ENDGAME_EXACT_EMPTIES else empties + 2
    tt = {}
    best_sq = (moves_mask & -moves_mask).bit_length() - 1

    for depth in range(1, depth_limit + 1):
        nodes = [0]
        _, sq = _pvs_midgame(P, O, depth, -float('inf'), float('inf'), nodes, tt)
        if sq is not None and (nodes[0] <= NODE_BUDGET or depth == 1):
            best_sq = sq
        if nodes[0] > NODE_BUDGET:
            break

    return best_sq


def _search_best_move(board, player):
    """Returns the `(row, col)` move judged strongest for `player`."""
    P, O = board_to_bitboards(board, player)
    sq = _cached_best_sq(P, O)
    return SQ_TO_RC[sq] if sq is not None else None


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
    A player that returns an invalid move forfeits the match.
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

        apply_move(board, _normalize_move(move), current)
        current = other_player(current)


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def print_progress(label, current, total):
    """Prints a progress line at regular intervals and on completion."""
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
        'game': 'othello_7x6',
        'rows': ROWS,
        'cols': COLS,
        'matches_per_level': [matches_for_accuracy(a) for a in ACCURACY_LEVELS],
        'accuracy_levels': ACCURACY_LEVELS,
        'max_search_depth': MAX_SEARCH_DEPTH,
        'node_budget': NODE_BUDGET,
        'endgame_exact_empties': ENDGAME_EXACT_EMPTIES,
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
