"""
4x4 Tic-Tac-Toe Heuristic Evaluator
====================================

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic, 8,252 games each
(2,038 games at 50%, 65%, 80%, and 95% evaluator accuracy, plus 100 games
at 100% evaluator accuracy), and prints
each test taker's scores in a table.

BOARD INTERFACE CONTRACT
-------------------------
A board is a 4x4 list of lists (rows, then columns), e.g.:

    board[0] = [row0col0, row0col1, row0col2, row0col3]
    board[1] = [row1col0, row1col1, row1col2, row1col3]
    board[2] = [row2col0, row2col1, row2col2, row2col3]
    board[3] = [row3col0, row3col1, row3col2, row3col3]

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has been placed there
    'Y'  -> Y has been placed there

WIN CONDITION
-------------
A player wins by filling an entire row, an entire column, or one of the
two main diagonals (all 4 cells) with their own symbol. Shorter runs (2 or
3 in a row) do not win.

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

    def myHeuristic(board: list[list[str]]) -> tuple[int, int]

It receives a snapshot (a deep copy) of the current board and must return
a tuple (row, col) with 0 <= row < 4 and 0 <= col < 4, identifying an
empty cell to play in.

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
For each test taker's file, 8,252 games are played against the built-in
heuristic -- 2,038 games at each of 50%, 65%, 80%, and 95%, plus 100 games
at 100%:
  50%, 65%, 80%, 95%, and 100%.

"Accuracy" here means the probability that the evaluator plays its
optimal (minimax) move; with probability (1 - accuracy) it plays a
uniformly random legal move instead.

The test taker is always 'X' and the built-in heuristic is always 'Y';
which one opens the game alternates match to match. Their comprehension
score is calculated as the weighted win rate + weighted draw rate - 
weighted loss rate across all accuracy levels.

OUTPUT
------
For each heuristic file, a single-line progress bar is shown while its
8,252 games are played. Once every file has been evaluated, a final table
of scores at each accuracy level -- plus a grand total -- is printed and
atomically saved to RESULTS_FILE ('results.txt').

After every REPORT_INTERVAL (500) matches at an accuracy level, and once more
when that level finishes, the win/draw/loss rates so far at that level are
printed. The progress bar and the running rates can each be switched off with
LOG_PROGRESS_BAR and LOG_RATES.

CHECKPOINTING AND RESUMING
----------------------------
Win/draw/loss counts and RNG state are saved to CHECKPOINT_FILE (a JSON file
in the current directory) every CHECKPOINT_EVERY (10) matches, at the end of
each accuracy level, and on interruption. Running the script again continues
from the saved counts.

  * A checkpoint made with different game or search settings is rejected,
    so that incompatible results are never mixed.
  * If a test taker's .py file has changed since it was checkpointed, that
    test taker (only) is evaluated again from the start.
  * To start over completely, delete CHECKPOINT_FILE (and detach any old
    output attached under /kaggle/input).

ON KAGGLE: to continue from a previous run's checkpoint, attach that output
to the notebook ("Add Input") and run again: if there is no checkpoint in
the current directory, one is picked up automatically from anywhere under
/kaggle/input.

A NOTE ON THE BUILT-IN HEURISTIC'S SEARCH DEPTH
-------------------------------------------------
On a 3x3 board, brute-force minimax can search all the way to the end of
the game every move. On a 4x4 board (16 cells) that's no longer feasible
-- the full game tree is on the order of 16! nodes. So the built-in
heuristic instead:
  * searches all the way to the end of the game once the board is nearly
    full (<= FULL_SEARCH_THRESHOLD empty cells left), giving perfect play
    in the endgame, and
  * otherwise only looks LOOKAHEAD_DEPTH plies ahead and falls back on a
    static evaluation function that scores how many "live" (unblocked)
    winning lines each side still has, and how many marks they've already
    placed on each.
The random coin is flipped *before* running the search at each accuracy
level, so the (relatively expensive) search is skipped whenever its
result would be discarded anyway.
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

BOARD_SIZE = 4
MATCHES_PER_LEVEL = 2038
MATCHES_AT_FULL_ACCURACY = 100
HEURISTICS_DIR = '/kaggle/input/datasets/fatinsadab/tic-4-heur/heuristics'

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
CHECKPOINT_FILE = 'eval4_checkpoint.json'
RESULTS_FILE = 'results.txt'
CHECKPOINT_EVERY = 10
RESUME_FROM = None
KAGGLE_INPUT_DIR = '/kaggle/input'  # searched for an earlier run's checkpoint
CHECKPOINT_VERSION = 2

# Evaluator accuracy levels: probability of playing the optimal move.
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

# Search-depth tuning for the built-in heuristic (see module docstring).
FULL_SEARCH_THRESHOLD = 8   # <= this many empty cells left -> search to the end of the game
LOOKAHEAD_DEPTH = 4         # otherwise -> only look this many plies ahead


def create_board():
    return [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]


def get_valid_moves(board):
    return [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE) if board[r][c] == EMPTY]


def is_valid_move(board, move):
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if not (not isinstance(r, bool) and not isinstance(c, bool)
            and isinstance(r, int) and isinstance(c, int)):
        return False
    if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
        return False
    return board[r][c] == EMPTY


def _build_winning_lines():
    lines = []
    for i in range(BOARD_SIZE):
        lines.append([(i, c) for c in range(BOARD_SIZE)])                # row i
        lines.append([(r, i) for r in range(BOARD_SIZE)])                # col i
    lines.append([(i, i) for i in range(BOARD_SIZE)])                    # main diagonal
    lines.append([(i, BOARD_SIZE - 1 - i) for i in range(BOARD_SIZE)])   # anti-diagonal
    return lines


WINNING_LINES = _build_winning_lines()


def _build_cell_lines():
    cell_lines = {(r, c): [] for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)}
    for line in WINNING_LINES:
        for (r, c) in line:
            cell_lines[(r, c)].append(line)
    return cell_lines


# Which winning lines pass through each cell -- lets the search check only
# the lines touched by the move that was just played, instead of rescanning
# the whole board after every hypothetical move.
CELL_LINES = _build_cell_lines()


def _build_cell_weights():
    """Positional value = number of winning lines that pass through each cell.
    For a 4x4 board the participation counts are:
        2  3  3  2
        3  4  4  3
        3  4  4  3
        2  3  3  2
    Inner cells (rows 1-2, cols 1-2) each belong to 4 winning lines, while
    corner cells belong to only 2.  Placing a mark on a high-participation
    cell keeps more winning options alive.  Source: elementary combinatorics
    of an N×N board's winning lines (see also trincoll.edu CS notes).
    """
    weights = {(r, c): len(lines) for (r, c), lines in CELL_LINES.items()}
    return weights


CELL_WEIGHTS = _build_cell_weights()


def check_winner(board):
    for line in WINNING_LINES:
        vals = [board[r][c] for r, c in line]
        if vals[0] != EMPTY and all(v == vals[0] for v in vals):
            return vals[0]
    return None


def _move_creates_win(board, r, c):
    """True if the mark at (r, c) completes one of its winning lines."""
    mark = board[r][c]
    for line in CELL_LINES[(r, c)]:
        if all(board[rr][cc] == mark for rr, cc in line):
            return True
    return False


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
# Strong built-in heuristic: depth-aware minimax with alpha-beta pruning,
# a static line-based evaluator for the early/mid game, and variable
# accuracy (probability of playing the optimal move).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Improved static evaluator
# ---------------------------------------------------------------------------
# Three enhancements over the original "live-lines" approach:
#
#  1. Open-end awareness  (scribd.com / NTU CS3243 lecture notes)
#     A run of k marks is far more dangerous when BOTH ends of its line are
#     still open (the opponent cannot block it with a single move).  We
#     award 2× the base weight for fully open lines vs 1× for all other
#     unblocked lines (one or both end cells already occupied).
#
#  2. Fork detection bonus  (researchgate.net / GeeksForGeeks minimax)
#     A «fork» is having two or more simultaneous k=3 threats.  It is the
#     single most decisive tactical motif in 4×4 Tic-Tac-Toe because the
#     opponent can only block one of them.  We add a flat bonus whenever a
#     player holds ≥2 live three-in-a-row lines simultaneously.
#
#  3. Positional (cell-participation) bonuses  (trincoll.edu CS notes)
#     Each cell's value is proportional to how many winning lines run
#     through it (stored in CELL_WEIGHTS).  Placing marks on high-
#     participation cells keeps more future winning options alive.
# ---------------------------------------------------------------------------

# Base weights indexed by run length (1 / 2 / 3 marks in an unblocked line)
_RUN_WEIGHTS = {1: 1, 2: 10, 3: 100}
_FORK_BONUS   = 500   # extra score for holding ≥2 simultaneous 3-threats
_CELL_BONUS   = 0.5   # positional bonus per unit of CELL_WEIGHTS


def _count_open_ends(vals):
    """Return how many ends of a 4-cell line are still empty.

    For a line represented as a flat list of 4 cell values, the two
    'ends' that can extend a run are simply the first and last elements.
    An end is open when the cell at that position is EMPTY.
    """
    return (1 if vals[0] == EMPTY else 0) + (1 if vals[-1] == EMPTY else 0)


def _evaluate_position(board, maximizing_player):
    """
    Improved static evaluation used when the depth-limited search must
    score a non-terminal board.  Combines three complementary signals:

    1. Weighted run-length score with open-end distinction
       (2× weight when both ends of the line are open, 1× otherwise).
    2. Fork bonus for holding two or more simultaneous 3-in-a-row threats.
    3. Positional bonus proportional to how many winning lines pass through
       each occupied cell (CELL_WEIGHTS).
    """
    minimizing_player = other_player(maximizing_player)
    score = 0

    # --- Signal 1 + 2: run-length scoring with open-end awareness ----------
    max_threats = 0   # number of live 3-in-a-row lines for maximizing player
    min_threats = 0

    for line in WINNING_LINES:
        vals = [board[r][c] for r, c in line]
        max_count = vals.count(maximizing_player)
        min_count = vals.count(minimizing_player)

        if max_count and min_count:
            continue  # mutually blocked: dead line, worth nothing

        open_ends = _count_open_ends(vals)
        # A line with both end cells occupied is NOT dead: if one side owns
        # both ends it can still be completed through the empty middle cells
        # (lines holding both symbols were already skipped above), so such a
        # line is scored with the 1x multiplier rather than ignored.

        # Multiplier: fully open lines are twice as valuable.
        openness = 2 if open_ends == 2 else 1

        if max_count:
            base = _RUN_WEIGHTS.get(max_count, 0)
            score += base * openness
            if max_count == 3:
                max_threats += 1
        elif min_count:
            base = _RUN_WEIGHTS.get(min_count, 0)
            score -= base * openness
            if min_count == 3:
                min_threats += 1

    # --- Signal 2: fork bonus -----------------------------------------------
    if max_threats >= 2:
        score += _FORK_BONUS
    if min_threats >= 2:
        score -= _FORK_BONUS

    # --- Signal 3: positional bonus -----------------------------------------
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            cell = board[r][c]
            if cell == maximizing_player:
                score += CELL_WEIGHTS[(r, c)] * _CELL_BONUS
            elif cell == minimizing_player:
                score -= CELL_WEIGHTS[(r, c)] * _CELL_BONUS

    return score


def _minimax(board, player, maximizing_player, depth, last_move=None,
             alpha=-float('inf'), beta=float('inf')):
    """
    Returns (score, move) for `player` to move, from the perspective of
    `maximizing_player`. Positive scores favor maximizing_player winning,
    negative favor the opponent, 0 is a draw. `depth` is the remaining
    ply budget; once it hits 0 without the game having ended, falls back
    to the static evaluator instead of continuing to search.

    `last_move` is the (row, col) just played to reach this board (None
    at the root). Since the caller guarantees the root board is not
    already a terminal position, the only way a *new* win can appear is
    through the line(s) that pass through the last move, so that's all
    that needs checking here -- much cheaper than rescanning all 10
    winning lines at every node.
    """
    if last_move is not None:
        lr, lc = last_move
        if _move_creates_win(board, lr, lc):
            mover = board[lr][lc]
            if mover == maximizing_player:
                return 1_000_000 + depth, None   # prefer faster wins
            return -1_000_000 - depth, None      # prefer slower losses

    moves = get_valid_moves(board)
    if not moves:
        return 0, None  # board full, no winner -> draw
    if depth == 0:
        return _evaluate_position(board, maximizing_player), None

    # Move ordering: sort moves by a one-ply static eval before expanding.
    # Examining the most promising moves first maximises alpha-beta cutoffs,
    # effectively roughly doubling the search depth for the same node budget.
    # Source: stackoverflow.com/questions/tagged/minimax+alpha-beta
    def _quick_score(move):
        r, c = move
        board[r][c] = player
        s = _evaluate_position(board, maximizing_player)
        board[r][c] = EMPTY
        return s

    moves = sorted(moves, key=_quick_score,
                   reverse=(player == maximizing_player))

    best_move = moves[0]

    if player == maximizing_player:
        best_score = -float('inf')
        for move in moves:
            r, c = move
            board[r][c] = player
            score, _ = _minimax(board, other_player(player), maximizing_player, depth - 1, move, alpha, beta)
            board[r][c] = EMPTY
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
        return best_score, best_move
    else:
        best_score = float('inf')
        for move in moves:
            r, c = move
            board[r][c] = player
            score, _ = _minimax(board, other_player(player), maximizing_player, depth - 1, move, alpha, beta)
            board[r][c] = EMPTY
            if score < best_score:
                best_score, best_move = score, move
            beta = min(beta, best_score)
            if beta <= alpha:
                break
        return best_score, best_move


def make_best_heuristic(accuracy):
    """
    Returns a best_heuristic function that plays the optimal minimax move
    with probability `accuracy`, and a uniformly random legal move otherwise.

    `accuracy` should be a float in [0.0, 1.0].
      - 1.00 -> always plays the optimal move (hardest)
      - 0.50 -> plays optimally only half the time (as in the original script)

    The random coin is flipped *before* running the search, so the
    (relatively expensive) minimax search is skipped whenever its result
    would be discarded anyway.
    """
    def best_heuristic(board):
        moves = get_valid_moves(board)
        if not moves:
            return None

        # With probability (1 - accuracy), play a random move immediately
        # without running the expensive search.
        if random.random() >= accuracy:
            return random.choice(moves)

        empty_cells = len(moves)
        depth = empty_cells if empty_cells <= FULL_SEARCH_THRESHOLD else LOOKAHEAD_DEPTH

        _, move = _minimax(copy.deepcopy(board), PLAYER_Y, PLAYER_Y, depth)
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

        r, c = move
        board[r][c] = player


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
        sys.stdout.flush()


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
        'game': 'tictactoe_4x4',
        'board_size': BOARD_SIZE,
        'matches_per_level': [matches_for_accuracy(a) for a in ACCURACY_LEVELS],
        'accuracy_levels': ACCURACY_LEVELS,
        'full_search_threshold': FULL_SEARCH_THRESHOLD,
        'lookahead_depth': LOOKAHEAD_DEPTH,
        # Pairs rather than a dict: JSON would turn the int keys into strings.
        'run_weights': [list(item) for item in sorted(_RUN_WEIGHTS.items())],
        'fork_bonus': _FORK_BONUS,
        'cell_bonus': _CELL_BONUS,
        # Bump this whenever the evaluator's logic changes, so that counts
        # from an older evaluator are not mixed with new ones.
        'evaluator_version': 2,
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
    # Column headers
    level_headers = [f"{int(a * 100)}%" for a in ACCURACY_LEVELS]
    col_name  = "Name"
    col_total = "Score"
    wdl_label = "W/D/L %"

    # Pre-compute display data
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
            # Calculate rates
            win_rate = wins / level_matches
            draw_rate = draws / level_matches
            loss_rate = losses / level_matches

            # Format display string as percentages
            win_pct = f"{win_rate*100:.1f}"
            draw_pct = f"{draw_rate*100:.1f}"
            loss_pct = f"{loss_rate*100:.1f}"
            wdl_strings.append(f"{win_pct}/{draw_pct}/{loss_pct}")

            # Accumulate weighted rates
            reversed_accuracy = ACCURACY_LEVELS[-1 - i]

            w_win_sum += win_rate * accuracy
            w_draw_sum += draw_rate * accuracy
            w_loss_sum += loss_rate * reversed_accuracy

        # Calculate final comprehension score
        w_win = w_win_sum / weight_sum
        w_draw = w_draw_sum / weight_sum
        w_loss = w_loss_sum / weight_sum

        final_score = (w_win + w_draw - w_loss)
        total_score_str = f"{final_score:.4f}"

        display.append((name, wdl_strings, total_score_str))

    # Column widths
    name_width = max(len(col_name), max(len(d[0]) for d in display))
    wdl_width  = max(len(wdl_label), max(
        max(len(s) for s in d[1]) for d in display
    ))
    total_width = max(len(col_total), max(len(str(d[2])) for d in display))

    # Header row
    header_cells = [col_name.ljust(name_width)]
    for h in level_headers:
        header_cells.append(h.center(wdl_width))
    header_cells.append(col_total.center(total_width))
    header = " | ".join(header_cells)

    # Sub-header (W/D/L labels)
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