"""
Tic-Tac-Toe Heuristic Evaluator
================================

This script batch-evaluates a folder of externally-supplied heuristic
functions against a strong built-in heuristic, 63,680 games each
(12,736 games at each of 5 evaluator accuracy levels), and prints
each test taker's scores in a table. Progress is checkpointed to a JSON
file so an interrupted run (e.g. on Kaggle) can be resumed.

BOARD INTERFACE CONTRACT
-------------------------
A board is a 3x3 list of lists (rows, then columns), e.g.:

    board[0] = [row0col0, row0col1, row0col2]
    board[1] = [row1col0, row1col1, row1col2]
    board[2] = [row2col0, row2col1, row2col2]

Each cell holds one of:
    ''   -> empty cell
    'X'  -> X has been placed there
    'Y'  -> Y has been placed there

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
a tuple (row, col) with 0 <= row < 3 and 0 <= col < 3, identifying an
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
For each test taker's file, 63,680 games are played against the built-in
heuristic -- 12,736 games at each of 5 evaluator accuracy levels:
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
63,680 games are played. Every REPORT_EVERY (500) matches within an
accuracy level -- and at the end of each level -- the running win / draw /
loss rates for that level are printed on their own line. Once every file
has been evaluated, a final table of scores at each accuracy level -- plus
a grand total -- is printed. The progress bar and the running rates can
each be switched off with LOG_PROGRESS_BAR and LOG_RATES.

CHECKPOINTING
-------------
Progress is written to CHECKPOINT_FILE (JSON) every CHECKPOINT_EVERY (500)
matches and at the end of every accuracy level. Re-running the script picks
up where it left off: finished test takers are not re-played, and a test
taker interrupted mid-level resumes from its last checkpointed match. The
random number generator state is saved too, so a resumed run continues the
same random sequence it would have used had it not been interrupted.

  - Writes are atomic (temp file + rename), so a kill mid-write cannot
    corrupt the checkpoint.
  - Each test taker's file is fingerprinted (SHA-256). If a file changes
    after it was checkpointed, that test taker is re-evaluated from scratch.
  - If MATCHES_PER_LEVEL or ACCURACY_LEVELS change, the old checkpoint is
    incompatible and the script stops rather than mixing results; delete
    the checkpoint file to start over.
  - On Kaggle, /kaggle/working is wiped when a session ends. To resume in a
    new session, download the checkpoint (or save it as a dataset) and point
    RESUME_FROM at the uploaded copy; it is only read when CHECKPOINT_FILE
    does not exist yet.
"""

import copy
import glob
import hashlib
import importlib.util
import json
import os
import random
import sys

# ---------------------------------------------------------------------------
# Board / game primitives
# ---------------------------------------------------------------------------

EMPTY = ''
PLAYER_X = 'X'
PLAYER_Y = 'Y'

MATCHES_PER_LEVEL = 9604
HEURISTICS_DIR = 'heuristics'

# Evaluator accuracy levels: probability of playing the optimal move.
ACCURACY_LEVELS = [0.50, 0.65, 0.80, 0.95, 1.00]
TOTAL_MATCHES = MATCHES_PER_LEVEL * len(ACCURACY_LEVELS)  # 63,680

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
# triggers both, even when it doesn't land on a multiple of these numbers
# (12,736 is not a multiple of 500).
REPORT_EVERY = 500
CHECKPOINT_EVERY = 500

# JSON file progress is saved to. Must be writable -- on Kaggle use a path
# under /kaggle/working (the default relative path lands there when the
# notebook's working directory is /kaggle/working).
CHECKPOINT_FILE = 'eval_checkpoint.json'

# Optional read-only checkpoint to seed from when CHECKPOINT_FILE does not
# exist yet, e.g. one saved from a previous Kaggle session and attached as a
# dataset: '/kaggle/input/<your-dataset>/eval_checkpoint.json'.
RESUME_FROM = None

# Bump if the checkpoint layout ever changes.
CHECKPOINT_VERSION = 1


def create_board():
    return [[EMPTY, EMPTY, EMPTY] for _ in range(3)]


def get_valid_moves(board):
    return [(r, c) for r in range(3) for c in range(3) if board[r][c] == EMPTY]


def is_valid_move(board, move):
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if not (isinstance(r, int) and isinstance(c, int)):
        return False
    if not (0 <= r < 3 and 0 <= c < 3):
        return False
    return board[r][c] == EMPTY


def check_winner(board):
    lines = []
    for i in range(3):
        lines.append([board[i][0], board[i][1], board[i][2]])          # rows
        lines.append([board[0][i], board[1][i], board[2][i]])          # cols
    lines.append([board[0][0], board[1][1], board[2][2]])              # diag
    lines.append([board[0][2], board[1][1], board[2][0]])              # anti-diag

    for line in lines:
        if line[0] != EMPTY and line[0] == line[1] == line[2]:
            return line[0]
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
# Strong built-in heuristic: minimax with alpha-beta pruning + variable randomness
# ---------------------------------------------------------------------------

def _minimax(board, player, maximizing_player, alpha=-float('inf'), beta=float('inf')):
    """
    Returns (score, move) for `player` to move, from the perspective of
    `maximizing_player` (score > 0 favors maximizing_player winning,
    score < 0 favors the opponent, 0 is a draw).
    """
    winner = check_winner(board)
    if winner == maximizing_player:
        return 1, None
    if winner == other_player(maximizing_player):
        return -1, None
    if is_draw(board):
        return 0, None

    moves = get_valid_moves(board)
    best_move = moves[0]

    if player == maximizing_player:
        best_score = -float('inf')
        for move in moves:
            r, c = move
            board[r][c] = player
            score, _ = _minimax(board, other_player(player), maximizing_player, alpha, beta)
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
            score, _ = _minimax(board, other_player(player), maximizing_player, alpha, beta)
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
    """
    def best_heuristic(board):
        moves = get_valid_moves(board)
        if not moves:
            return None

        _, move = _minimax(copy.deepcopy(board), PLAYER_Y, PLAYER_Y)
        if move is None:
            move = random.choice(moves)

        # With probability (1 - accuracy), override with a random move.
        if random.random() >= accuracy:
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
    win_pct = wins / played * 100
    draw_pct = draws / played * 100
    loss_pct = losses / played * 100
    tag = '  (level complete)' if played == MATCHES_PER_LEVEL else ''
    print(f"  {name} | evaluator {int(accuracy * 100)}% | "
          f"{played}/{MATCHES_PER_LEVEL} matches | "
          f"W {win_pct:.1f}%  D {draw_pct:.1f}%  L {loss_pct:.1f}%{tag}")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
#
# Checkpoint layout (JSON):
#
#   {
#     "version": 1,
#     "config": {"matches_per_level": 9604, "accuracy_levels": [...]},
#     "rng_state": [...],                  # random.getstate(), JSON-ified
#     "test_takers": {
#       "Jane Doe": {
#         "file_hash": "<sha256 of Jane Doe.py>",
#         "level_results": [[w, d, l], ...],   # one per *finished* level
#         "current": {"played": n, "wins": w, "draws": d, "losses": l}
#                    or null,                  # the level in progress
#         "done": false
#       },
#       ...
#     }
#   }

def _current_config():
    return {
        'matches_per_level': MATCHES_PER_LEVEL,
        'accuracy_levels': ACCURACY_LEVELS,
    }


def _rng_state_to_json(state):
    # random.getstate() -> (version, tuple_of_625_ints, gauss_next)
    version, internal, gauss_next = state
    return [version, list(internal), gauss_next]


def _rng_state_from_json(data):
    version, internal, gauss_next = data
    return (version, tuple(internal), gauss_next)


def new_checkpoint():
    return {
        'version': CHECKPOINT_VERSION,
        'config': _current_config(),
        'rng_state': None,
        'test_takers': {},
    }


def load_checkpoint():
    """
    Loads CHECKPOINT_FILE (or RESUME_FROM if the former doesn't exist yet)
    and restores the RNG state. Returns a fresh checkpoint if neither exists.
    Exits if the checkpoint is unreadable or was made with different settings.
    """
    source = None
    if os.path.exists(CHECKPOINT_FILE):
        source = CHECKPOINT_FILE
    elif RESUME_FROM and os.path.exists(RESUME_FROM):
        source = RESUME_FROM

    if source is None:
        return new_checkpoint()

    try:
        with open(source, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"Could not read checkpoint '{source}': {exc}\n"
                         f"Delete or fix it to start over.\n")
        sys.exit(1)

    if data.get('version') != CHECKPOINT_VERSION or data.get('config') != _current_config():
        sys.stderr.write(
            f"Checkpoint '{source}' was made with different settings "
            f"(version / MATCHES_PER_LEVEL / ACCURACY_LEVELS).\n"
            f"Delete it to start over, or restore the original settings.\n")
        sys.exit(1)

    if data.get('rng_state') is not None:
        random.setstate(_rng_state_from_json(data['rng_state']))

    data.setdefault('test_takers', {})
    print(f"Resuming from checkpoint '{source}'.")
    return data


def save_checkpoint(checkpoint):
    """
    Atomically writes the checkpoint to CHECKPOINT_FILE: the data goes to a
    temp file first, which then replaces the real file in one step, so an
    interruption mid-write leaves the previous checkpoint intact.
    """
    checkpoint['rng_state'] = _rng_state_to_json(random.getstate())

    directory = os.path.dirname(os.path.abspath(CHECKPOINT_FILE))
    os.makedirs(directory, exist_ok=True)
    tmp_path = CHECKPOINT_FILE + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, CHECKPOINT_FILE)


def file_sha256(filepath):
    """Fingerprint of a heuristic file, used to detect edits between runs."""
    with open(filepath, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def get_checkpoint_entry(checkpoint, name, file_hash):
    """
    Returns the checkpoint entry for `name`, creating a fresh one if there is
    none, or if the heuristic file has changed since it was checkpointed.
    """
    entry = checkpoint['test_takers'].get(name)
    if entry is not None and entry.get('file_hash') != file_hash:
        sys.stderr.write(f"'{name}' has changed since it was checkpointed; "
                         f"re-evaluating it from scratch.\n")
        entry = None
    if entry is None:
        entry = {
            'file_hash': file_hash,
            'level_results': [],
            'current': None,
            'done': False,
        }
        checkpoint['test_takers'][name] = entry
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
    Plays MATCHES_PER_LEVEL games at each accuracy level in ACCURACY_LEVELS
    (TOTAL_MATCHES games in total) of heuristic_func (always 'X') vs. the
    evaluator (always 'Y'). Returns a list of (wins, draws, losses) tuples,
    one per accuracy level.

    `entry` is this test taker's record inside `checkpoint`; play resumes
    from whatever it already holds (finished levels are skipped, a partly
    played level continues from its next match). The entry is updated as
    games are played and the checkpoint is saved every CHECKPOINT_EVERY
    matches and at the end of each level.
    """
    level_results = entry['level_results']  # finished levels, as [w, d, l]
    start_level = len(level_results)

    # Overall match counter (for the progress bar), including resumed work.
    match_index = start_level * MATCHES_PER_LEVEL
    if entry['current'] is not None:
        match_index += entry['current']['played']
    if match_index > 0:
        print(f"Resuming '{name}' from match {match_index}/{TOTAL_MATCHES}.")

    for level_idx in range(start_level, len(ACCURACY_LEVELS)):
        accuracy = ACCURACY_LEVELS[level_idx]
        evaluator = make_best_heuristic(accuracy)

        # Running tallies for this level; restored from the checkpoint if
        # this level was already partly played.
        if entry['current'] is None:
            entry['current'] = {'played': 0, 'wins': 0, 'draws': 0, 'losses': 0}
        current = entry['current']

        for i in range(current['played'] + 1, MATCHES_PER_LEVEL + 1):
            match_index += 1
            # Alternate who opens each match for fairness. (Uses the match
            # number within the level, so the pattern survives a resume.)
            starting_symbol = PLAYER_X if i % 2 == 1 else PLAYER_Y
            result = play_match(heuristic_func, evaluator, starting_symbol)

            if result == PLAYER_X:
                current['wins'] += 1
            elif result == 'draw':
                current['draws'] += 1
            else:
                current['losses'] += 1
            current['played'] = i

            print_progress(name, match_index, TOTAL_MATCHES)

            level_done = (i == MATCHES_PER_LEVEL)

            # Interim W/D/L rates every REPORT_EVERY matches, and at level end.
            if i % REPORT_EVERY == 0 or level_done:
                print_interim_report(name, accuracy, i,
                                     current['wins'], current['draws'], current['losses'],
                                     bar_finished=(match_index == TOTAL_MATCHES))

            if level_done:
                # Move the finished level into level_results and clear the
                # in-progress record in the same save, so a resume never sees
                # a level both finished and in progress.
                level_results.append([current['wins'], current['draws'], current['losses']])
                entry['current'] = None
                if len(level_results) == len(ACCURACY_LEVELS):
                    entry['done'] = True
                save_checkpoint(checkpoint)
            elif i % CHECKPOINT_EVERY == 0:
                save_checkpoint(checkpoint)

    return [tuple(r) for r in level_results]


# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------

def print_results_table(results):
    """
    Prints a formatted table with per-accuracy-level W/D/L breakdown and a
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
            # Calculate rates
            win_rate = wins / MATCHES_PER_LEVEL
            draw_rate = draws / MATCHES_PER_LEVEL
            loss_rate = losses / MATCHES_PER_LEVEL
            
            # Format display string as percentages
            win_pct = f"{win_rate*100:.1f}"
            draw_pct = f"{draw_rate*100:.1f}"
            loss_pct = f"{loss_rate*100:.1f}"
            wdl_strings.append(f"{win_pct}/{draw_pct}/{loss_pct}")
            
            # Accumulate weighted rates
            accuracy = ACCURACY_LEVELS[i]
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

    print()
    print(header)
    print(sub_header)
    print(separator)

    for name, wdl_strings, total_score in display:
        row_cells = [name.ljust(name_width)]
        for s in wdl_strings:
            row_cells.append(s.center(wdl_width))
        row_cells.append(str(total_score).center(total_width))
        print(" | ".join(row_cells))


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

    # Load previous progress (if any) -- also restores the RNG state.
    checkpoint = load_checkpoint()

    results = []

    for filepath in filepaths:
        name = os.path.splitext(os.path.basename(filepath))[0]
        entry = get_checkpoint_entry(checkpoint, name, file_sha256(filepath))

        # Already fully evaluated in an earlier run: reuse stored results
        # without importing or re-playing the file.
        if entry['done']:
            print(f"'{name}': already evaluated (loaded from checkpoint).")
            results.append((name, [tuple(r) for r in entry['level_results']]))
            continue

        try:
            heuristic_func = load_heuristic_from_file(filepath)
        except Exception as exc:
            sys.stderr.write(f"Skipping '{name}': {exc}\n")
            continue

        level_results = evaluate_heuristic(name, heuristic_func, entry, checkpoint)
        results.append((name, level_results))

    if not results:
        sys.stderr.write("No heuristics could be evaluated.\n")
        sys.exit(1)

    print_results_table(results)


if __name__ == '__main__':
    main()
