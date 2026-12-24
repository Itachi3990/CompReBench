# CompReBench

## Pipeline for Computationally Verifiable Turn-Based Games

For each to-be-benchmarked model:

1. **Prompting (No Internet):** In a single prompt (`prompt.md`), explain all rules of a turn-based game in detail (moves, board state representation, win/lose/draw conditions, and search/depth/node limits) using an unconventional framing so the underlying game is not trivially recognized by name. Ask the model to write a Python heuristic function named `myHeuristic` adhering to the specified board and function contract, explicitly instructing it not to use the internet.

2. **Varying-Accuracy Evaluation (`eval.py`):** Evaluate the generated heuristic (`'X'`) against a strong built-in engine (`'Y'`) across 5 accuracy levels: `50%`, `65%`, `80%`, `95%`, and `100%`.
   - At accuracy level $a \in \{0.50, 0.65, 0.80, 0.95, 1.00\}$, on each evaluator move the built-in engine plays its search-selected optimal move with probability $a$, and otherwise plays a uniformly random legal move (`random.choice(moves)`).
   - Which player makes the opening move (`'X'` or `'Y'`) alternates every match for fairness. Any exception or invalid move returned by a heuristic forfeits that match.

3. **Match Budget, Checkpointing & Results File:** Run `2,038` matches at each of `50%`, `65%`, `80%`, and `95%` evaluator accuracy, and `100` matches at `100%` evaluator accuracy (`8,252` matches total per heuristic).
   - Progress is atomically checkpointed to JSON every `10` games and at the end of each accuracy level (persisting game/engine configuration, per-file SHA-256 hashes, per-level W/D/L counts, and Python RNG state).
   - Re-running resumes seamlessly from `/kaggle/working`, `RESUME_FROM`, or `/kaggle/input`: already-evaluated heuristics are skipped without re-playing, partially evaluated heuristics resume from their exact match and RNG state, and edited heuristic files are automatically re-evaluated from scratch.
   - The final formatted scores table is both printed to stdout and atomically saved to a text file (`results.txt` / `RESULTS_FILE`, updated after each completed heuristic and upon completion).

4. **Comprehensibility Score:** Let $a = [0.50, 0.65, 0.80, 0.95, 1.00]$ and $W = \sum_{i=0}^{4} a_i = 3.90$. Using each level's win, draw, and loss rates ($\text{win\_rate}_i, \text{draw\_rate}_i, \text{loss\_rate}_i$, normalized over `2,038` matches for $i \in \{0, 1, 2, 3\}$ and `100` matches for $i = 4$):
   - Weighted win rate: $w_{\text{win}} = \frac{1}{W} \sum_{i=0}^{4} a_i \cdot \text{win\_rate}_i$
   - Weighted draw rate: $w_{\text{draw}} = \frac{1}{W} \sum_{i=0}^{4} a_i \cdot \text{draw\_rate}_i$
   - Reverse-weighted loss rate (penalizing losses at lower opponent accuracy more heavily): $w_{\text{loss}} = \frac{1}{W} \sum_{i=0}^{4} a_{4-i} \cdot \text{loss\_rate}_i$
   - **Final Comprehensibility Score:**
     $$\text{Score} = w_{\text{win}} + w_{\text{draw}} - w_{\text{loss}} \in [-1, 1]$$