"""Shared plumbing for the N-Queens task scripts:

    n_queens_domain_reduction.py        (Task 3: domain reduction / forward checking)
    n_queens_constraint_violation.py    (Task 2: constraint violation detection)
    n_queens_attack_counting.py         (attack counting, several question types)
    n_queens_dead_end.py                (dead-end detection by forward checking)
    n_queens_heuristics.py              (MRV and LCV heuristics)

Each task script keeps its own configuration, prompt, item generation, parser
and scoring rubric. This module holds what they share: loading the dataset,
the LM Studio call, the log files, the resumable inference loop, the
stratified prompt limit and the judge report.

Board encodings
---------------
A board can be shown as a grid ("ROW 2: . . Q .") or as coordinates
("ROW 2: queen in column 3"). With more than one encoding in a task's
ENCODINGS, every item is asked once per encoding, the prompts of an item stay
together (also under MAX_PROMPTS_COUNT), and the judge adds a paired
comparison of the encodings.
"""
import csv
import json
import os
import re
import random
import sys
import time

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import answer_format  # noqa: E402

from n_queens import NQueens

# Fix stdout encoding for printing emojis on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

CSP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the CSP folder
DATASET_FILE = os.path.join(CSP_DIR, "Datasets", "n_queens", "instances.jsonl")
TIERS = ["small", "medium", "large"]
ALL_ENCODINGS = ["grid", "coordinates"]

# Sampling seed for the model only (does not affect the data)
_model_seed_rng = random.SystemRandom()


# ============================================================================
# DATASET
# ============================================================================

_CACHE = {}


def all_instances() -> dict:
    """{instance_id: NQueens} for the whole dataset, in file order."""
    if not _CACHE:
        for q in NQueens.load_jsonl(DATASET_FILE):
            _CACHE[q.instance_id] = q
    return _CACHE


def select_instances(sizes, per_size=None) -> list:
    """Instances of the chosen board sizes, in file order, at most ``per_size`` each."""
    out = []
    for n in sizes:
        group = [q for q in all_instances().values() if q.n == n]
        out.extend(group[:per_size] if per_size is not None else group)
    return out


def instance_index(q: NQueens) -> int:
    """0-based position of the instance among instances of its board size."""
    return [x.instance_id for x in all_instances().values() if x.n == q.n].index(q.instance_id)


def placement_from_json(text: str) -> dict:
    """'{"2": 3}' -> {2: 3}"""
    return {int(r): int(c) for r, c in json.loads(text).items()} if text else {}


def placement_to_json(placement: dict) -> str:
    return json.dumps({str(r): c for r, c in sorted(placement.items())})


# ============================================================================
# MODEL
# ============================================================================

def call_lm_studio(prompt: str, url: str, model: str, temperature: float) -> str:
    """Run the prompt on the SLM through the LM Studio API."""
    import requests
    response = requests.post(
        url,
        # max_tokens = the token limit run_inference set for this prompt (answer_format.token_limit)
        json=answer_format.lm_studio_payload(model, prompt, temperature, _model_seed_rng.randint(1, 10000000)),
    )
    if response.status_code != 200:
        print(f"LM Studio API Error: {response.status_code} - {response.text}")
    response.raise_for_status()
    data = response.json()
    answer_format.warn_if_cut(data)
    return data["choices"][0]["message"]["content"].strip()


def strip_reasoning(text: str) -> str:
    """The answer part of a reply: after the last </think> and after the last
    "FINAL ANSWER:" line (see answer_format.split_reply). Every parser reads this."""
    return answer_format.answer_part(text)


# ============================================================================
# FILES
# ============================================================================

class TaskFiles:
    """The four files of one task for one model, in CSP/<model>/."""

    def __init__(self, model: str, task: str):
        output_dir = os.path.join(CSP_DIR, model)
        os.makedirs(output_dir, exist_ok=True)
        self.llm_log = os.path.join(output_dir, f"llm_log_{task}.txt")
        self.csv_log = os.path.join(output_dir, f"llm_log_{task}.csv")
        self.judge_log = os.path.join(output_dir, f"judge_log_{task}.txt")
        self.progress = os.path.join(output_dir, f"progress_{task}.json")

    def save_to_log(self, message: str):
        with open(self.llm_log, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    def clear_logs(self):
        for path in (self.llm_log, self.csv_log):
            with open(path, "w", encoding="utf-8") as f:
                f.write("")

    def log_to_csv(self, row: dict):
        exists = os.path.isfile(self.csv_log) and os.path.getsize(self.csv_log) > 0
        with open(self.csv_log, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)


# ============================================================================
# PROMPT LIST
# ============================================================================

def expand_items(items: list, encodings: list, attempts: int) -> list:
    """One prompt per (attempt, item, encoding); the encodings of an item are consecutive.
    Every item needs instance_id, item_number, n and tier."""
    return [{**item, "encoding": enc, "attempt": attempt}
            for attempt in range(1, attempts + 1)
            for item in items
            for enc in encodings]


def stratified_limit(combinations: list, limit: int, seed, stratum_of, substratum_of=None) -> list:
    """Keep at most ``limit`` prompts, spread evenly over strata.

    The unit of selection is an item (all encodings of one attempt, instance and
    item number), so the encodings of an item are never split; the limit is
    rounded down to whole items (at least one item is kept). Deterministic:
    within each stratum, items are shuffled (seeded) inside each attempt, so
    every distinct item is used once before any is repeated. Strata are taken
    round-robin in order of first appearance, so their counts differ by at most
    one item.

    Args:
        stratum_of(combo) -> hashable stratum key, e.g. (fill level, n).
        substratum_of(combo) -> optional key; inside each stratum the shuffled
            items are interleaved round-robin over it (e.g. board size), so a
            small limit still covers many sizes.
    """
    rng = random.Random(f"{seed}:stratified")
    units, order = {}, []
    for c in combinations:
        key = (c["attempt"], c["instance_id"], c["item_number"])
        if key not in units:
            units[key] = []
            order.append(key)
        units[key].append(c)
    strata = []
    for k in order:
        s = stratum_of(units[k][0])
        if s not in strata:
            strata.append(s)
    queues = []
    for s in strata:
        keys = [k for k in order if stratum_of(units[k][0]) == s]
        ordered = []
        for attempt in sorted({k[0] for k in keys}):
            same = [k for k in keys if k[0] == attempt]
            rng.shuffle(same)
            if substratum_of:
                groups = {}
                for k in same:
                    groups.setdefault(substratum_of(units[k][0]), []).append(k)
                same = []
                while any(groups.values()):
                    for g in groups.values():
                        if g:
                            same.append(g.pop(0))
            ordered.extend(same)
        queues.append(ordered)

    picked = []
    while any(queues):
        for queue in queues:
            if not queue:
                continue
            unit = units[queue[0]]
            if picked and len(picked) + len(unit) > limit:
                queue.clear()
                continue
            picked.extend(unit)
            queue.pop(0)
            if len(picked) >= limit:
                return picked
    return picked


# ============================================================================
# INFERENCE LOOP
# ============================================================================

def run_inference(title: str, files: TaskFiles, make_combinations, build_prompt,
                  csv_fields, model_fn, describe, max_prompts=None, seed=0, stratum_of=None,
                  substratum_of=None):
    """Send every prompt to the model and log the raw responses (resumable).

    Args:
        make_combinations(): list of prompt dicts (only called on a fresh start).
        build_prompt(combo, instance) -> str
        csv_fields(combo, instance) -> dict of task-specific CSV columns.
        model_fn(prompt) -> response text.
        describe(combo) -> short text for the console / text log.
        max_prompts: None, or a stratified limit (see stratified_limit).
        stratum_of(combo): stratum key for the limit (default: board size).
        substratum_of(combo): optional interleaving key inside a stratum.
    """
    stratum_of = stratum_of or (lambda c: c["n"])
    print("=" * 80)
    print(f"{title} - SLM INFERENCE")
    print("=" * 80)

    state = None
    if os.path.exists(files.progress):
        try:
            with open(files.progress, "r", encoding="utf-8") as f:
                state = json.load(f)
            print(f"\n[INFO] Loaded progress from {files.progress}. Resuming...")
        except Exception as e:
            print(f"  ❌ ERROR loading progress file: {e}. Starting fresh.")
            state = None

    if state:
        combinations = state["combinations"]
        start_idx = state["next_idx"]
        files.save_to_log("=" * 80)
        files.save_to_log(f"RESUMING {title} LOG (from index {start_idx + 1})")
        files.save_to_log("=" * 80 + "\n")
    else:
        files.clear_logs()
        files.save_to_log("=" * 80)
        files.save_to_log(f"{title} LOG")
        files.save_to_log("=" * 80 + "\n")
        combinations = make_combinations()
        n_items = len({(c['attempt'], c['instance_id'], c['item_number']) for c in combinations})
        print(f"\n[STEP 1] Built {len(combinations)} prompts ({n_items} items x "
              f"{len({c['encoding'] for c in combinations})} encoding(s))")
        if max_prompts:
            combinations = stratified_limit(combinations, max_prompts, seed, stratum_of, substratum_of)
            counts = {}
            for c in combinations:
                counts[str(stratum_of(c))] = counts.get(str(stratum_of(c)), 0) + 1
            print(f"  Limited to {len(combinations)} prompts, stratified: "
                  + ", ".join(f"{s}={k}" for s, k in counts.items()))
        print(f"  Total prompts to be sent: {len(combinations)}")
        start_idx = 0

    instances = all_instances()
    print("\n[STEP 2] Processing prompts...\n")
    progress_bar = tqdm(enumerate(combinations[start_idx:], start_idx + 1),
                        total=len(combinations), initial=start_idx,
                        desc="Processing prompts", dynamic_ncols=True)
    for idx, combo in progress_bar:
        q = instances[combo["instance_id"]]
        answer_format.set_token_limit(answer_format.queens_token_limit(combo.get("n") or q.n))
        prompt = build_prompt(combo, q)
        header = f"{combo['instance_id']} item #{combo['item_number']} [{combo['encoding']}] {describe(combo)}"
        print(f"[{idx}/{len(combinations)}] {header}")
        print(prompt)

        start_time = time.time()
        try:
            response = model_fn(prompt)
            print("LLM's Complete, Unedited Response:", response)
        except Exception as e:
            response = f"ERROR: {e}"
            print(f"  ❌ Inference failed: {e}")
        print("-" * 80)
        duration = round(time.time() - start_time, 2)

        files.save_to_log(f"\n[{idx} - Attempt {combo['attempt']}] {header}")
        files.save_to_log(f"Prompt to the LLM: \n{prompt}")
        files.save_to_log(f"LLM's Complete, Unedited Response: \n{response}")

        files.log_to_csv({
            "Attempt": combo["attempt"],
            "Instance ID": combo["instance_id"],
            "Item #": combo["item_number"],
            "N": q.n,
            "Tier": combo["tier"],
            "Encoding": combo["encoding"],
            **csv_fields(combo, q),
            "Execution Time (s)": duration,
            "Prompt Length (chars)": len(prompt),
            "Response Length (chars)": len(response),
            "Raw Response": response,
        })

        with open(files.progress, "w", encoding="utf-8") as f:
            json.dump({"combinations": combinations, "next_idx": idx}, f, indent=4)

    if os.path.exists(files.progress):
        os.remove(files.progress)
    print("\n✅ SLM Inference completed.")


# ============================================================================
# JUDGE
# ============================================================================

def f1_counts(tp: int, n_pred: int, n_true: int):
    """(precision, recall, f1); both empty counts as a perfect match."""
    if n_pred == 0 and n_true == 0:
        return 1.0, 1.0, 1.0
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def breakdown(rows: list, key: str, title: str, metrics: list) -> str:
    """Average total score, perfect count and the task's metrics grouped by ``key``.

    ``metrics``: list of (label, column, kind); kind "bool" shows the share of
    rows whose column is "True", kind "mean" shows the column's average.
    """
    width = 50 + 15 * len(metrics)
    lines = ["", "=" * width, title, "=" * width,
             f"{'Group':<18} {'Judged':<8} {'Avg Total':<11} {'Perfect':<11} "
             + " ".join(f"{label:<14}" for label, *_ in metrics), "-" * width]
    groups = []
    for r in rows:
        if r.get(key, "") not in groups:
            groups.append(r.get(key, ""))
    for g in groups:
        grp = [r for r in rows if r.get(key, "") == g]
        n = len(grp)
        tot = sum(float(r["Total Score (100)"]) for r in grp) / n
        perfect = sum(float(r["Total Score (100)"]) >= 100 for r in grp)
        cells = []
        for _, col, kind in metrics:
            if kind == "bool":
                hits = sum(r[col] == "True" for r in grp)
                cells.append(f"{hits}/{n} ({100 * hits / n:.0f}%)")
            else:
                vals = [float(r[col]) for r in grp if r[col] not in ("", "None")]
                cells.append(f"{sum(vals) / len(vals):.2f}" if vals else "-")
        lines.append(f"{str(g):<18} {n:<8} {tot:<11.2f} {f'{perfect}/{n}':<11} "
                     + " ".join(f"{c:<14}" for c in cells))
    lines.append("=" * width)
    return "\n".join(lines)


def encoding_comparison(rows: list) -> str:
    """Paired comparison of the grid and coordinates prompt of the same item."""
    by_item = {}
    for r in rows:
        by_item.setdefault((r["Attempt"], r["Instance ID"], r["Item #"]), {})[r["Encoding"]] = r
    pairs = [(d["grid"], d["coordinates"]) for d in by_item.values() if "grid" in d and "coordinates" in d]
    lines = ["", "=" * 92, "PAIRED ENCODING COMPARISON (same item, grid vs coordinates)", "=" * 92]
    if not pairs:
        return "\n".join(lines + ["No item was judged in both encodings.", "=" * 92])

    def total(r):
        return float(r["Total Score (100)"])

    def summary(subset, label):
        n = len(subset)
        g = sum(total(a) for a, _ in subset) / n
        c = sum(total(b) for _, b in subset) / n
        gb = sum(total(a) > total(b) for a, b in subset)
        cb = sum(total(a) < total(b) for a, b in subset)
        return f"{label:<18} {n:<7} {g:<10.2f} {c:<13.2f} {g - c:<+10.2f} {gb:<12} {n - gb - cb:<6} {cb:<10}"

    lines += [f"{'Group':<18} {'Pairs':<7} {'Grid':<10} {'Coordinates':<13} {'Diff':<10} "
              f"{'Grid better':<12} {'Tie':<6} {'Coord better':<10}", "-" * 92, summary(pairs, "all")]
    for t in TIERS:
        subset = [p for p in pairs if p[0]["Tier"] == t]
        if subset:
            lines.append(summary(subset, f"tier={t}"))
    lines += ["(Diff = grid - coordinates average total score.)", "=" * 92]
    return "\n".join(lines)


def run_judge(title: str, files: TaskFiles, score_columns: list, score_row, metrics: list,
              extra_breakdowns=(), extra_report=None):
    """Score every row of the inference CSV and write the scores back to it.

    Every row is re-scored on each run (cheap and deterministic). Rows whose
    inference failed are left unscored and counted separately.

    Args:
        score_row(row, instance) -> (dict of score columns, detailed log text)
        metrics: see breakdown().
        extra_breakdowns: (column, title) or (column, title, group order).
        extra_report(judged rows) -> extra text for the final statistics.
    """
    print("=" * 80)
    print(f"{title} JUDGE  (100-point rubric, deterministic)")
    print("=" * 80)
    if not os.path.exists(files.csv_log) or os.path.getsize(files.csv_log) == 0:
        print(f"❌ CSV log file not found at {files.csv_log}. Run slm inference first.")
        return

    with open(files.csv_log, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    # drop score columns of an older rubric (e.g. "Format Score (10)") so they are not left stale
    stale = [c for c in fieldnames if c not in score_columns and re.search(r"(Score|Check) \(\d|Format Score", c)]
    fieldnames = [c for c in fieldnames if c not in stale]
    for row in rows:
        for c in stale:
            row.pop(c, None)
    fieldnames += [c for c in score_columns if c not in fieldnames]

    instances = all_instances()
    log = ["=" * 80, f"{title} JUDGE — DETAILED LOG", "=" * 80]
    judged, unjudged = [], []
    for i, row in enumerate(tqdm(rows, desc="Judging responses", dynamic_ncols=True), 1):
        for col in score_columns:
            row[col] = ""
        response = row.get("Raw Response", "") or ""
        if response.startswith("ERROR:") or not response.strip():
            row["Judge Note"] = "Inference error / empty response"
            unjudged.append(row)
            continue
        updates, detail = score_row(row, instances[row["Instance ID"]])
        row.update(updates)
        judged.append(row)
        log.append("\n".join([
            "", "=" * 80,
            f"[{i}] INSTANCE: {row['Instance ID']} ({row['N']}x{row['N']})   Item #{row['Item #']}   "
            f"Encoding: {row['Encoding']}   Attempt: {row['Attempt']}",
            f"TOTAL SCORE: {float(row['Total Score (100)']):.2f} / 100   ({row.get('Judge Note', '')})",
            "=" * 80, detail]))

    with open(files.csv_log, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for r in judged:                       # same text form as when read back from the CSV
        for k, v in list(r.items()):
            r[k] = "" if v is None else str(v)
        r["Board Size"] = f"{r['N']}x{r['N']}"

    n = len(judged)
    scores = [float(r["Total Score (100)"]) for r in judged]
    report = "\n".join([
        "", "=" * 80, "FINAL STATISTICS", "=" * 80,
        f"Total rows        : {len(rows)}",
        f"Judged            : {n}",
        f"Unjudged (errors) : {len(unjudged)}",
        f"Unparseable       : {sum(r.get('Parsed') == 'False' for r in judged)}",
        f"Average score     : {sum(scores) / n if n else 0:.2f} / 100",
        f"Perfect (100/100) : {sum(s >= 100 for s in scores)}"
        f"  ({100 * sum(s >= 100 for s in scores) / n if n else 0:.1f}%)",
    ])
    if extra_report and judged:
        report += "\n" + extra_report(judged)
    if judged:
        if len({r["Encoding"] for r in judged}) > 1:
            report += breakdown(sorted(judged, key=lambda r: ALL_ENCODINGS.index(r["Encoding"])),
                                "Encoding", "BREAKDOWN BY BOARD ENCODING", metrics)
        report += breakdown(sorted(judged, key=lambda r: int(r["N"])), "Board Size",
                            "BREAKDOWN BY BOARD SIZE", metrics)
        report += breakdown(sorted(judged, key=lambda r: TIERS.index(r["Tier"])), "Tier",
                            "BREAKDOWN BY SIZE TIER (small 4-6, medium 7-9, large 10-12)", metrics)
        for column, heading, *order in extra_breakdowns:
            if not any(r.get(column) for r in judged):
                continue                   # column missing (e.g. a CSV logged by an older version)
            rank = {g: i for i, g in enumerate(order[0])} if order else {}
            report += breakdown(sorted(judged, key=lambda r: rank.get(r.get(column, ""), len(rank))),
                                column, heading, metrics)
        if len({r["Encoding"] for r in judged}) > 1:
            report += encoding_comparison(judged)
    if unjudged:
        report += "\n\nUNJUDGED ROWS (inference error / empty response):\n" + "\n".join(
            f"  {r['Instance ID']} item #{r['Item #']} [{r['Encoding']}] attempt {r['Attempt']}: "
            f"{(r.get('Raw Response') or '')[:60]}" for r in unjudged)
    print(report)
    log.append(report)
    with open(files.judge_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"\n📄 Scores written to: {files.csv_log}")
    print(f"📄 Detailed judge log written to: {files.judge_log}")
