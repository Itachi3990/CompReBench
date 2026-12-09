"""Shared plumbing for the graph coloring task scripts:

    graph_coloring_violation.py         (Task 2: constraint violation detection)
    graph_coloring_domain_reduction.py  (Task 3: domain reduction / forward checking)
    graph_coloring_heuristics.py        (Task 4: MRV and LCV heuristics)
    graph_coloring_dead_end.py          (dead-end detection by forward checking)
    graph_coloring_structure.py         (structure questions: color class, clique /
                                         independent set, colors seen by a vertex)

Each task script keeps its own configuration, prompt, item generation, parser
and scoring rubric. This module only holds the parts they share: loading the
dataset, the LM Studio call, the log files, the resumable inference loop, the
stratified prompt limit and the judge report (including the comparison between
the weighted and the unweighted encoding of the same item).

Paired encodings
----------------
Every item (a graph plus a coloring state) is asked twice, once with edge
weights in the graph description ("V1 - V2 (weight 7)") and once without
("V1 - V2"). Weights never affect coloring, so any score difference between the
two prompts of the same item shows the effect of irrelevant information. The
two prompts of an item are always kept together, also when MAX_PROMPTS_COUNT
limits the run, so every comparison is paired.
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

from graph_coloring import GraphColoring

# Fix stdout encoding for printing emojis on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

CSP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the CSP folder
BASE_DIR = CSP_DIR
DATASET_FILE = os.path.join(CSP_DIR, "Datasets", "graph_coloring", "graphs.jsonl")
TIERS = ["small", "medium", "large"]
DENSITIES = ["sparse", "dense"]
ALL_ENCODINGS = ["weighted", "unweighted"]

# Sampling seed for the model only (does not affect the data)
_model_seed_rng = random.SystemRandom()


# ============================================================================
# DATASET
# ============================================================================

_GRAPH_CACHE = {}


def all_graphs() -> dict:
    """{graph_id: GraphColoring} for the whole dataset, in file order."""
    if not _GRAPH_CACHE:
        for g in GraphColoring.load_jsonl(DATASET_FILE):
            _GRAPH_CACHE[g.graph_id] = g
    return _GRAPH_CACHE


def select_graphs(tiers, densities, per_cell=None) -> list:
    """Graphs of the chosen tiers and density classes, in file order, at most
    ``per_cell`` of each (tier, density) combination (None = all)."""
    out = []
    for tier in tiers:
        for density in densities:
            cell = [g for g in all_graphs().values()
                    if g.meta["tier"] == tier and g.meta["density_label"] == density]
            out.extend(cell[:per_cell] if per_cell is not None else cell)
    return out


def graph_index(graph: GraphColoring) -> int:
    """0-based position of the graph within its (tier, density) cell."""
    cell = [g.graph_id for g in all_graphs().values()
            if g.meta["tier"] == graph.meta["tier"]
            and g.meta["density_label"] == graph.meta["density_label"]]
    return cell.index(graph.graph_id)


def coloring_from_json(text: str) -> dict:
    return json.loads(text) if text else {}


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
        output_dir = os.path.join(BASE_DIR, model)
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
    """One prompt per (attempt, item, encoding). The encodings of an item are
    consecutive, so a run that stops early still leaves complete pairs.

    Every item needs graph_id, item_number, tier and density_label."""
    return [{**item, "encoding": enc, "attempt": attempt}
            for attempt in range(1, attempts + 1)
            for item in items
            for enc in encodings]


def stratified_limit(combinations: list, limit: int, seed, substratum_of=None) -> list:
    """Keep at most ``limit`` prompts, spread evenly over (tier, density).

    The unit of selection is an item, i.e. all encodings of one (attempt, graph,
    item number), so the weighted/unweighted pair of an item is never split; the
    limit is therefore rounded down to whole items (at least one item is kept).
    Deterministic: within each stratum, items are shuffled (seeded) inside each
    attempt, so every distinct item is used once before any is repeated. Strata
    are then taken round-robin, so their counts differ by at most one item.

    substratum_of(combo) -> optional key; inside each stratum the shuffled items
    are interleaved round-robin over it (e.g. question type), so a small limit
    still covers every group.
    """
    rng = random.Random(f"{seed}:stratified")
    units, order = {}, []
    for c in combinations:
        key = (c["attempt"], c["graph_id"], c["item_number"])
        if key not in units:
            units[key] = []
            order.append(key)
        units[key].append(c)

    strata = sorted({(units[k][0]["tier"], units[k][0]["density_label"]) for k in order},
                    key=lambda s: (TIERS.index(s[0]) if s[0] in TIERS else 99,
                                   DENSITIES.index(s[1]) if s[1] in DENSITIES else 99))
    queues = []
    for si, stratum in enumerate(strata):
        keys = [k for k in order if (units[k][0]["tier"], units[k][0]["density_label"]) == stratum]
        ordered = []
        for attempt in sorted({k[0] for k in keys}):
            same = [k for k in keys if k[0] == attempt]
            rng.shuffle(same)
            if substratum_of:
                groups = {}
                for k in same:
                    groups.setdefault(substratum_of(units[k][0]), []).append(k)
                names = sorted(groups, key=str)              # each stratum starts one group later,
                names = names[si % len(names):] + names[:si % len(names)]   # so groups balance overall
                same = []
                while any(groups.values()):
                    for g in (groups[x] for x in names):
                        if g:
                            same.append(g.pop(0))
            ordered.extend(same)
        queues.append(ordered)

    picked = []
    while any(queues):
        progressed = False
        for queue in queues:
            if not queue:
                continue
            unit = units[queue[0]]
            if picked and len(picked) + len(unit) > limit:
                queue.clear()
                continue
            picked.extend(unit)
            queue.pop(0)
            progressed = True
            if len(picked) >= limit:
                return picked
        if not progressed:
            break
    return picked


# ============================================================================
# INFERENCE LOOP
# ============================================================================

def run_inference(title: str, files: TaskFiles, make_combinations, build_prompt,
                  csv_fields, model_fn, describe, max_prompts=None, seed=0, substratum_of=None):
    """Send every prompt to the model and log the raw responses (resumable).

    Args:
        make_combinations(): list of prompt dicts (only called on a fresh start).
        build_prompt(combo, graph) -> str
        csv_fields(combo, graph) -> dict of task-specific CSV columns.
        model_fn(prompt) -> response text.
        describe(combo) -> short text for the console / text log.
        max_prompts: None, or a stratified limit (see stratified_limit).
        substratum_of: optional, see stratified_limit.
    """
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
        print(f"\n[STEP 1] Built {len(combinations)} prompts "
              f"({len({(c['attempt'], c['graph_id'], c['item_number']) for c in combinations})} items "
              f"x {len({c['encoding'] for c in combinations})} encodings)")
        if max_prompts:
            combinations = stratified_limit(combinations, max_prompts, seed, substratum_of)
            counts = {}
            for c in combinations:
                stratum = c["tier"] + " " + c["density_label"]
                counts[stratum] = counts.get(stratum, 0) + 1
            print(f"  Limited to {len(combinations)} prompts, stratified by tier and density: "
                  + ", ".join(f"{s}={k}" for s, k in counts.items()))
        print(f"  Total prompts to be sent: {len(combinations)}")
        start_idx = 0

    graphs = all_graphs()
    print("\n[STEP 2] Processing prompts...\n")
    progress_bar = tqdm(enumerate(combinations[start_idx:], start_idx + 1),
                        total=len(combinations), initial=start_idx,
                        desc="Processing prompts", dynamic_ncols=True)
    for idx, combo in progress_bar:
        graph = graphs[combo["graph_id"]]
        answer_format.set_token_limit(answer_format.graph_token_limit(graph.num_vertices, len(graph.colors)))
        prompt = build_prompt(combo, graph)
        header = f"{combo['graph_id']} item #{combo['item_number']} [{combo['encoding']}] {describe(combo)}"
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
            "Graph ID": combo["graph_id"],
            "Item #": combo["item_number"],
            "Tier": combo["tier"],
            "Density": combo["density_label"],
            "Vertices": graph.num_vertices,
            "Edges": graph.num_edges,
            "Colors": json.dumps(graph.colors),
            "Encoding": combo["encoding"],
            **csv_fields(combo, graph),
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


def encoding_comparison(rows: list, metrics: list) -> str:
    """Paired comparison of the weighted and unweighted prompt of the same item."""
    by_item = {}
    for r in rows:
        by_item.setdefault((r["Attempt"], r["Graph ID"], r["Item #"]), {})[r["Encoding"]] = r
    pairs = [(d["weighted"], d["unweighted"]) for d in by_item.values()
             if "weighted" in d and "unweighted" in d]
    lines = ["", "=" * 92, "PAIRED ENCODING COMPARISON (same item, with vs without edge weights)", "=" * 92]
    if not pairs:
        lines += ["No item was judged in both encodings.", "=" * 92]
        return "\n".join(lines)

    def total(r):
        return float(r["Total Score (100)"])

    def summary(subset, label):
        n = len(subset)
        w = sum(total(a) for a, _ in subset) / n
        u = sum(total(b) for _, b in subset) / n
        better_w = sum(total(a) > total(b) for a, b in subset)
        better_u = sum(total(a) < total(b) for a, b in subset)
        return (f"{label:<18} {n:<7} {w:<12.2f} {u:<14.2f} {w - u:<+10.2f} "
                f"{better_w:<10} {n - better_w - better_u:<6} {better_u:<10}")

    lines += [f"{'Group':<18} {'Pairs':<7} {'Weighted':<12} {'Unweighted':<14} {'Diff':<10} "
              f"{'W better':<10} {'Tie':<6} {'U better':<10}", "-" * 92,
              summary(pairs, "all")]
    for field, values in (("Tier", TIERS), ("Density", DENSITIES)):
        for v in values:
            subset = [p for p in pairs if p[0][field] == v]
            if subset:
                lines.append(summary(subset, f"{field.lower()}={v}"))
    lines.append("-" * 92)
    for label, col, kind in metrics:
        if kind == "bool":
            w = sum(a[col] == "True" for a, _ in pairs)
            u = sum(b[col] == "True" for _, b in pairs)
            lines.append(f"{label:<28} weighted {w}/{len(pairs)}   unweighted {u}/{len(pairs)}")
        else:
            w = [float(a[col]) for a, _ in pairs if a[col] not in ("", "None")]
            u = [float(b[col]) for _, b in pairs if b[col] not in ("", "None")]
            if w and u:
                lines.append(f"{label:<28} weighted {sum(w) / len(w):.2f}   unweighted {sum(u) / len(u):.2f}")
    lines.append("(Diff = weighted - unweighted average total score; negative means the weights hurt.)")
    lines.append("=" * 92)
    return "\n".join(lines)


def run_judge(title: str, files: TaskFiles, score_columns: list, score_row, metrics: list,
              extra_breakdowns=(), extra_report=None):
    """Score every row of the inference CSV and write the scores back to it.

    Every row is re-scored on each run (cheap and deterministic). Rows whose
    inference failed are left unscored and counted separately.

    Args:
        score_row(row, graph) -> (dict of score columns, detailed log text)
        metrics: see breakdown().
        extra_breakdowns: (column, title) or (column, title, group order) for
            task-specific breakdowns.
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

    graphs = all_graphs()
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
        graph = graphs[row["Graph ID"]]
        updates, detail = score_row(row, graph)
        row.update(updates)
        judged.append(row)
        log.append("\n".join([
            "", "=" * 80,
            f"[{i}] GRAPH: {row['Graph ID']} ({row['Tier']}, {row['Density']}, "
            f"{row['Vertices']} vertices, {row['Edges']} edges)   Item #{row['Item #']}   "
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
        r["Tier / Density"] = f"{r['Tier']} {r['Density']}"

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
        tier_rank = {t: i for i, t in enumerate(TIERS)}
        dens_rank = {d: i for i, d in enumerate(DENSITIES)}
        report += breakdown(sorted(judged, key=lambda r: ALL_ENCODINGS.index(r["Encoding"])),
                            "Encoding", "BREAKDOWN BY ENCODING (with / without edge weights)", metrics)
        report += breakdown(sorted(judged, key=lambda r: (tier_rank.get(r["Tier"], 9),
                                                          dens_rank.get(r["Density"], 9))),
                            "Tier / Density", "BREAKDOWN BY SIZE TIER AND DENSITY", metrics)
        report += breakdown(sorted(judged, key=lambda r: tier_rank.get(r["Tier"], 9)),
                            "Tier", "BREAKDOWN BY SIZE TIER", metrics)
        report += breakdown(sorted(judged, key=lambda r: dens_rank.get(r["Density"], 9)),
                            "Density", "BREAKDOWN BY DENSITY", metrics)
        for column, heading, *order in extra_breakdowns:
            if not any(r.get(column) for r in judged):
                continue                   # column missing (e.g. a CSV logged by an older version)
            rank = {g: i for i, g in enumerate(order[0])} if order else {}
            report += breakdown(sorted(judged, key=lambda r: rank.get(r.get(column, ""), len(rank))),
                                column, heading, metrics)
        report += encoding_comparison(judged, metrics)
    if unjudged:
        report += "\n\nUNJUDGED ROWS (inference error / empty response):\n" + "\n".join(
            f"  {r['Graph ID']} item #{r['Item #']} [{r['Encoding']}] attempt {r['Attempt']}: "
            f"{(r.get('Raw Response') or '')[:60]}" for r in unjudged)
    print(report)
    log.append(report)
    with open(files.judge_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"\n📄 Scores written to: {files.csv_log}")
    print(f"📄 Detailed judge log written to: {files.judge_log}")
