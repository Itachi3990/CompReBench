"""Writes every prompt of the 18 CSP tasks into one JSONL file.

    python CSP/prompt_generator.py

Each task's own run_slm_inference() is run with its model call replaced by a
recorder, so the prompts, their order, the MAX_PROMPTS_COUNT sampling and the
CSV columns are exactly those of a normal run. Nothing is sent to any model and
the model folders (CSP/<model>/) are not touched: the task's logs go to a
temporary folder that is deleted afterwards.

Output: CSP/claude_runs/prompts.jsonl, one JSON object per line:
    {"id": "gc_heuristics#17", "task": "gc_heuristics",
     "script": "graph_coloring/graph_coloring_heuristics.py", "index": 17,
     "max_tokens": 7424,   # the reply-token limit the task sends with this prompt (answer_format)
     "prompt": "...", "row": {...the task's CSV columns, used by the judge...}}
plus CSP/claude_runs/prompts_meta.json with the settings and counts.
JSONL is used because prompts are long and multi-line, a reader can stream it,
and each line stands alone.

claude.py reads this file. The helpers below (TASKS, load_task, redirect_outputs,
judge_function) are shared with it.
"""
import contextlib
import csv
import importlib
import json
import os
import shutil
import sys
import tempfile
import time

# ============================================================================
# SETTINGS
# ============================================================================
MAX_PROMPTS_COUNT = None      # None = ALL prompts of every task; a number = the same
                              # stratified sample each task script would send (e.g. 24)

CSP_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CSP_DIR, "claude_runs")
PROMPTS_FILE = os.path.join(OUT_DIR, "prompts.jsonl")
META_FILE = os.path.join(OUT_DIR, "prompts_meta.json")

if CSP_DIR not in sys.path:
    sys.path.insert(0, CSP_DIR)
import answer_format          # the same module the task scripts use (they set its token limit)
answer_format.ADD_CLOSING_REMINDER = False   # prompts.jsonl (Claude, GPT) keeps the original prompt ending

TASKS = [                     # path inside CSP/; the run order
    "sudoku/sudoku_domain_reduction.py",
    "sudoku/sudoku_constraint_violation.py",
    "sudoku/sudoku_heuristics.py",
    "sudoku/sudoku_dead_end.py",
    "sudoku/sudoku_structure.py",
    "sudoku/sudoku_domain_restoration.py",
    "graph_coloring/graph_coloring_violation.py",
    "graph_coloring/graph_coloring_domain_reduction.py",
    "graph_coloring/graph_coloring_heuristics.py",
    "graph_coloring/graph_coloring_dead_end.py",
    "graph_coloring/graph_coloring_structure.py",
    "graph_coloring/graph_coloring_domain_restoration.py",
    "n_queens/n_queens_domain_reduction.py",
    "n_queens/n_queens_constraint_violation.py",
    "n_queens/n_queens_attack_counting.py",
    "n_queens/n_queens_dead_end.py",
    "n_queens/n_queens_heuristics.py",
    "n_queens/n_queens_domain_restoration.py",
]

PLACEHOLDER = "<<PROMPT_GENERATOR_PLACEHOLDER>>"
# CSV columns that belong to the model's reply; claude.py fills them in
RESPONSE_COLUMNS = ("Execution Time (s)", "Response Length (chars)", "Raw Response")


# ============================================================================
# SHARED HELPERS (also used by claude.py)
# ============================================================================

def load_task(script: str):
    """Import a task script (e.g. "sudoku/sudoku_heuristics.py") as a module."""
    folder, filename = os.path.split(script)
    path = os.path.join(CSP_DIR, folder)
    if path not in sys.path:
        sys.path.insert(0, path)
    with contextlib.redirect_stdout(open(os.devnull, "w", encoding="utf-8")):
        return importlib.import_module(filename[:-3])


def task_name(module) -> str:
    """The name the task uses in its log files, e.g. "gc_heuristics"."""
    csv_path = module.files.csv_log if hasattr(module, "files") else module.LLM_CSV_LOG_FILE
    return os.path.basename(csv_path)[len("llm_log_"):-len(".csv")]


def redirect_outputs(module, folder: str):
    """Make the task read and write its four log files in ``folder``."""
    os.makedirs(folder, exist_ok=True)
    name = task_name(module)
    if hasattr(module, "files"):                     # the 16 newer scripts
        module.files = module.common.TaskFiles(folder, name)   # an absolute folder wins in os.path.join
    else:                                            # the two older sudoku scripts
        module.OUTPUT_DIR = folder
        module.LLM_LOG_FILE = os.path.join(folder, f"llm_log_{name}.txt")
        module.LLM_CSV_LOG_FILE = os.path.join(folder, f"llm_log_{name}.csv")
        module.JUDGE_LOG_FILE = os.path.join(folder, f"judge_log_{name}.txt")
        module.PROGRESS_FILE = os.path.join(folder, f"progress_{name}.json")


def csv_path(module) -> str:
    return module.files.csv_log if hasattr(module, "files") else module.LLM_CSV_LOG_FILE


def judge_function(module):
    """The task's judge, e.g. run_heuristics_judge."""
    names = [n for n in dir(module) if n.startswith("run_") and n.endswith("_judge")]
    if len(names) != 1:
        raise RuntimeError(f"{module.__name__}: expected one run_*_judge function, found {names}")
    return getattr(module, names[0])


# ============================================================================
# GENERATION
# ============================================================================

def generate_task(script: str) -> list:
    """All prompts of one task, with their CSV rows, in the task's own order."""
    module = load_task(script)
    name = task_name(module)
    staging = tempfile.mkdtemp(prefix=f"prompts_{name}_")
    captured, limits = [], []

    def recorder(prompt):
        captured.append(prompt)
        limits.append(answer_format.current_token_limit())   # the max_tokens the task would send
        return PLACEHOLDER

    try:
        redirect_outputs(module, staging)
        module.MAX_PROMPTS_COUNT = MAX_PROMPTS_COUNT
        module.call_model = recorder
        devnull = open(os.devnull, "w", encoding="utf-8")
        with devnull, contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            module.run_slm_inference()
        with open(csv_path(module), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if len(rows) != len(captured):
        raise RuntimeError(f"{name}: {len(captured)} prompts but {len(rows)} CSV rows")
    records = []
    for i, (prompt, limit, row) in enumerate(zip(captured, limits, rows), 1):
        if row.get("Raw Response") != PLACEHOLDER:
            raise RuntimeError(f"{name} row {i}: prompt and CSV row are out of step")
        if not limit:
            raise RuntimeError(f"{name} row {i}: the task set no token limit")
        for col in RESPONSE_COLUMNS:
            row[col] = ""
        records.append({"id": f"{name}#{i}", "task": name, "script": script, "index": i,
                        "max_tokens": limit, "prompt": prompt, "row": row})
    return records


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Generating prompts for {len(TASKS)} tasks "
          f"(MAX_PROMPTS_COUNT = {MAX_PROMPTS_COUNT if MAX_PROMPTS_COUNT else 'None: all prompts'})\n")
    counts, chars, t_all = {}, 0, time.time()
    tmp = PROMPTS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as out:
        for script in TASKS:
            t = time.time()
            records = generate_task(script)
            for r in records:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            task_chars = sum(len(r["prompt"]) for r in records)
            counts[records[0]["task"] if records else script] = len(records)
            chars += task_chars
            print(f"  {script:<50} {len(records):>5} prompts  "
                  f"{task_chars / max(1, len(records)):>7.0f} chars each  ({time.time() - t:.0f} s)", flush=True)
    os.replace(tmp, PROMPTS_FILE)

    total = sum(counts.values())
    meta = {"max_prompts_count": MAX_PROMPTS_COUNT, "total_prompts": total, "prompts_per_task": counts,
            "total_prompt_chars": chars, "approx_prompt_tokens": round(chars / 3.5),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\n{total} prompts, {chars / 1e6:.1f} M characters (about {chars / 3.5 / 1e6:.1f} M tokens), "
          f"in {time.time() - t_all:.0f} s")
    print(f"Written: {PROMPTS_FILE}")
    print(f"         {META_FILE}")


if __name__ == "__main__":
    main()
