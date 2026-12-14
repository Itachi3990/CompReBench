"""Sends the prompts of prompts.jsonl to Claude through the Claude Code CLI, one
memoryless call per prompt with every tool disabled, then judges the answers.

    python CSP/prompt_generator.py      # once: writes CSP/claude_runs/prompts.jsonl
    python CSP/claude.py                # sends, saves, then runs the 18 judges

Each prompt is one fresh  claude -p  call:
    * memoryless   -p (one non-interactive call), --no-session-persistence (nothing
                   saved, nothing resumable), run from an empty temporary folder (no
                   CLAUDE.md, no project memory)
    * no tools     --tools "" (no built-in tools: no Bash, web search, file access),
                   --strict-mcp-config + --disallowedTools "mcp__*" (no MCP tools),
                   --disable-slash-commands (no skills), --max-turns 1
    * plain model  --system-prompt replaces Claude Code's coding-agent prompt, and
                   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 stops Claude Code's small
                   background helper call (a Haiku call that does not write the answer),
                   so only MODEL is used
The prompt goes in through stdin (a command line is too short for long prompts).

Results
    CSP/claude_runs/<run>/responses.jsonl    one line per call: the reply plus cost,
                                             tokens, timing, the models that answered
    CSP/claude_runs/<run>/llm_log_<task>.csv the task's normal CSV with the replies,
                                             scored by the task's own judge
    CSP/claude_runs/<run>/judge_log_<task>.txt
<run> is "<MODEL>-<EFFORT>", e.g. claude-haiku-5-5-medium.

Two halves (LAST_2500): the prompts of prompts.jsonl, in file order, are cut into
the LAST SPLIT_SIZE (2500) and everything before them. LAST_2500 = True sends only the
last 2500; LAST_2500 = False sends only the earlier ones. The cut is always made on the
whole file, before TASKS / LIMIT_PER_TASK are applied, so the two halves never overlap
and never leave a gap. Both halves write into the SAME run folder and the same
responses.jsonl (a reply is stored under its prompt id), so after running both the
folder holds one complete set of CSVs and judge logs.

Stopping and resuming: stop any time (Ctrl+C). Running again skips every prompt
that already has a successful reply (from either half) and retries the failed ones.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompt_generator as pg

for _stream in (sys.stdout, sys.stderr):          # the judges print emoji; Windows pipes default to cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
# SETTINGS
# ============================================================================
MODEL = "claude-sonnet-5-5"
EFFORT = "medium"                 # low, medium, high, xhigh, max
WORKERS = 4                       # parallel calls; lower it if you hit rate limits
LAST_2500 = True                  # True  = send ONLY the last SPLIT_SIZE prompts of prompts.jsonl
                                  # False = send everything EXCEPT the last SPLIT_SIZE prompts
SPLIT_SIZE = 2500                 # the size of the "last" part (a file with <= this many prompts
                                  # is all "last": True sends everything, False sends nothing)
TASKS = None                      # None = all 18, or a list of task names, e.g. ["gc_heuristics", "nq_dead_end"]
LIMIT_PER_TASK = None             # None = every prompt; a number = only the first N of each task
                                  # (for a quick test; for a balanced sample set MAX_PROMPTS_COUNT
                                  # in prompt_generator.py instead)
TIMEOUT_SECONDS = 900             # per call
RETRIES = 3                       # extra attempts after a failed call (with growing waits)
RUN_JUDGES = True                 # score everything at the end with the tasks' own judges

SYSTEM_PROMPT = ("You are a helpful assistant. Answer the user's question from your own knowledge and "
                 "reasoning. You have no tools: do not try to run code, search, or open files. Follow the "
                 "requested output format exactly: the brief explanation first, then the FINAL ANSWER line "
                 "and the answer.")
# No max_tokens here: Claude Code already caps a reply at the model's maximum output (32,000
# tokens for Haiku 5.5), and Claude's hidden thinking counts toward that cap, so a lower cap
# could cut the thinking off before the answer is written.

RUN_DIR = os.path.join(pg.OUT_DIR, f"{MODEL}-{EFFORT}")
CHILD_ENV = dict(os.environ, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
RESPONSES_FILE = os.path.join(RUN_DIR, "responses.jsonl")

_write_lock = threading.Lock()


# ============================================================================
# ONE CALL
# ============================================================================

def claude_command() -> list:
    exe = shutil.which("claude")
    if not exe:
        raise SystemExit("The 'claude' command was not found. Install Claude Code and log in first.")
    return [exe, "-p",
            "--model", MODEL, "--effort", EFFORT,
            "--tools", "",
            "--strict-mcp-config", "--disallowedTools", "mcp__*",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--max-turns", "1",
            "--system-prompt", SYSTEM_PROMPT,
            "--output-format", "json"]


def call_claude(cmd: list, prompt: str, cwd: str) -> dict:
    """One memoryless call. Returns the fields worth keeping; raises on failure."""
    start = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=cwd, timeout=TIMEOUT_SECONDS, env=CHILD_ENV)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"exit {proc.returncode}, no JSON output: "
                           f"{(proc.stderr or proc.stdout).strip()[:300]}")
    if out.get("is_error") or out.get("subtype") != "success":
        raise RuntimeError(f"{out.get('subtype')} (API status {out.get('api_error_status')}): "
                           f"{str(out.get('result'))[:300]}")
    usage = (out.get("modelUsage") or {}).get(MODEL, {})
    return {
        "response": (out.get("result") or "").strip(),
        "models_used": sorted((out.get("modelUsage") or {}).keys()),
        "num_turns": out.get("num_turns"),
        "permission_denials": out.get("permission_denials") or [],
        "stop_reason": out.get("stop_reason"),
        "input_tokens": sum(usage.get(k) or 0 for k in
                            ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")),
        "output_tokens": usage.get("outputTokens"),
        "thinking_tokens": usage.get("thinkingTokens"),
        "cost_usd": out.get("total_cost_usd"),
        "duration_s": round(time.time() - start, 2),
    }


def run_one(cmd: list, record: dict, cwd: str) -> dict:
    """Call with retries; always returns a result line (ok or error)."""
    error = ""
    for attempt in range(1, RETRIES + 2):
        try:
            result = call_claude(cmd, record["prompt"], cwd)
            time.sleep(2)        # avoid rate limits
            return {"id": record["id"], "task": record["task"], "index": record["index"], "status": "ok",
                    "model": MODEL, "effort": EFFORT, "attempts": attempt, **result,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        except subprocess.TimeoutExpired:
            error = f"timeout after {TIMEOUT_SECONDS} s"
        except Exception as e:                       # rate limit, network, overloaded, ...
            error = str(e)
        if attempt <= RETRIES:
            time.sleep(30 * attempt)
    return {"id": record["id"], "task": record["task"], "index": record["index"], "status": "error",
            "model": MODEL, "effort": EFFORT, "attempts": RETRIES + 1, "error": error,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


# ============================================================================
# FILES
# ============================================================================

def load_all_prompts() -> list:
    """Every prompt of prompts.jsonl, in file order."""
    if not os.path.exists(pg.PROMPTS_FILE):
        raise SystemExit(f"{pg.PROMPTS_FILE} not found. Run  python CSP/prompt_generator.py  first.")
    with open(pg.PROMPTS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_point(everything: list) -> int:
    """Index where the last SPLIT_SIZE prompts begin."""
    return max(0, len(everything) - SPLIT_SIZE)


def select_prompts(everything: list) -> list:
    """The prompts this run sends: the half chosen by LAST_2500 (cut on the whole
    file), then narrowed by TASKS and LIMIT_PER_TASK."""
    cut = split_point(everything)
    records = everything[cut:] if LAST_2500 else everything[:cut]
    if TASKS:
        unknown = set(TASKS) - {r["task"] for r in everything}
        if unknown:
            raise SystemExit(f"Unknown task name(s) {sorted(unknown)}")
        records = [r for r in records if r["task"] in TASKS]
    if LIMIT_PER_TASK:
        records = [r for r in records if r["index"] <= LIMIT_PER_TASK]
    return records


def describe_selection(everything: list) -> str:
    cut, total = split_point(everything), len(everything)
    if LAST_2500:
        text = f"LAST_2500 = True: only the last {total - cut} of {total} prompts (prompts {cut + 1}-{total})"
    else:
        text = (f"LAST_2500 = False: only the first {cut} of {total} prompts (prompts 1-{cut}); "
                f"the last {total - cut} are skipped")
    if total <= SPLIT_SIZE:
        text += (f"\n  NOTE: the file has only {total} prompts (<= SPLIT_SIZE {SPLIT_SIZE}), so the whole file counts as "
                 f"the 'last' part. Run with LAST_2500 = True, or regenerate prompts.jsonl with all prompts.")
    return text


def load_results() -> dict:
    """id -> latest result line (a later line replaces an earlier one)."""
    results = {}
    if os.path.exists(RESPONSES_FILE):
        with open(RESPONSES_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        results[r["id"]] = r
                    except json.JSONDecodeError:         # a line cut by a hard stop
                        pass
    return results


def append_result(result: dict):
    with _write_lock, open(RESPONSES_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


# ============================================================================
# SENDING
# ============================================================================

def run_and_save(*args) -> dict:
    """Worker: one prompt, saved the moment its call finishes, so a Ctrl+C never loses a paid-for reply."""
    result = run_one(*args)
    append_result(result)
    return result


def send_all(records: list):
    os.makedirs(RUN_DIR, exist_ok=True)
    done = {i for i, r in load_results().items() if r.get("status") == "ok"}
    todo = [r for r in records if r["id"] not in done]
    print(f"{len(records)} prompts selected, {len(records) - len(todo)} already answered, "
          f"{len(todo)} to send  (model {MODEL}, effort {EFFORT}, {WORKERS} in parallel)\n")
    if not todo:
        return
    cmd = claude_command()
    empty_cwd = tempfile.mkdtemp(prefix="claude_empty_")    # no CLAUDE.md, no project memory here
    sent, failed, cost, start = 0, 0, 0.0, time.time()
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures = [pool.submit(run_and_save, cmd, r, empty_cwd) for r in todo]
        for fut in as_completed(futures):
            res = fut.result()
            sent += 1
            if res["status"] == "ok":
                cost += res.get("cost_usd") or 0
                note = ""
                if res["models_used"] != [MODEL]:
                    note = f"  WARNING: models used {res['models_used']}"
                if res["permission_denials"]:
                    note += "  WARNING: tried to use a tool"
            else:
                failed += 1
                note = f"  FAILED: {res['error'][:120]}"
            rate = sent / max(1e-9, time.time() - start)
            eta = (len(todo) - sent) / rate if rate else 0
            print(f"[{sent}/{len(todo)}] {res['id']:<28} {res['status']:<5} "
                  f"cost so far ${cost:.2f}  eta {eta / 60:.0f} min{note}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped: the queued prompts are cancelled; the calls already running finish and are saved "
              "(press Ctrl+C again to abort at once). Run again to continue.")
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(empty_cwd, ignore_errors=True)
    print(f"\nSent {sent}, failed {failed}, reported cost ${cost:.2f}, {(time.time() - start) / 60:.1f} min")


# ============================================================================
# EXPORT + JUDGE
# ============================================================================

def export_and_judge(records: list, everything: list):
    """Write each task's CSV (the task's own columns + the replies) and score it.

    A task's CSV holds the prompts selected in this run PLUS every prompt that already
    has a successful reply in responses.jsonl (for example from the other LAST_2500
    half), so running both halves ends with complete CSVs and a half run never
    overwrites the other half's rows."""
    results = load_results()
    selected = {r["id"] for r in records}
    tasks = {r["task"] for r in records}
    by_task = {}
    for r in everything:
        if r["task"] in tasks and (r["id"] in selected or results.get(r["id"], {}).get("status") == "ok"):
            by_task.setdefault(r["task"], []).append(r)
    scripts = {r["task"]: r["script"] for r in everything}
    for task, recs in by_task.items():
        module = pg.load_task(scripts[task])
        pg.redirect_outputs(module, RUN_DIR)
        rows, answered = [], 0
        for r in sorted(recs, key=lambda x: x["index"]):
            res = results.get(r["id"])
            row = dict(r["row"])
            if res and res.get("status") == "ok":
                answered += 1
                row["Raw Response"] = res["response"]
                row["Execution Time (s)"] = res.get("duration_s", "")
            else:                                    # judges list these as unjudged
                row["Raw Response"] = "ERROR: " + (res.get("error", "failed") if res else "not sent yet")
                row["Execution Time (s)"] = ""
            row["Response Length (chars)"] = len(row["Raw Response"])
            rows.append((r, row))
        if not answered:
            print(f"{task}: no answers yet, skipped")
            continue
        fields = list(rows[0][1].keys())
        with open(pg.csv_path(module), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for _, row in rows:
                writer.writerow(row)
        txt = os.path.join(RUN_DIR, f"llm_log_{task}.txt")
        with open(txt, "w", encoding="utf-8") as f:
            for r, row in rows:
                f.write(f"\n[{r['index']}] {r['id']}\nPrompt to the LLM: \n{r['prompt']}\n"
                        f"LLM's Complete, Unedited Response: \n{row['Raw Response']}\n")
        print(f"\n{'#' * 78}\n# {task}: {answered}/{len(rows)} answered -> judging\n{'#' * 78}", flush=True)
        if RUN_JUDGES:
            pg.judge_function(module)()


def check_saved_ids(everything: list):
    """Stop if responses.jsonl holds replies whose ids are not in prompts.jsonl (for example after a
    task was renamed or prompts.jsonl was regenerated with other ids). Those replies would never match,
    so every prompt would silently be sent AGAIN. Fix the ids (or move the run folder away) first."""
    known = {r["id"] for r in everything}
    stale = sorted(i for i in load_results() if i not in known)
    if stale:
        raise SystemExit(
            f"\nSTOP: {len(stale)} saved replies in {RESPONSES_FILE}\nhave ids that are not in prompts.jsonl "
            f"(e.g. {', '.join(stale[:3])}).\nSending now would repeat prompts that are already answered. "
            "Rename those ids to the current ones,\nor move this run folder away, then run again.")


def main():
    everything = load_all_prompts()
    check_saved_ids(everything)
    records = select_prompts(everything)
    print(describe_selection(everything))
    if not records:
        print("Nothing selected (check LAST_2500, SPLIT_SIZE, TASKS and LIMIT_PER_TASK).")
        return
    try:
        send_all(records)
    except KeyboardInterrupt:
        sys.exit(1)
    export_and_judge(records, everything)
    print(f"\nResults: {RUN_DIR}")


if __name__ == "__main__":
    main()
