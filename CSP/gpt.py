"""Sends the prompts of prompts.jsonl to an OpenAI model (GPT-6-Luna) through the Codex
CLI, one memoryless call per prompt with every tool disabled, then judges the answers.
It is the Codex twin of claude.py: same prompts, same split, same files, same judges.

    python CSP/prompt_generator.py      # once: writes CSP/claude_runs/prompts.jsonl
    python CSP/gpt.py                   # sends, saves, then runs the 18 judges

Each prompt is one fresh  codex exec  call:
    * memoryless   --ephemeral (no session saved, nothing resumable), run from an empty
                   temporary folder (-C, no AGENTS.md, no project files),
                   --ignore-user-config + --ignore-rules (no MCP servers or rules from
                   ~/.codex; the login is still used)
    * no tools     the shell tool, apps, plugins, browser, computer use, image tools,
                   sub-agents, hooks and memories are switched off (--disable ...). That is
                   not enough for these models, so codex_no_tools.py (repository root) also
                   removes the JavaScript runner and sub-agents their catalog entry adds,
                   turns web search off, and checks before anything is sent that the request
                   carries no tool at all. The sandbox is read-only (-s read-only) as a
                   second wall. A tool use that still shows up in the event stream is stored
                   in "tool_events" and printed as a WARNING. Earlier runs only had the
                   features switched off; none of their logged calls used a tool.
    * plain model  model_instructions_file replaces Codex's coding-agent instructions
                   with SYSTEM_PROMPT; the skill, permission and environment messages are off
The prompt goes in through stdin (a command line is too short for long prompts). The
reply is read from the --json event stream (the last agent message). The reasoning
summary that Codex shows, if any, is saved too ("reasoning"); it is a summary written
by the model, not its full hidden reasoning.

Results
    CSP/claude_runs/<run>/responses.jsonl    one line per call: the reply plus tokens,
                                             timing, reasoning summary, tool events
    CSP/claude_runs/<run>/llm_log_<task>.csv the task's normal CSV with the replies,
                                             scored by the task's own judge
    CSP/claude_runs/<run>/judge_log_<task>.txt
<run> is "<MODEL>-<EFFORT>", e.g. gpt-6-luna-medium. (The folder sits next to the
Claude runs because prompts.jsonl and the judges' file layout live there.)

Two halves (LAST_2500) and stopping/resuming work exactly as in claude.py.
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
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # repository root
import codex_no_tools
import prompt_generator as pg

for _stream in (sys.stdout, sys.stderr):          # the judges print emoji; Windows pipes default to cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
# SETTINGS
# ============================================================================
MODEL = "gpt-6.1-terra"
EFFORT = "medium"                 # model_reasoning_effort: minimal, low, medium, high, xhigh
WORKERS = 4                       # parallel calls; lower it if you hit rate limits
LAST_2500 = True                  # True  = send ONLY the last SPLIT_SIZE prompts of prompts.jsonl
                                  # False = send everything EXCEPT the last SPLIT_SIZE prompts
SPLIT_SIZE = 2500                 # the size of the "last" part (a file with <= this many prompts
                                  # is all "last": True sends everything, False sends nothing)
TASKS = None                      # None = all 18, or a list of task names, e.g. ["gc_heuristics", "nq_dead_end"]
LIMIT_PER_TASK = None             # None = every prompt; a number = only the first N of each task
TIMEOUT_SECONDS = 900             # per call
RETRIES = 3                       # extra attempts after a failed call (with growing waits)
RUN_JUDGES = True                 # score everything at the end with the tasks' own judges

SYSTEM_PROMPT = ("You are a helpful assistant. Answer the user's question from your own knowledge and "
                 "reasoning. You have no tools: do not try to run code, search, or open files. Follow the "
                 "requested output format exactly: the brief explanation first, then the FINAL ANSWER line "
                 "and the answer.")
# No output-token cap here either (as in claude.py): the hidden reasoning counts toward it,
# so a low cap could cut the reasoning off before the answer is written.

# Codex features that give the model a tool. All are switched off for every call.
DISABLED_FEATURES = ["shell_tool", "unified_exec", "apps", "plugins", "remote_plugin",
                     "image_generation", "view_image", "browser_use", "browser_use_external",
                     "in_app_browser", "computer_use", "multi_agent", "code_mode_host", "hooks",
                     "goals", "sleep_tool", "tool_suggest", "memories", "skill_mcp_dependency_install"]
# Event item types that are NOT tool use (everything else counts as a tool event).
TEXT_ITEMS = {"agent_message", "reasoning", "todo_list", "error"}

RUN_DIR = os.path.join(pg.OUT_DIR, f"{MODEL}-{EFFORT}")
RESPONSES_FILE = os.path.join(RUN_DIR, "responses.jsonl")

_write_lock = threading.Lock()


# ============================================================================
# ONE CALL
# ============================================================================

def codex_executable() -> list:
    """The codex launcher. On Windows npm installs a codex.cmd wrapper; calling the
    node script behind it directly keeps cmd.exe from re-parsing the arguments."""
    exe = shutil.which("codex")
    if not exe:
        raise SystemExit("The 'codex' command was not found. Install the Codex CLI and log in first.")
    if exe.lower().endswith((".cmd", ".bat")):
        folder = os.path.dirname(exe)
        js = os.path.join(folder, "node_modules", "@openai", "codex", "bin", "codex.js")
        node = os.path.join(folder, "node.exe")
        if os.path.exists(js):
            return [node if os.path.exists(node) else (shutil.which("node") or "node"), js]
    return [exe]


def codex_command(work_dir: str, instructions_file: str) -> list:
    cmd = codex_executable() + [
        "exec", "-",                                   # "-" = read the prompt from stdin
        "--model", MODEL,
        "-c", f"model_reasoning_effort={EFFORT}",
        "-c", "model_reasoning_summary=auto",
        "-c", f"model_instructions_file={instructions_file}",
        "-c", "web_search=disabled",
        "--sandbox", "read-only",
        "--cd", work_dir,
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--color", "never",
        "--json"]
    for feature in DISABLED_FEATURES:
        cmd += ["--disable", feature]
    return cmd


def parse_events(stdout: str) -> dict:
    """Reads the --json event stream: the last agent message, reasoning summaries,
    any tool use, the token usage and any error."""
    messages, reasoning, tools, usage, errors = [], [], [], {}, []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("type", "")
        item = ev.get("item") or {}
        if kind == "item.completed":
            itype = item.get("type") or item.get("item_type") or ""
            if itype == "agent_message":
                messages.append(item.get("text") or "")
            elif itype == "reasoning":
                reasoning.append(item.get("text") or "")
            elif itype == "error":
                errors.append(item.get("message") or "")
            elif itype not in TEXT_ITEMS:
                tools.append({k: v for k, v in item.items() if k != "aggregated_output"})
        elif kind == "turn.completed":
            usage = ev.get("usage") or {}
        elif kind in ("turn.failed", "error"):
            err = ev.get("error") or {}
            errors.append(err.get("message") if isinstance(err, dict) else str(err or ev.get("message")))
    return {"messages": messages, "reasoning": reasoning, "tools": tools, "usage": usage, "errors": errors}


def call_codex(cmd: list, prompt: str) -> dict:
    """One memoryless call. Returns the fields worth keeping; raises on failure."""
    start = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=TIMEOUT_SECONDS)
    ev = parse_events(proc.stdout)
    if not ev["messages"] or not ev["messages"][-1].strip():
        # Startup warnings can precede the actual failure in the event stream.
        # Keep the last error so warnings cannot hide the useful diagnostic.
        why = next((e for e in reversed(ev["errors"]) if e), "") or (proc.stderr or proc.stdout).strip()[-300:]
        raise RuntimeError(f"exit {proc.returncode}, no reply: {why[:300]}")
    usage = ev["usage"]
    return {
        "response": ev["messages"][-1].strip(),
        "reasoning": "\n\n".join(r for r in ev["reasoning"] if r).strip(),
        "tool_events": ev["tools"],
        "num_messages": len(ev["messages"]),
        "input_tokens": usage.get("input_tokens"),
        "cached_input_tokens": usage.get("cached_input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reasoning_tokens": usage.get("reasoning_output_tokens"),
        "duration_s": round(time.time() - start, 2),
    }


def run_one(cmd: list, record: dict) -> dict:
    """Call with retries; always returns a result line (ok or error)."""
    error = ""
    for attempt in range(1, RETRIES + 2):
        try:
            result = call_codex(cmd, record["prompt"])
            time.sleep(2)        # avoid rate limits
            return {"id": record["id"], "task": record["task"], "index": record["index"], "status": "ok",
                    "model": MODEL, "effort": EFFORT, "attempts": attempt, **result,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        except subprocess.TimeoutExpired:
            error = f"timeout after {TIMEOUT_SECONDS} s"
        except Exception as e:                       # rate limit, network, quota, ...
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
    empty_cwd = tempfile.mkdtemp(prefix="codex_empty_")      # no AGENTS.md, no project files here
    instructions = os.path.join(tempfile.mkdtemp(prefix="codex_instr_"), "instructions.md")
    with open(instructions, "w", encoding="utf-8") as f:     # kept outside the work folder
        f.write(SYSTEM_PROMPT)
    cmd = codex_no_tools.without_tools(codex_command(empty_cwd, instructions), MODEL,
                                       os.path.dirname(instructions))
    sent, failed, tokens, start = 0, 0, 0, time.time()
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures = [pool.submit(run_and_save, cmd, r) for r in todo]
        for fut in as_completed(futures):
            res = fut.result()
            sent += 1
            if res["status"] == "ok":
                tokens += (res.get("input_tokens") or 0) + (res.get("output_tokens") or 0)
                note = ""
                if res["tool_events"]:
                    kinds = sorted({t.get("type", "?") for t in res["tool_events"]})
                    note = f"  WARNING: used a tool {kinds}"
            else:
                failed += 1
                note = f"  FAILED: {res['error'][:120]}"
            rate = sent / max(1e-9, time.time() - start)
            eta = (len(todo) - sent) / rate if rate else 0
            print(f"[{sent}/{len(todo)}] {res['id']:<28} {res['status']:<5} "
                  f"tokens so far {tokens:,}  eta {eta / 60:.0f} min{note}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped: the queued prompts are cancelled; the calls already running finish and are saved "
              "(press Ctrl+C again to abort at once). Run again to continue.")
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(empty_cwd, ignore_errors=True)
        shutil.rmtree(os.path.dirname(instructions), ignore_errors=True)
    print(f"\nSent {sent}, failed {failed}, {tokens:,} tokens, {(time.time() - start) / 60:.1f} min")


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
