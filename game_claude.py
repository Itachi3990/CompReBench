"""Asks Claude, through the Claude Code CLI, to write each game's myHeuristic and saves
the programs in the game's heuristics folder. One memoryless call per program, with every
tool disabled (the same isolation flags as CSP/claude.py).

    python game_claude.py            # the MODEL below
    python game_claude.py sonnet     # or name the model: haiku, sonnet

For each game in GAMES, <game>/prompt.md is sent as it is (through stdin) RUNS times, and
the program in reply n is saved as <game>/heuristics/haiku_n.py (or sonnet_n.py).

Each call is one fresh  claude -p  call:
    * memoryless   -p, --no-session-persistence, run from an empty temporary folder
    * no tools     --tools "" (no Bash, web search, web fetch or file access),
                   --strict-mcp-config + --disallowedTools "mcp__*" (no MCP tools),
                   --disable-slash-commands (no skills), --max-turns 1
    * plain model  --system-prompt replaces Claude Code's coding-agent prompt. It is
                   SYSTEM_PROMPT below, the only text added to prompt.md

A heuristic file that already exists is never asked for again or overwritten, so after a
stop (Ctrl+C) or a failure just run again. To regenerate one, delete or move it.
Every reply is also kept, in full, in
    game_runs/<model>-<effort>/responses.jsonl    one line per call: reply, tokens, cost, time
    game_runs/<model>-<effort>/llm_log.txt        prompt and reply, for reading

game_gpt.py is the Codex twin. It imports the shared part of this file, so both take the
code out of a reply and save it in exactly the same way.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================================
# SETTINGS
# ============================================================================
MODEL = "sonnet"                   # "haiku" or "sonnet"
EFFORT = "medium"                 # low, medium, high, xhigh, max
RUNS = 3                          # programs per game: <model>_1.py ... <model>_RUNS.py
GAMES = None                      # None = all of ALL_GAMES, or a list, e.g. ["TicTacToe", "Connect 3"]
WORKERS = 4                       # parallel calls; lower it if you hit rate limits
TIMEOUT_SECONDS = 1800            # per call
RETRIES = 3                       # extra attempts after a failed call (with growing waits)

MODEL_IDS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}   # as in the CSP runs

# ============================================================================
# SHARED WITH game_gpt.py
# ============================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
ALL_GAMES = ["TicTacToe", "TicTacToe4", "Connect 3", "Connect 4",
             "Othello 30", "Othello", "Dots and Boxes 28", "Dots and Boxes 30"]

# No < > | & ^ % or double quotes here: on Windows it passes through claude.cmd.
SYSTEM_PROMPT = ("You are a helpful assistant. Answer from your own knowledge and reasoning. You have "
                 "no tools: do not try to run code, search, or open files. Give your solution as one "
                 "complete, self-contained Python program in a single ```python code block.")

FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n(.*?)\n[ \t]*\1[ \t]*$", re.M | re.S)
DEFINES_IT = re.compile(r"^(?:async[ \t]+)?def[ \t]+myHeuristic\b|^myHeuristic[ \t]*=", re.M)

_log_lock = threading.Lock()


def extract_code(reply: str):
    """(program, problem). The program is the largest fenced block that defines myHeuristic
    (or the whole reply, if it has no fence and is Python). It is taken as the model wrote
    it: a program with a syntax error is still returned, with the error in `problem`, since
    that is the model's answer. (None, why) if the reply holds no program."""
    reply = reply.replace("\r\n", "\n")
    fenced = [textwrap.dedent(m.group(2)) for m in FENCE.finditer(reply)]
    found = [block for block in fenced or [reply] if DEFINES_IT.search(block)]
    if not found:
        return None, "no complete code block that defines myHeuristic"
    code = max(found, key=len).strip() + "\n"
    try:
        compile(code, "<heuristic>", "exec")
    except (SyntaxError, ValueError) as e:
        if not fenced:
            return None, "no complete code block, and the reply as a whole is not Python"
        return code, f"syntax error: {e}"
    return code, ""


def _log(run_dir: str, record: dict, prompt: str):
    with _log_lock:
        with open(os.path.join(run_dir, "responses.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        with open(os.path.join(run_dir, "llm_log.txt"), "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 78}\n{record['id']}  ->  {record['file']}  ({record['time']})\n"
                    f"Prompt to the LLM: \n{prompt}\n"
                    f"LLM's Complete, Unedited Response: \n"
                    f"{record.get('response', 'ERROR: ' + record.get('error', ''))}\n")


def _one_program(job: tuple, call, run_dir: str, retries: int) -> dict:
    """Worker: one call (with retries), then log the reply and save its program at once,
    so a Ctrl+C never loses a paid-for reply."""
    game, n, prompt, path = job
    record = {"id": f"{game}#{n}", "game": game, "run": n,
              "file": os.path.relpath(path, ROOT).replace(os.sep, "/"),
              "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}
    error = ""
    for attempt in range(1, retries + 2):
        try:
            result = call(prompt)
            break
        except subprocess.TimeoutExpired:
            error = "timeout"
        except Exception as e:                       # rate limit, network, overloaded, ...
            error = str(e)
        if attempt <= retries:
            time.sleep(30 * attempt)
    else:
        record.update(status="error", attempts=retries + 1, error=error,
                      time=time.strftime("%Y-%m-%d %H:%M:%S"))
        _log(run_dir, record, prompt)
        return record
    code, problem = extract_code(result["response"])
    record.update(status="ok" if code else "no_code", attempts=attempt, problem=problem, **result,
                  time=time.strftime("%Y-%m-%d %H:%M:%S"))
    _log(run_dir, record, prompt)
    if code:
        with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:   # not *.py: eval.py ignores it
            f.write(code)
        os.replace(path + ".tmp", path)
    return record


def generate(label: str, run_name: str, make_call, games, runs: int, workers: int, retries: int):
    """Writes every missing <game>/heuristics/<label>_<n>.py.

    make_call(folder) is only called if something is missing. It gets a private temporary
    folder and returns call(prompt) -> dict with at least "response"; call raises on
    failure."""
    games = games or ALL_GAMES
    unknown = [g for g in games if g not in ALL_GAMES]
    if unknown:
        raise SystemExit(f"Unknown game(s) {unknown}. Choose from {ALL_GAMES}")
    jobs = []
    for game in games:
        with open(os.path.join(ROOT, game, "prompt.md"), encoding="utf-8") as f:
            prompt = f.read()
        os.makedirs(os.path.join(ROOT, game, "heuristics"), exist_ok=True)
        for n in range(1, runs + 1):
            path = os.path.join(ROOT, game, "heuristics", f"{label}_{n}.py")
            if not os.path.exists(path):
                jobs.append((game, n, prompt, path))
    total = len(games) * runs
    run_dir = os.path.join(ROOT, "game_runs", run_name)
    print(f"{total} programs wanted ({len(games)} games x {runs}), {total - len(jobs)} already saved, "
          f"{len(jobs)} to generate  ({run_name}, {workers} in parallel)\n", flush=True)
    if not jobs:
        return
    os.makedirs(run_dir, exist_ok=True)
    failed, start = 0, time.time()
    with tempfile.TemporaryDirectory(prefix="game_llm_", ignore_cleanup_errors=True) as folder:
        call = make_call(folder)
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(_one_program, job, call, run_dir, retries) for job in jobs]
            for done, future in enumerate(as_completed(futures), 1):
                res = future.result()
                if res["status"] == "ok":
                    note = f"-> {res['file']}  ({res.get('duration_s', 0):.0f} s)"
                    if res["problem"]:
                        note += f"  WARNING: saved as written, but it has a {res['problem']}"
                else:
                    failed += 1
                    note = f"FAILED: {(res.get('error') or res.get('problem'))[:200]}"
                print(f"[{done}/{len(jobs)}] {res['id']:<22} {note}", flush=True)
        except KeyboardInterrupt:
            print("\nStopped: the queued calls are cancelled; the ones already running finish and are "
                  "saved (press Ctrl+C again to abort at once). Run again to continue.")
            raise SystemExit(1)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    print(f"\nSaved {len(jobs) - failed}, failed {failed}, {(time.time() - start) / 60:.1f} min. "
          f"Replies: {run_dir}")
    if failed:
        raise SystemExit("Run the script again to retry the failed ones.")


# ============================================================================
# CLAUDE
# ============================================================================

def make_claude_call(model_id: str, folder: str):
    exe = shutil.which("claude")
    if not exe:
        raise SystemExit("The 'claude' command was not found. Install Claude Code and log in first.")
    cmd = [exe, "-p",
           "--model", model_id, "--effort", EFFORT,
           "--tools", "",
           "--strict-mcp-config", "--disallowedTools", "mcp__*",
           "--disable-slash-commands",
           "--no-session-persistence",
           "--max-turns", "1",
           "--system-prompt", SYSTEM_PROMPT,
           "--output-format", "json"]
    env = dict(os.environ, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")

    def call(prompt: str) -> dict:
        start = time.time()
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=folder, timeout=TIMEOUT_SECONDS, env=env)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"exit {proc.returncode}, no JSON output: "
                               f"{(proc.stderr or proc.stdout).strip()[:300]}")
        if out.get("is_error") or out.get("subtype") != "success":
            raise RuntimeError(f"{out.get('subtype')} (API status {out.get('api_error_status')}): "
                               f"{str(out.get('result'))[:300]}")
        models = sorted(out.get("modelUsage") or {})
        if model_id not in models:
            raise RuntimeError(f"answered by {models}, not by {model_id}")
        if out.get("permission_denials"):
            raise RuntimeError("the model tried to use a tool; reply discarded")
        if out.get("stop_reason") == "max_tokens":
            raise RuntimeError("the reply was cut off at the output token limit")
        usage = out["modelUsage"][model_id]
        return {
            "model": model_id, "effort": EFFORT,
            "response": (out.get("result") or "").strip(),
            "models_used": models,
            "stop_reason": out.get("stop_reason"),
            "input_tokens": sum(usage.get(k) or 0 for k in
                                ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")),
            "output_tokens": usage.get("outputTokens"),
            "thinking_tokens": usage.get("thinkingTokens"),
            "cost_usd": out.get("total_cost_usd"),
            "duration_s": round(time.time() - start, 2),
        }

    return call


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL
    if model not in MODEL_IDS:
        raise SystemExit(f"Model must be one of {list(MODEL_IDS)}, not {model!r}")
    model_id = MODEL_IDS[model]
    generate(model, f"{model_id}-{EFFORT}", lambda folder: make_claude_call(model_id, folder),
             GAMES, RUNS, WORKERS, RETRIES)


if __name__ == "__main__":
    main()
