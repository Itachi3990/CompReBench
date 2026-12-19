"""Sends the Graph prompts (structure.py + problem_scenario.py) to Claude through the Claude
Code CLI, one memoryless call per prompt with every tool disabled, then scores the answers.
It is the Graph twin of CSP/claude.py: same call recipe, same resume logic, same style of results.

    python Graph/claude.py --model haiku       # claude-haiku-5-5
    python Graph/claude.py --model sonnet      # claude-sonnet-5-5   (or set MODEL_CHOICE below)

HOW MANY PROMPTS ARE SENT (per model run, with the settings currently in structure.py and
problem_scenario.py; the exact numbers are printed again every time the script starts)
    structure.py MAIN     366  122 graphs (61 directed + 61 undirected in "Graph samples/")
                               x 3 questions (cycles, adjacency_matrix, vertex_degrees)
                               x 1 attempt (NUMBER_OF_PROMPTS_PER_GRAPH), compressed twinport encoding
    structure.py PAIRED   468  78 graphs (EVERY graph with <= 40 vertices: graph_01-39 of directed and of
                               undirected, no sampling) x 3 questions x 1 attempt x 2 encodings (compressed + full)
                               [always sent as well; saved in its own files]
    problem_scenario.py    92  92 scenarios (57 standard + 35 distractor, 12 categories)
                               x 1 attempt (NUMBER_OF_PROMPTS_PER_PROBLEM_SCENARIO)
    TOTAL PROMPTS         926  per model
    CALLS SENT            692  per model: the 234 compressed-encoding prompts of PAIRED are identical to prompts of
                               MAIN, so they are not sent again; the paired CSV reuses main's replies.
                               Haiku + Sonnet together = 1,384 calls.
If you raise an attempts constant the counts grow with it.

NEW TASKS (not sent unless you ask for them with --parts; instances are made by make_task_instances.py)
    path_cost             386  path validity, missing edge, path cost         (path_cost.py)
    topological_order     144  is this order valid, which edge breaks it      (topological_order.py)
    one_step              695  one step of BFS / Dijkstra / Prim / Kahn       (one_step.py)
    python Graph/claude.py --parts path_cost,topological_order,one_step      (or --parts all for everything)
Each task writes llm_log_<task>.csv/.txt next to the other results. Their replies are scored by the task files.

Each prompt is one fresh  claude -p  call (exactly the recipe of CSP/claude.py):
    * memoryless   -p (one non-interactive call), --no-session-persistence, run from an empty
                   temporary folder (no CLAUDE.md, no project memory)
    * no tools     --tools "", --strict-mcp-config + --disallowedTools "mcp__*",
                   --disable-slash-commands, --max-turns 1
    * plain model  --system-prompt replaces Claude Code's coding-agent prompt, and
                   CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 stops its small background helper call
The prompt goes in through stdin. The prompts themselves are built by structure.py
(build_prompt) and problem_scenario.py (PROBLEM_PROMPT), and the replies are scored by their own
score_response / judge functions, so the numbers are directly comparable with the SLM runs.

Results   Graph/Runs/<model>-<effort>/     (e.g. claude-haiku-5-5-medium; Graph/Runs/ is git-ignored)
    responses.jsonl                  one line per call: the reply plus cost, tokens, timing, models used
    llm_log_structure_main.csv/.txt     structure.py's normal CSV + summary (every graph)
    llm_log_structure_paired.csv/.txt   the paired comparison, its own CSV + summary (graphs <= 40 vertices)
    llm_log_problem_choices.csv/.txt    problem_scenario.py's normal CSV + summary

Stopping and resuming: stop any time (Ctrl+C). Running again skips every prompt that already has a
successful reply and retries the failed ones.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import problem_scenario as ps
import structure as st
import task_runner as tr
from graph import Graph

for _stream in (sys.stdout, sys.stderr):          # Windows pipes default to cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
# SETTINGS
# ============================================================================
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
MODEL_CHOICE = "haiku"           # "haiku" or "sonnet"  (--model on the command line wins)
EFFORT = "medium"                 # low, medium, high, xhigh, max   (--effort wins)
WORKERS = 4                       # parallel calls; lower it if you hit rate limits
PARTS = ("structure", "scenario")  # prompt sets sent by default; --parts adds path_cost, topological_order, one_step
LIMIT_PER_PART = None             # None = every prompt; a number = only the first N of each group
                                  # (structure-main, structure-paired, scenario), for a quick test
TIMEOUT_SECONDS = 900             # per call
RETRIES = 3                       # extra attempts after a failed call (with growing waits)
RUN_JUDGES = True                 # write the CSVs and summaries with the scripts' own scoring
MAX_OUTPUT_TOKENS = None          # None = Claude Code's own per-model default (haiku's is 32,000);
                                  # a number sets CLAUDE_CODE_MAX_OUTPUT_TOKENS for every call

SYSTEM_PROMPT = ("You are a helpful assistant. Answer the user's question from your own knowledge and "
                 "reasoning. You have no tools: do not try to run code, search, or open files. Follow the "
                 "output format requested in the user's message exactly, and write nothing else.")
# No max_tokens: Claude Code already caps a reply at the model's maximum output, and Claude's hidden
# thinking counts toward that cap, so a lower cap could cut the thinking off before the answer.


def parse_args():
    parser = argparse.ArgumentParser(description="Send the Graph prompts to Claude.")
    parser.add_argument("--model", choices=sorted(MODELS), default=MODEL_CHOICE)
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default=EFFORT)
    parser.add_argument("--parts", default=None, help="comma-separated prompt sets to send (structure, scenario, path_cost, topological_order, one_step) or 'all'; default: the PARTS constant")
    parser.add_argument("--sample", type=int, default=None, help="send only N prompts, a fair random sample of the new "
                        "tasks (path_cost, topological_order, one_step); same N and --seed give the same prompts for every model")
    parser.add_argument("--seed", type=int, default=42, help="seed of --sample (default 42)")
    return parser.parse_args()


# structure.py has two prompt sets, and BOTH are always sent (each saved in its own files):
#   main    every graph, compressed twinport encoding
#   paired  graphs with <= 40 vertices (structure.PAIRED_MAX_VERTICES), compressed AND full encoding
STRUCTURE_MODES = ("main", "paired")

_args = parse_args()
ALL_PARTS = ("structure", "scenario") + tr.TASK_NAMES
if _args.sample and not _args.parts:
    PARTS = tr.TASK_NAMES
if _args.parts:
    PARTS = ALL_PARTS if _args.parts.strip() == "all" else tuple(p.strip() for p in _args.parts.split(",") if p.strip())
    if not PARTS or any(p not in ALL_PARTS for p in PARTS):
        raise SystemExit(f"--parts must be 'all' or a comma-separated list of: {', '.join(ALL_PARTS)}")
MODEL, EFFORT = MODELS[_args.model], _args.effort
RUN_DIR = os.path.join(HERE, "Runs", f"{MODEL}-{EFFORT}")
CHILD_ENV = dict(os.environ, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
if MAX_OUTPUT_TOKENS:
    CHILD_ENV["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT_TOKENS)
RESPONSES_FILE = os.path.join(RUN_DIR, "responses.jsonl")

_write_lock = threading.Lock()


# ============================================================================
# THE PROMPTS (built by structure.py and problem_scenario.py)
# ============================================================================

def build_records(parts=None) -> list:
    """Every prompt of the selected parts, in a fixed order (structure main, structure paired, scenarios),
    each with the CSV row it belongs to. "group" is structure-main, structure-paired or scenario."""
    parts = PARTS if parts is None else parts
    records = []
    if "structure" in parts:
        for mode in STRUCTURE_MODES:
            for i, item in enumerate(st.make_combinations(mode), 1):
                graph = Graph.from_file(os.path.join(HERE, "Graph samples", item["graph_type"], item["graph_file"]))
                records.append({
                    "id": "structure/{mode}/{graph_type}/{graph_file}/{question}/{encoding}/{attempt}".format(
                        mode=mode, **item),
                    "part": "structure", "group": f"structure-{mode}", "index": i, "item": item,
                    "prompt": st.build_prompt(graph, item["question"], item["encoding"]),
                    "row": {"Graph Type": item["graph_type"], "Graph File": item["graph_file"],
                            "Question": item["question"], "Attempt": item["attempt"],
                            "Encoding": item["encoding"],
                            "Number of Nodes": graph.get_number_of_vertices(),
                            "Number of Edges": graph.get_number_of_edges(),
                            "Density": "dense" if graph.is_dense() else "sparse"}})
        # A paired prompt that is identical to a main prompt (same graph, question, encoding, attempt) is not
        # sent again: its record points at the main record, and the paired CSV uses main's reply.
        key = lambda r: tuple(r["item"][k] for k in ("graph_type", "graph_file", "question", "encoding", "attempt"))
        main = {key(r): r for r in records if r["group"] == "structure-main"}
        for r in records:
            twin = main.get(key(r)) if r["group"] == "structure-paired" else None
            if twin and twin["prompt"] == r["prompt"]:
                r["reuse_of"] = twin["id"]
    if "scenario" in parts:
        choices = "\n".join(f"- {name}" for name in ps.ALGORITHM_CHOICES)
        for i, item in enumerate(ps.make_combinations(), 1):
            scenario = (ps.PROBLEMS_BASE / item["category"] / item["file"]).read_text(encoding="utf-8")
            records.append({
                "id": "scenario/{category}/{file}/{attempt}".format(**item),
                "part": "scenario", "group": "scenario", "index": i, "item": item,
                "prompt": ps.PROBLEM_PROMPT.format(choices=choices, problem_description=scenario),
                "row": {"Problem Category": item["category"], "Problem Name": item["file"],
                        "Is Distractor": item["file"].endswith("_distractor.txt"), "Attempt": item["attempt"]}})
    records.extend(tr.llm_records(parts))
    return records


def select_prompts(everything: list) -> list:
    """The prompts this run covers: all of them, or only the first LIMIT_PER_PART of each group.
    A paired prompt whose main twin is not selected has to be sent itself (no reply to reuse)."""
    chosen = [r for r in everything if not LIMIT_PER_PART or r["index"] <= LIMIT_PER_PART]
    ids = {r["id"] for r in chosen}
    return [dict(r, reuse_of=None) if r.get("reuse_of") and r["reuse_of"] not in ids else r for r in chosen]


def reply_id(record: dict) -> str:
    """Whose reply belongs to this prompt: its own, or the main prompt's it repeats."""
    return record.get("reuse_of") or record["id"]


def describe_selection(records: list) -> str:
    n = Counter(r["group"] for r in records)
    lines = ["PROMPTS THAT WILL BE SENT TO " + MODEL]
    for mode in STRUCTURE_MODES:
        group = [r for r in records if r["group"] == f"structure-{mode}"]
        s = [r["item"] for r in group]
        if s:
            reused = sum(1 for r in group if r.get("reuse_of"))
            lines.append(f"  structure.py {mode:<7}{len(s):>4}   {len({(i['graph_type'], i['graph_file']) for i in s})} graphs "
                         f"x {len({i['question'] for i in s})} questions x {len({i['attempt'] for i in s})} attempt(s) "
                         f"x {len({i['encoding'] for i in s})} encoding(s)"
                         + (f"   ({reused} repeat main prompts: reply reused, not sent again)" if reused else ""))
    if n["structure-main"] or n["structure-paired"]:
        lines.append(f"  structure.py total   {n['structure-main'] + n['structure-paired']:>4}")
    if n["scenario"]:
        s = [r["item"] for r in records if r["group"] == "scenario"]
        lines.append(f"  problem_scenario.py  {n['scenario']:>4}   {len({(i['category'], i['file']) for i in s})} scenarios "
                     f"x {len({i['attempt'] for i in s})} attempt(s)")
    for name in tr.TASK_NAMES:
        if n[name]:
            lines.append(f"  {name + '.py':<20} {n[name]:>4}")
    lines.append(f"  TOTAL prompts        {len(records):>4}")
    lines.append(f"  CALLS SENT           {sum(1 for r in records if not r.get('reuse_of')):>4}   calls to this model")
    return "\n".join(lines)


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
            if not result["response"]:
                raise ValueError("Empty model response")
            time.sleep(2)        # avoid rate limits
            return {"id": record["id"], "part": record["part"], "index": record["index"], "status": "ok",
                    "model": MODEL, "effort": EFFORT, "attempts": attempt, **result,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        except subprocess.TimeoutExpired:
            error = f"timeout after {TIMEOUT_SECONDS} s"
        except Exception as e:                       # rate limit, network, overloaded, ...
            error = str(e)
        if attempt <= RETRIES:
            time.sleep(30 * attempt)
    return {"id": record["id"], "part": record["part"], "index": record["index"], "status": "error",
            "model": MODEL, "effort": EFFORT, "attempts": RETRIES + 1, "error": error,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


# ============================================================================
# FILES
# ============================================================================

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
                    except (json.JSONDecodeError, KeyError):     # a line cut by a hard stop
                        pass
    return results


def append_result(result: dict):
    with _write_lock, open(RESPONSES_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def check_saved_ids(everything: list, other_ids=frozenset()):
    """Stop if responses.jsonl holds replies whose ids no longer exist (for example after the sample or
    scenario files changed). They would never match, so every prompt would silently be sent AGAIN."""
    known = {r["id"] for r in everything} | set(other_ids)
    stale = sorted(i for i in load_results() if i not in known)
    if stale:
        raise SystemExit(
            f"\nSTOP: {len(stale)} saved replies in {RESPONSES_FILE}\nhave ids that are not among the current "
            f"prompts (e.g. {', '.join(stale[:3])}).\nSending now would repeat prompts that are already answered. "
            "Check PARTS / the attempts constants / PAIRED_MAX_VERTICES,\nor move this run folder away, then run again.")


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
    own = [r for r in records if not r.get("reuse_of")]     # the others reuse the reply of a main prompt
    todo = [r for r in own if r["id"] not in done]
    print(f"\n{len(records)} prompts selected ({len(records) - len(own)} reuse another prompt's reply), "
          f"{len(own) - len(todo)} already answered, {len(todo)} to send  (model {MODEL}, effort {EFFORT}, {WORKERS} in parallel)\n")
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
            print(f"[{sent}/{len(todo)}] {res['id']:<60} {res['status']:<5} "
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
# EXPORT + SCORE
# ============================================================================

def export_and_judge(records: list):
    """Write the two CSVs in the scripts' own format, then let their own scoring summarise them.
    Prompts that have no reply yet are left out of the CSVs."""
    results = load_results()

    for mode in STRUCTURE_MODES:                 # main and paired: separate CSV and summary files
        structure_rows = []
        for r in (r for r in records if r["group"] == f"structure-{mode}" and reply_id(r) in results):
            res, row = results[reply_id(r)], dict(r["row"])
            row.update({"Prompt": r["prompt"], "Execution Time (s)": res.get("duration_s", "")})
            if res.get("status") == "ok":
                row.update({"Raw Response": res["response"], "Status": "ok"})
            else:
                row.update({"Raw Response": "ERROR: " + res.get("error", "failed"), "Status": "error"})
            structure_rows.append(row)
        if structure_rows:
            st.LLM_CSV_LOG_FILE = Path(RUN_DIR) / f"llm_log_structure_{mode}.csv"
            st.LLM_LOG_FILE = Path(RUN_DIR) / f"llm_log_structure_{mode}.txt"
            with st.LLM_CSV_LOG_FILE.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=st.FIELDS)
                writer.writeheader()
                writer.writerows(structure_rows)
            print(f"\n{'#' * 78}\n# structure ({mode}): {len(structure_rows)} rows -> scoring\n{'#' * 78}",
                  flush=True)
            if RUN_JUDGES:
                st.run_graph_structure_judge()

    scenario_rows = []
    for r in (r for r in records if r["part"] == "scenario" and r["id"] in results):
        res, item, row = results[r["id"]], r["item"], dict(r["row"])
        row.update({"Prompt": r["prompt"], "Execution Time (s)": res.get("duration_s", "")})
        if res.get("status") == "ok":
            scored = ps.score_response(res["response"], item["category"], item["file"])
            row.update({"Status": "ok", "Raw Response": res["response"], "Algorithm Choice": scored["choice"],
                        "Explanation": scored["explanation"], "Choice Listed": scored["listed"],
                        "Correct": scored["correct"], "Accepted Answers": json.dumps(scored["accepted"]),
                        "Error": ""})
        else:
            row.update({"Status": "error", "Raw Response": "", "Accepted Answers": "[]",
                        "Error": res.get("error", "failed")})
        scenario_rows.append(row)
    if scenario_rows:
        ps.CSV_FILE = Path(RUN_DIR) / "llm_log_problem_choices.csv"
        ps.LOG_FILE = Path(RUN_DIR) / "llm_log_problem_choices.txt"
        with ps.CSV_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ps.FIELDS)
            writer.writeheader()
            writer.writerows(scenario_rows)
        print(f"\n{'#' * 78}\n# problem scenarios: {len(scenario_rows)} rows -> scoring\n{'#' * 78}", flush=True)
        if RUN_JUDGES:
            ps.summarize()

    for name in tr.TASK_NAMES:                   # path_cost, topological_order, one_step
        group = [r for r in records if r["group"] == name]
        if group:
            answered = sum(1 for r in group if r["id"] in results)
            print(f"\n{'#' * 78}\n# {name}: {answered} of {len(group)} answered -> scoring\n{'#' * 78}", flush=True)
            if RUN_JUDGES:
                print(tr.write_outputs(name, group, results, RUN_DIR))


def other_part_ids() -> set:
    """Ids of the prompt sets this run does not send, so their saved replies are not mistaken for stale ones."""
    ids = set()
    for part in ALL_PARTS:
        if part not in PARTS:
            try:
                ids.update(r["id"] for r in build_records((part,)))
            except FileNotFoundError:       # a task's instance file has not been generated yet
                pass
    return ids


def main():
    everything = build_records(PARTS)
    check_saved_ids(everything, other_part_ids())
    records = select_prompts(everything)
    if _args.sample:                             # a fair sample of the new tasks only
        records = tr.fair_sample([r for r in records if r["part"] in tr.TASK_NAMES], _args.sample, _args.seed)
    print(describe_selection(records))
    if not records:
        print("Nothing selected (check PARTS and LIMIT_PER_PART).")
        return
    try:
        send_all(records)
    except KeyboardInterrupt:
        print("\nScoring the replies saved so far before exiting ...")
        export_and_judge(records)               # partial run: still write the CSVs and summaries
        sys.exit(1)
    export_and_judge(records)
    print(f"\nResults: {RUN_DIR}")


if __name__ == "__main__":
    main()
