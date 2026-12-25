"""Sends the Graph prompts (structure.py + problem_scenario.py) to an OpenAI model through the Codex
CLI, one memoryless call per prompt with every tool disabled, then scores the answers.
It is the Codex twin of Graph/claude.py (and the Graph twin of CSP/gpt.py): same prompts, same
resume logic, same files, same scoring.

    python Graph/gpt.py --model luna       # gpt-6-luna
    python Graph/gpt.py --model terra      # gpt-6.1-terra   (or set MODEL_CHOICE below)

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
                               Luna + Terra together = 1,384 calls
                               (with Claude's Haiku + Sonnet: all four models together = 2,768 calls).
If you raise an attempts constant the counts grow with it.

NEW TASKS (not sent unless you ask for them with --parts; instances are made by make_task_instances.py)
    path_cost             386  path validity, missing edge, path cost         (path_cost.py)
    topological_order     144  is this order valid, which edge breaks it      (topological_order.py)
    one_step              695  one step of BFS / Dijkstra / Prim / Kahn       (one_step.py)
    python Graph/gpt.py --parts path_cost,topological_order,one_step      (or --parts all for everything)
Each task writes llm_log_<task>.csv/.txt next to the other results. Their replies are scored by the task files.

Each prompt is one fresh  codex exec  call (exactly the recipe of CSP/gpt.py):
    * memoryless   --ephemeral, run from an empty temporary folder (-C, no AGENTS.md, no project files),
                   --ignore-user-config + --ignore-rules (the login is still used)
    * no tools     shell tool, apps, plugins, browser, computer use, image tools, sub-agents, hooks and
                   memories are switched off (--disable ...). That is not enough for these models, so
                   codex_no_tools.py (repository root) also removes the JavaScript runner and sub-agents
                   their catalog entry adds, turns web search off, and checks before anything is sent that
                   the request carries no tool at all. The sandbox is read-only (-s read-only). A tool use
                   that still shows up in the event stream is stored in "tool_events" and printed as a
                   WARNING. Earlier runs only had the features switched off; none of their logged calls
                   used a tool.
    * plain model  model_instructions_file replaces Codex's coding-agent instructions with SYSTEM_PROMPT;
                   the skill, permission and environment messages are off
The prompt goes in through stdin. The reply is the last agent message of the --json event stream;
the reasoning summary Codex shows, if any, is saved too ("reasoning"). The prompts are built by
structure.py (build_prompt) and problem_scenario.py (PROBLEM_PROMPT) and the replies are scored by
their own score_response / judge functions, so the numbers are comparable with the SLM and Claude runs.

Results   Graph/Runs/<model>-<effort>/     (e.g. gpt-6-luna-medium; Graph/Runs/ is git-ignored)
    responses.jsonl                  one line per call: the reply plus tokens, timing, reasoning summary, tool events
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
sys.path.append(os.path.dirname(HERE))            # repository root
import codex_no_tools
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
MODELS = {"luna": "gpt-6-luna", "terra": "gpt-6.1-terra"}
MODEL_CHOICE = "terra"            # "luna" or "terra"  (--model on the command line wins)
EFFORT = "medium"                 # model_reasoning_effort: minimal, low, medium, high, xhigh   (--effort wins)
WORKERS = 4                       # parallel calls; lower it if you hit rate limits
PARTS = ("structure", "scenario")  # prompt sets sent by default; --parts adds path_cost, topological_order, one_step
LIMIT_PER_PART = None             # None = every prompt; a number = only the first N of each group
                                  # (structure-main, structure-paired, scenario), for a quick test
TIMEOUT_SECONDS = 900             # per call
RETRIES = 3                       # extra attempts after a failed call (with growing waits)
RUN_JUDGES = True                 # write the CSVs and summaries with the scripts' own scoring

SYSTEM_PROMPT = ("You are a helpful assistant. Answer the user's question from your own knowledge and "
                 "reasoning. You have no tools: do not try to run code, search, or open files. Follow the "
                 "output format requested in the user's message exactly, and write nothing else.")
# No output-token cap here either: the hidden reasoning counts toward it, so a low cap could cut
# the reasoning off before the answer is written.

# Codex features that give the model a tool. All are switched off for every call.
DISABLED_FEATURES = ["shell_tool", "unified_exec", "apps", "plugins", "remote_plugin",
                     "image_generation", "view_image", "browser_use", "browser_use_external",
                     "in_app_browser", "computer_use", "multi_agent", "code_mode_host", "hooks",
                     "goals", "sleep_tool", "tool_suggest", "memories", "skill_mcp_dependency_install"]
# Event item types that are NOT tool use (everything else counts as a tool event).
TEXT_ITEMS = {"agent_message", "reasoning", "todo_list", "error"}


def parse_args():
    parser = argparse.ArgumentParser(description="Send the Graph prompts to an OpenAI model through Codex.")
    parser.add_argument("--model", choices=sorted(MODELS), default=MODEL_CHOICE)
    parser.add_argument("--effort", choices=("minimal", "low", "medium", "high", "xhigh"), default=EFFORT)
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
            return {"id": record["id"], "part": record["part"], "index": record["index"], "status": "ok",
                    "model": MODEL, "effort": EFFORT, "attempts": attempt, **result,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        except subprocess.TimeoutExpired:
            error = f"timeout after {TIMEOUT_SECONDS} s"
        except Exception as e:                       # rate limit, network, quota, ...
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
            print(f"[{sent}/{len(todo)}] {res['id']:<60} {res['status']:<5} "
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
