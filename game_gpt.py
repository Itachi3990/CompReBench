"""Asks an OpenAI model, through the Codex CLI, to write each game's myHeuristic and saves
the programs in the game's heuristics folder. The Codex twin of game_claude.py: same
prompts, same SYSTEM_PROMPT, same code extraction, same saving and resuming.

    python game_gpt.py           # the MODEL below
    python game_gpt.py luna      # or name the model: terra, luna

<game>/prompt.md is sent as it is (through stdin) RUNS times, and the program in reply n is
saved as <game>/heuristics/terra_n.py (or luna_n.py). An existing file is never asked for
again or overwritten. Replies are kept in game_runs/<model>-<effort>/.

Each call is one fresh  codex exec  call:
    * memoryless   --ephemeral, an empty temporary folder, --ignore-user-config,
                   --ignore-rules (no MCP servers or rules from ~/.codex; the login is used)
    * no tools     Switching features off is not enough for these models, so codex_no_tools.py
                   also removes the tools their catalog entry adds, and checks before
                   anything is sent that the request carries no tool at all. A reply that
                   still shows tool use is discarded.
    * plain model  model_instructions_file replaces Codex's coding-agent instructions with
                   SYSTEM_PROMPT; the skill, permission and environment messages are off
"""
import json
import os
import shutil
import subprocess
import sys
import time

import codex_no_tools
import game_claude as shared

# ============================================================================
# SETTINGS
# ============================================================================
MODEL = "luna"                   # "terra" or "luna"
EFFORT = "medium"                 # model_reasoning_effort: low, medium, high, xhigh
RUNS = 3                          # programs per game: <model>_1.py ... <model>_RUNS.py
GAMES = None                      # None = all 8, or a list, e.g. ["TicTacToe", "Connect 3"]
WORKERS = 4                       # parallel calls; lower it if you hit rate limits
TIMEOUT_SECONDS = 1800            # per call
RETRIES = 3                       # extra attempts after a failed call (with growing waits)

MODEL_IDS = {"terra": "gpt-6.1-terra", "luna": "gpt-6-luna"}              # as in the CSP runs

# Codex features that give the model a tool. All are switched off for every call.
DISABLED_FEATURES = ["shell_tool", "unified_exec", "apps", "plugins", "remote_plugin",
                     "image_generation", "view_image", "browser_use", "browser_use_external",
                     "in_app_browser", "computer_use", "multi_agent", "code_mode_host", "hooks",
                     "goals", "sleep_tool", "tool_suggest", "memories", "skill_mcp_dependency_install"]
# Event item types that are NOT tool use (everything else counts as a tool event).
TEXT_ITEMS = {"agent_message", "reasoning", "todo_list", "error"}


# ============================================================================
# CODEX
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


def codex_command(model_id: str, work_dir: str, instructions: str) -> list:
    cmd = codex_executable() + [
        "exec", "-",                                   # "-" = read the prompt from stdin
        "--model", model_id,
        "-c", f"model_reasoning_effort={EFFORT}",
        "-c", "model_reasoning_summary=auto",
        "-c", f"model_instructions_file={instructions.replace(os.sep, '/')}",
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
    """Reads the --json event stream: the last agent message, any tool use, the token
    usage and any error."""
    messages, tools, usage, errors = [], [], {}, []
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
            kind = ev.get("type", "")
        except (json.JSONDecodeError, AttributeError):
            continue
        item = ev.get("item") or {}
        itype = item.get("type") or item.get("item_type") or ""
        if kind.startswith("item.") and itype and itype not in TEXT_ITEMS:
            tools.append(itype)
        elif kind == "item.completed" and itype == "agent_message":
            messages.append(item.get("text") or "")
        elif kind == "item.completed" and itype == "error":
            errors.append(item.get("message") or "")
        elif kind == "turn.completed":
            usage = ev.get("usage") or {}
        elif kind in ("turn.failed", "error"):
            err = ev.get("error") or {}
            errors.append(err.get("message") if isinstance(err, dict) else str(err))
            errors.append(ev.get("message"))
    return {"messages": messages, "tools": sorted(set(tools)), "usage": usage, "errors": errors}


def make_codex_call(model_id: str, folder: str):
    work_dir = os.path.join(folder, "work")            # stays empty; the other files are outside it
    os.makedirs(work_dir)
    instructions = os.path.join(folder, "instructions.md")
    with open(instructions, "w", encoding="utf-8") as f:
        f.write(shared.SYSTEM_PROMPT)
    cmd = codex_no_tools.without_tools(codex_command(model_id, work_dir, instructions), model_id, folder)

    def call(prompt: str) -> dict:
        start = time.time()
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=TIMEOUT_SECONDS)
        ev = parse_events(proc.stdout)
        if ev["tools"]:
            raise RuntimeError(f"the model used a tool {ev['tools']}; reply discarded")
        if not ev["messages"] or not ev["messages"][-1].strip():
            why = next((e for e in reversed(ev["errors"]) if e), "") or (proc.stderr or proc.stdout).strip()[-300:]
            raise RuntimeError(f"exit {proc.returncode}, no reply: {why[:300]}")
        usage = ev["usage"]
        return {
            "model": model_id, "effort": EFFORT,
            "response": ev["messages"][-1].strip(),
            "input_tokens": usage.get("input_tokens"),
            "cached_input_tokens": usage.get("cached_input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": usage.get("reasoning_output_tokens"),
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
    shared.generate(model, f"{model_id}-{EFFORT}", lambda folder: make_codex_call(model_id, folder),
                    GAMES, RUNS, WORKERS, RETRIES)


if __name__ == "__main__":
    main()
