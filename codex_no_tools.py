"""Takes every tool away from a  codex exec  command. Used by game_gpt.py, CSP/gpt.py and
Graph/gpt.py.

Switching features off (--disable ...) is not enough: Codex's model catalog marks models
such as gpt-6-luna and gpt-6.1-terra "code_mode_only", which still offers them a JavaScript
runner (a calculator) and sub-agents. without_tools() therefore also
    * hands Codex a copy of the model's catalog entry with those removed,
    * turns off web search, the question-to-the-user tool and the skill, permission and
      environment messages,
    * and, BEFORE anything is sent, checks against a fake API on this machine that the
      request carries no tool at all. If it carries one, the script stops.
"""
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Settings that remove what the feature switches leave behind.
NO_EXTRAS = ["web_search=disabled",
             "tools.experimental_request_user_input.enabled=false",
             "skills.include_instructions=false",
             "include_permissions_instructions=false",
             "include_environment_context=false"]


def without_tools(cmd: list, model_id: str, folder: str) -> list:
    """`cmd` (a full  codex exec  command for `model_id`) plus everything that removes the
    tools, once the offline check has passed. `folder` is a private temporary folder for
    the catalog file, outside the model's working folder."""
    catalog = os.path.join(folder, "catalog.json")
    _tool_free_catalog(cmd[:cmd.index("exec")], model_id, catalog)
    cmd = cmd + ["--strict-config",                  # a renamed setting stops the run, never ignored
                 "-c", f"model_catalog_json={catalog.replace(os.sep, '/')}"]
    for setting in NO_EXTRAS:
        cmd += ["-c", setting]
    _check_no_tools(cmd)
    return cmd


def _tool_free_catalog(launcher: list, model_id: str, path: str):
    """Codex's catalog entry for the model, minus everything that adds tools."""
    out = subprocess.run(launcher + ["debug", "models"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=120)
    try:
        entry = next(m for m in json.loads(out.stdout)["models"] if m["slug"] == model_id)
    except (json.JSONDecodeError, KeyError, StopIteration):
        raise SystemExit(f"'{model_id}' is not in the output of  codex debug models  "
                         f"(update Codex or check the login). {out.stderr.strip()[:300]}")
    for key in ("tool_mode", "multi_agent_version", "multi_agent_reasoning_effort", "apply_patch_tool_type"):
        entry.pop(key, None)
    entry.update(shell_type="disabled", experimental_supported_tools=[], supports_search_tool=False)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"models": [entry]}, f)


def _check_no_tools(cmd: list):
    """Runs the exact command once against a fake API on this machine and reads which tools
    Codex attached to the request. Costs nothing and sends nothing to OpenAI. Stops the run
    unless there are none."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            self.send_error(400)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake_api = ["model_provider=offline_check",
                "model_providers.offline_check.name=offline_check",
                f"model_providers.offline_check.base_url=http://127.0.0.1:{server.server_address[1]}/v1",
                "model_providers.offline_check.wire_api=responses",
                "model_providers.offline_check.request_max_retries=0",
                "model_providers.offline_check.stream_max_retries=0"]
    try:
        proc = subprocess.run(cmd + [arg for setting in fake_api for arg in ("-c", setting)],
                              input="ping", capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=120)
    finally:
        server.shutdown()
        server.server_close()
    if not bodies:
        raise SystemExit("STOP: could not check which tools Codex offers, so nothing was sent.\n"
                         f"{(proc.stderr or proc.stdout).strip()[-600:]}")
    body = json.loads(bodies[0])
    tools = list(body.get("tools") or [])
    for item in body.get("input") or []:
        tools += item.get("tools") or []
    if tools:
        names = [t.get("name") or t.get("type") for t in tools]
        raise SystemExit(f"STOP: Codex would offer the model these tools: {names}. Nothing was sent. A Codex "
                         "update probably added them: extend codex_no_tools.py or the script's DISABLED_FEATURES.")
    print("Tool check passed: Codex offers the model no tools.\n", flush=True)
