"""Shared machinery of the task files path_cost.py, topological_order.py and one_step.py.

A task file defines the questions (prompt text, answer format, scoring); this module does the rest:
    * loads the saved instances (Graph/Instances/<task>.json, made by make_task_instances.py)
    * builds the prompts in the same layout as structure.py (twinport encoding, VERTEX ORDER, QUESTION)
    * runs them against one SLM through structure.py's call_model (same server, model and temperature
      settings, so set_model.py changes them for the task files too), saving every reply the moment it arrives
    * writes the CSV and the text summary, for SLM runs and (through claude.py / gpt.py) for LLM runs

Task file interface:  NAME, EXTRA_FIELDS, SCORE_PARTS, SUMMARY_GROUPS (a field name, or a tuple of names for a
                      cross-table), build_question(inst, graph) -> text, row_extras(inst, graph) -> dict,  score(inst, response) -> dict with "Score" and the part scores.
"""
import csv
import importlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import structure as st
from graph import Graph

csv.field_size_limit(2**31 - 1)

BASE_DIR = Path(__file__).resolve().parent
INSTANCES_DIR = BASE_DIR / "Instances"
TASK_NAMES = ("path_cost", "topological_order", "one_step")
ENCODINGS = ("twinport_compressed",)      # add "twinport" to also ask every question with the full encoding
MIN_GROUP_SIZE = 5                       # smallest group used in the "biggest gaps" list
MAX_CONSECUTIVE_ERRORS = 5                # an SLM run stops after this many failed calls in a row (server down?)

COMMON_FIELDS = ["Instance", "Graph Set", "Graph File", "Graph Type", "Number of Nodes", "Number of Edges",
                 "Density", "Size", "Encoding"]
RESPONSE_FIELDS = ["Execution Time (s)", "Prompt", "Raw Response", "Status"]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def task_module(name):
    return importlib.import_module(name)


# ----------------------------------------------------------------------------
# instances and prompts
# ----------------------------------------------------------------------------

def load_instances(name):
    path = INSTANCES_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run  python Graph/make_task_graphs.py  and then  "
                                f"python Graph/make_task_instances.py")
    return json.loads(path.read_text(encoding="utf-8"))["instances"]


def load_graph(inst):
    return Graph.from_file(str(BASE_DIR / inst["graph_set"] / inst["graph_file"]))


def size_bucket(n):
    """Same rule as structure.py's reports (every task graph here has at most 40 vertices)."""
    return "small" if n < 20 else "medium" if n <= 50 else "large"


def build_task_prompt(graph, question, encoding):
    """Same layout as structure.build_prompt, with the task's own question text."""
    compressed = encoding == "twinport_compressed"
    explanation = st.COMPRESSED_TWINPORT_EXPLANATION if compressed else st.TWINPORT_EXPLANATION
    vertices = sorted(graph.vertices, key=Graph._natural_sort_key)
    return ("DO NOT USE THE INTERNET.\n" + explanation + "\nGRAPH:\n" + graph.twinport_description(compressed=compressed)
            + "\nVERTEX ORDER: " + ", ".join(vertices) + "\n\nQUESTION:\n" + question
            + "\nDo not include an explanation or any other text.\n")


def task_items(name):
    """Every prompt of a task, in a fixed order, each with the CSV row it belongs to."""
    task, items = task_module(name), []
    for inst in load_instances(name):
        graph = load_graph(inst)
        question = task.build_question(inst, graph)
        for encoding in ENCODINGS:
            row = {"Instance": inst["id"], "Graph Set": inst["graph_set"], "Graph File": inst["graph_file"],
                   "Graph Type": "directed" if inst["directed"] else "undirected",
                   "Number of Nodes": inst["n"], "Number of Edges": inst["m"], "Density": inst["density"],
                   "Size": size_bucket(inst["n"]), "Encoding": encoding, **task.row_extras(inst, graph)}
            items.append({"id": f"{inst['id']}/{encoding}", "part": name, "group": name, "index": len(items) + 1,
                          "item": inst, "prompt": build_task_prompt(graph, question, encoding), "row": row})
    return items


def llm_records(parts):
    """Records for claude.py / gpt.py: the prompts of every task named in `parts`."""
    records = []
    for name in TASK_NAMES:
        if name in parts:
            records.extend(task_items(name))
    return records


TASK_SHARE = {"path_cost": 0.3, "topological_order": 0.2, "one_step": 0.5}      # share of a sample per task


def fair_sample(items, n=100, seed=42):
    """A seeded random sample of n prompts of the new tasks that is fair across tasks and groups: the tasks get
    30% / 20% / 50% (path cost / topological order / one-step), and inside a task the prompts are drawn
    round-robin from its groups (STRATA of the task file: e.g. length class x valid x size for path cost), so
    every group is represented about equally. The same (n, seed) always gives the same prompts, so an SLM run
    and the LLM runs can be compared on identical prompts. `items` are task_items() entries or llm records."""
    present = {name: [i for i in items if i["part"] == name] for name in TASK_NAMES}
    present = {name: group for name, group in present.items() if group}
    if not present:
        return []
    total = sum(TASK_SHARE[name] for name in present)
    raw = {name: n * TASK_SHARE[name] / total for name in present}
    quota = {name: int(raw[name]) for name in present}
    for name in sorted(present, key=lambda k: raw[k] - quota[k], reverse=True)[:n - sum(quota.values())]:
        quota[name] += 1
    chosen = []
    for name, group in present.items():
        fields = task_module(name).STRATA
        strata = defaultdict(list)
        for item in group:
            strata[tuple(str(item["row"][f]) for f in fields)].append(item)
        rng = random.Random(f"{seed}-{name}")
        for members in strata.values():
            rng.shuffle(members)
        keys = sorted(strata)
        rng.shuffle(keys)
        picked = []
        while len(picked) < min(quota[name], len(group)):
            for key in keys:
                if strata[key] and len(picked) < quota[name]:
                    picked.append(strata[key].pop())
        chosen.extend(picked)
    position = {item["id"]: i for i, item in enumerate(items)}
    return sorted(chosen, key=lambda item: position[item["id"]])


def known_task_ids():
    """Ids of every task prompt that exists (tasks whose instances are not generated yet are skipped)."""
    ids = set()
    for name in TASK_NAMES:
        try:
            ids.update(i["id"] for i in task_items(name))
        except FileNotFoundError:
            pass
    return ids


# ----------------------------------------------------------------------------
# reading the models' answers
# ----------------------------------------------------------------------------

UNPARSED = "unparsed"          # the label is missing or its value cannot be read

# Reading the answers is deliberately lenient: the benchmark measures graph reasoning, not formatting.
# The model may use any case, '=' or ':', markdown, bullets, quotes, JSON-style labels, prose around the answer,
# a list without brackets, 'between B and D' / 'B->D' / 'B-D' / '(B, D)' for an edge, 'yes'/'valid' for True, a
# unicode minus, thousands commas ... Vertex names are matched against the graph's own vertex list (names=...),
# so no separator has to be guessed.  Only a missing label or an unreadable value counts as 'unparsed'.

_UNICODE = {0x2212: "-", 0x2013: "-", 0x2014: "-", 0x2010: "-", 0x2011: "-", 0xFF1A: ":", 0xFF1D: "=", 0x201C: '"',
            0x201D: '"', 0x2018: "'", 0x2019: "'", 0x00A0: " ", 0x221E: "inf"}
_NONE_WORDS = r"(?:none|null|nil|n/?a|empty|nothing|no)"
_NUMBER = r"[-+]?\s?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?inf(?:inity)?"


def clean_text(response):
    text = re.sub(r"(?m)^([ \t]*)\*[ \t]+", r"\1- ", str(response).replace("\r\n", "\n").replace("\r", "\n"))
    return text.replace("*", "").replace("`", "").translate(_UNICODE)


class Names:
    """The vertex names of one graph, matched case-insensitively and only as whole tokens."""

    def __init__(self, names):
        self.canon = {n.lower(): n for n in names}
        ordered = sorted(self.canon.values(), key=len, reverse=True)
        self.regex = (re.compile(r"(?<![A-Za-z0-9_.])(" + "|".join(re.escape(n) for n in ordered) + r")(?![A-Za-z0-9_])",
                                 re.IGNORECASE) if ordered else None)

    def find(self, text):
        return [self.canon[m.group(1).lower()] for m in self.regex.finditer(text)] if self.regex else []


_NAMES_CACHE = {}


def vertex_names(inst):
    """Names object of the instance's graph (cached)."""
    key = (inst["graph_set"], inst["graph_file"])
    if key not in _NAMES_CACHE:
        _NAMES_CACHE[key] = Names(load_graph(inst).vertices)
    return _NAMES_CACHE[key]


_GENERIC = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z][A-Za-z0-9]*)(?![A-Za-z0-9_])")
_FILLER = {"none", "null", "nil", "na", "n", "a", "the", "is", "and", "to", "between", "vertex", "node", "edge", "from",
           "no", "yes", "true", "false", "empty", "nothing", "inf", "e"}


def _find(text, names):
    if names is not None:
        return names.find(text)
    return [t for t in _GENERIC.findall(text) if t.lower() not in _FILLER]


def _label_regex(label):
    words = [re.escape(w) for w in re.split(r"[_\s]+", label) if w]
    return (r"(?<![A-Za-z0-9])[\"']?" + r"[_ \t\-]*".join(words) + r"[\"']?[ \t]*(?::|=|->|=>)[ \t]*(.*)$")


_LABEL_LINE = re.compile(r"^[\W_]*[A-Za-z]{3,}(?:[_ \-][A-Za-z]+)*[ \t]*[:=]")


def _depth(text):
    return sum(text.count(c) for c in "([{") - sum(text.count(c) for c in ")]}")


def label_value(response, label):
    """The text after the LAST occurrence of the label ('NEXT_NODE: V4', 'next node = V4', '"NEXT_NODE": "V4"',
    '- **NEXT_NODE**: V4' ...), joined with the lines that continue it; None when the label is absent."""
    lines = clean_text(response).split("\n")
    pattern = re.compile(_label_regex(label), re.IGNORECASE)
    hit = None
    for i, line in enumerate(lines):
        match = pattern.search(line)
        if match:
            hit = (i, match.group(1).strip())
    if hit is None:
        return None
    i, value = hit
    nxt = i + 1
    if not value:                                     # value on the following line(s)
        while nxt < len(lines) and not lines[nxt].strip():
            nxt += 1
        gathered = []
        bullet = re.compile(r"^\s*(?:[-\u2022\u00b7]|\d+[.)])\s*")
        if nxt < len(lines) and not _LABEL_LINE.match(lines[nxt]):
            gathered.append(lines[nxt].strip())
            nxt += 1
            while bullet.match(gathered[0]) and nxt < len(lines) and bullet.match(lines[nxt]):
                gathered.append(lines[nxt].strip())
                nxt += 1
        value = " ".join(gathered)
    while _depth(value) > 0 and nxt < len(lines) and nxt < i + 60:      # unbalanced brackets: it continues
        value += " " + lines[nxt].strip()
        nxt += 1
    return value


def parse_bool(text):
    if text is None:
        return UNPARSED
    match = re.match(r"[\W_]*(true|false|yes|no|valid|invalid|correct|incorrect)\b", text, re.IGNORECASE)
    if not match:
        return UNPARSED
    return match.group(1).lower() in ("true", "yes", "valid", "correct")


def is_none_text(text):
    return text is not None and re.match(rf"[\W_]*{_NONE_WORDS}\b", text, re.IGNORECASE) is not None


def parse_number(text):
    """float, None for 'None', UNPARSED otherwise ('inf' gives float inf). Reads the first number, so '65.21',
    '= 65.21.', 'about 1,234.5', '-.5', '5e-2' and '$12' all work."""
    if text is None:
        return UNPARSED
    if is_none_text(text):
        return None
    match = re.search(_NUMBER, text, re.IGNORECASE)
    if not match or len(re.sub(r"[\W_]", "", text[:match.start()])) > 20:
        return UNPARSED
    value = match.group(0).replace(" ", "").replace(",", "").lower()
    if "inf" in value:
        return float("-inf" if value.startswith("-") else "inf")
    return float(value)


def parse_vertex(text, names=None):
    """The first vertex named in the text."""
    if text is None:
        return UNPARSED
    found = _find(text, names)
    return found[0] if found else UNPARSED


def parse_list(text, names=None):
    """The vertices inside the first [...] / (...) (or in the whole text when there is no bracket), in order.
    [] for an empty list, 'none', 'nothing' ..."""
    if text is None:
        return UNPARSED
    inner = re.search(r"\[(.*?)\]", text) or re.search(r"\((.*?)\)", text)
    body = inner.group(1) if inner else text
    found = _find(body, names)
    if found:
        return found
    if not body.strip(" \t,;.-") or re.search(rf"\b{_NONE_WORDS}\b", body, re.IGNORECASE):
        return []
    return UNPARSED


def parse_dict(text, names=None):
    """{vertex: number} from '{"V2": 3.5, "V4": 1}', 'V2: 3.5, V4: 1', 'V2 = 3.5', 'V2 -> 3.5', '(V2, 3.5)';
    {} for '{}' or 'none'; UNPARSED otherwise."""
    if text is None:
        return UNPARSED
    token = r"[A-Za-z][A-Za-z0-9]*"
    if names is not None and names.regex is not None:
        token = "(?:" + "|".join(re.escape(n) for n in sorted(names.canon.values(), key=len, reverse=True)) + ")"
    pairs = re.findall(rf"(?<![A-Za-z0-9_.])[\"']?({token})[\"']?\s*(?::|=>|->|=|,)\s*[\"']?({_NUMBER})",
                       text, re.IGNORECASE)
    if pairs:
        out = {}
        for k, v in pairs:
            out[names.canon.get(k.lower(), k) if names is not None else k] = parse_number(v)
        return out
    if not re.sub(r"[\W_]", "", text) or re.search(rf"\b{_NONE_WORDS}\b", text, re.IGNORECASE):
        return {}
    return UNPARSED


def parse_edge(text, directed=True, names=None):
    """('U', 'V') = the first two vertices named ('U->V', 'U-V', '(U, V)', 'U to V', 'between U and V');
    None for 'None'; UNPARSED otherwise."""
    if text is None:
        return UNPARSED
    found = _find(text, names)
    if len(found) >= 2:
        return (found[0], found[1])
    if is_none_text(text) or (not found and re.search(rf"\b{_NONE_WORDS}\b", text, re.IGNORECASE)):
        return None
    return UNPARSED


def same_number(a, b, tolerance=1e-6):
    return a is not None and b is not None and a != UNPARSED and b != UNPARSED and abs(a - b) <= tolerance


def set_credit(expected, predicted):
    """1.0 for an exact match of two collections; otherwise the share of correct entries divided by the larger
    size (a wrong or extra entry counts against it). Two empty collections match."""
    if predicted == UNPARSED:
        return 0.0
    if not expected and not predicted:
        return 1.0
    return len(set(expected) & set(predicted)) / max(len(set(expected)), len(set(predicted)))


# ----------------------------------------------------------------------------
# CSV and summary
# ----------------------------------------------------------------------------

def result_rows(name, items, results):
    """The CSV rows of every prompt that has a result; replies that are not ok get no score."""
    task, rows = task_module(name), []
    for item in items:
        res = results.get(item["id"])
        if res is None:
            continue
        row = dict(item["row"], Prompt=item["prompt"], **{"Execution Time (s)": res.get("duration_s", "")})
        if res.get("status") == "ok":
            row.update({"Raw Response": res["response"], "Status": "ok"})
            row.update(task.score(item["item"], res["response"]))
        else:
            row.update({"Raw Response": "ERROR: " + str(res.get("error") or res.get("response") or "failed"),
                        "Status": res.get("status") if res.get("status") in ("context_limit",) else "error"})
        rows.append(row)
    return rows


def summary_text(name, rows):
    task = task_module(name)
    ok = [r for r in rows if r["Status"] == "ok"]
    counts = Counter(r["Status"] for r in rows)
    lines = [f"{name}: {len(rows)} prompts answered, {len(ok)} ok, {counts['context_limit']} context-limit errors, "
             f"{counts['error']} other errors"]
    if not ok:
        return "\n".join(lines) + "\n"
    unparsed = sum(1 for r in ok if r.get("Parsed") == "no")
    total = 100                                  # every task scores a reply out of 100
    mean = lambda rs, field: sum(float(r[field]) for r in rs) / len(rs)
    partly = sum(1 for r in ok if str(r.get("Unreadable Lines", 0)) not in ("0", ""))
    lines.append(f"Replies with no readable answer line: {unparsed}   with at least one unreadable answer line: {partly}")
    lines.append(f"MEAN SCORE (ok replies): {mean(ok, 'Score'):.1f} / {total}   exact: "
                 f"{100 * sum(1 for r in ok if float(r['Score']) >= total) / len(ok):.1f}% scored {total}")
    lines.append("Mean per part:  " + "   ".join(f"{label} {mean(ok, label):.1f}" + (f"/{top}" if top else "")
                                                for label, top in task.SCORE_PARTS))
    spreads = []
    for group in task.SUMMARY_GROUPS:
        fields = (group,) if isinstance(group, str) else tuple(group)
        lines.append("\nBy " + " x ".join(fields) + ":")
        buckets = defaultdict(list)
        for r in ok:
            buckets[" / ".join(str(r[f]) for f in fields)].append(r)
        for key in sorted(buckets):
            rs = buckets[key]
            lines.append(f"  {key:<34} n={len(rs):<4} mean {mean(rs, 'Score'):5.1f}   "
                         + "   ".join(f"{label.replace(' Score', '')} {mean(rs, label):4.1f}" for label, _ in task.SCORE_PARTS))
        solid = {k: v for k, v in buckets.items() if len(v) >= MIN_GROUP_SIZE}
        if len(fields) == 1 and len(solid) >= 2:
            means = {k: mean(v, "Score") for k, v in solid.items()}
            best, worst = max(means, key=means.get), min(means, key=means.get)
            if means[best] > means[worst]:
                    spreads.append((means[best] - means[worst], fields[0], best, means[best], worst, means[worst]))
    if spreads:
        lines.append(f"\nBIGGEST GAPS (best group minus worst group, groups with at least {MIN_GROUP_SIZE} replies):")
        for gap, field, best, best_mean, worst, worst_mean in sorted(spreads, reverse=True):
            lines.append(f"  {gap:5.1f}  {field}: {best} {best_mean:.1f}  vs  {worst} {worst_mean:.1f}")
    return "\n".join(lines) + "\n"


def write_outputs(name, items, results, out_dir):
    """llm_log_<name>.csv and .txt in out_dir, from the results (id -> {'status','response','duration_s','error'})."""
    task = task_module(name)
    fields = (COMMON_FIELDS + task.EXTRA_FIELDS + RESPONSE_FIELDS + ["Parsed", "Unreadable Lines", "Score"]
              + [label for label, _ in task.SCORE_PARTS] + task.PARSED_FIELDS)
    rows = result_rows(name, items, results)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"llm_log_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(fields)), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    text = summary_text(name, rows)
    (out_dir / f"llm_log_{name}.txt").write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------------
# SLM run
# ----------------------------------------------------------------------------

def load_jsonl(path):
    results = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    results[r["id"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass
    return results


def run_slm(name, limit=None, only_ids=None, out_dir=None):
    """Send every prompt of the task to the SLM configured in structure.py. Safe to stop and run again.
    only_ids: send just these prompts (a sample). out_dir: where the results go (default structure.OUTPUT_DIR)."""
    items = task_items(name)
    if only_ids is not None:
        items = [i for i in items if i["id"] in only_ids]
    if limit:
        items = items[:limit]
    out_dir = Path(out_dir) if out_dir else st.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / f"responses_{name}.jsonl"
    results = load_jsonl(store)
    known = {i["id"] for i in items}
    todo = [i for i in items if results.get(i["id"], {}).get("status") != "ok"]
    print(f"{name}: {len(items)} prompts, {len(items) - len(todo)} already answered, {len(todo)} to send "
          f"(model {st.LM_STUDIO_MODEL}). Results in {out_dir}", flush=True)
    failures_in_a_row = 0
    try:
        for number, item in enumerate(todo, 1):
            started = time.time()
            try:
                response = st.call_model(item["prompt"])
                if not response:
                    raise ValueError("Empty model response")
                result = {"id": item["id"], "status": "ok", "response": response}
                failures_in_a_row = 0
            except Exception as exc:
                context = isinstance(exc, st.ContextTooLargeError)
                result = {"id": item["id"], "status": "context_limit" if context else "error", "error": str(exc)[:500]}
                failures_in_a_row = 0 if context else failures_in_a_row + 1
            result.update(duration_s=round(time.time() - started, 2), time=time.strftime("%Y-%m-%d %H:%M:%S"))
            results[item["id"]] = result
            with store.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"[{number}/{len(todo)}] {item['id']}: {result['status']}", flush=True)
            if failures_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                print(f"\nSTOPPED: {failures_in_a_row} failed calls in a row (is the model server running?). "
                      f"Fix it and run again: the answered prompts are kept.", flush=True)
                break
    finally:
        text = write_outputs(name, items, {k: v for k, v in results.items() if k in known}, out_dir)
    print("\n" + text)


def slm_main(name):
    """Command line of a task file:  python Graph/<task>.py [--limit N]"""
    import argparse
    parser = argparse.ArgumentParser(description=task_module(name).__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only the first N prompts (a quick test)")
    run_slm(name, parser.parse_args().limit)
