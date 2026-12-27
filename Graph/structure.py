"""Ask three independent structure questions (adjacency matrix, cycles/self-loops, and vertex degrees) per graph and score responses locally."""
import ast
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

from graph import Graph

# Prompts of the largest graphs are over 250,000 characters; the judge reads them back from the CSV.
csv.field_size_limit(2**31 - 1)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_STUDIO_MODEL = "qwen3-4b-instruct-2507"
SLM_TEMPERATURE = 0.3
MAX_PROMPTS_COUNT = None
NUMBER_OF_GRAPHS = None
NUMBER_OF_PROMPTS_PER_GRAPH = 1  # repetitions of each of the three questions
PAIRED_MAX_VERTICES = 40  # paired mode uses EVERY graph with at most this many vertices (no sampling)
ITEM_SEED = 42
QUESTIONS = ("cycles", "adjacency_matrix", "vertex_degrees")

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / LM_STUDIO_MODEL
LLM_LOG_FILE = OUTPUT_DIR / "llm_log_structure_separate.txt"
LLM_CSV_LOG_FILE = OUTPUT_DIR / "llm_log_structure_separate.csv"
PROGRESS_FILE = OUTPUT_DIR / "progress_structure.json"
MODES = ("main", "paired")  # both are always run, each with its own CSV and summary file

TWINPORT_EXPLANATION = """Each edge ticket lists its endpoints and weight. For a directed graph,
A:p01 -> B:p01 means an edge from A to B; for an undirected graph,
A:p01 <-> B:p01 means an edge between A and B. Port numbers are local labels.
The incidence ledger repeats the same edges by vertex; IN and OUT indicate direction.
"""
COMPRESSED_TWINPORT_EXPLANATION = """Each edge ticket lists its endpoints and weight. For a directed graph,
A:p01 -> B:p01 means an edge from A to B; for an undirected graph,
A:p01 <-> B:p01 means an edge between A and B. Port numbers are local labels.
Vertices listed in VERTEX ORDER with no edge ticket are isolated.
"""

QUESTION_TEXT = {
    "cycles": """Determine whether the graph has any self-loops and whether it has a cycle.
A self-loop DOES NOT count as a cycle. In a directed graph, a directed cycle follows the arrows and has at least two distinct vertices. In an undirected graph, an undirected cycle has at least three distinct vertices.
If there is a self-loop, give any one as a repeated vertex, for example A-A; otherwise give None.
If there is a cycle, give any one simple cycle, with its first vertex repeated at the end, or None if there is no cycle. Vertex names are separated by hyphens.
Use exactly these four lines, substituting the appropriate values:
HAS_SELF_LOOPS: True or False
EXAMPLE_SELF_LOOP: A-A or None
HAS_CYCLE: True or False
EXAMPLE_CYCLE: A-B-C-A or None
Do NOT copy the example values; answer for the actual graph above with the correct values.
""",
    "adjacency_matrix": """Give the entire weighted adjacency matrix as a Python list of lists.
Use the vertex order given below for both rows and columns. Entry [i][j] is the
weight of the edge from row vertex i to column vertex j, or 0 if there is no edge.
For an undirected graph, the matrix is symmetric. Output exactly one labelled value:
ADJACENCY MATRIX: a Python list of lists.
Example for a different directed graph with vertices A, B, C in that order and
edges A -> B of weight 2 and C -> A of weight 3:
ADJACENCY MATRIX: [[0, 2, 0], [0, 0, 0], [3, 0, 0]]
This example only demonstrates the format. Do NOT copy its values; answer for
the actual graph above.""",
    "vertex_degrees": """Give the in-degree and out-degree of every vertex, including isolated
vertices. For an undirected graph, use the number of distinct incident edges for
both values; count a self-loop once. For a directed graph, a self-loop contributes
one to both in-degree and out-degree. Output exactly one labelled Python dictionary.
Example for a different directed graph with vertices A, B, C and edges A -> B
and C -> A:
VERTEX_DEGREES: {"A": {"in_degree": 1, "out_degree": 1}, "B": {"in_degree": 1, "out_degree": 0}, "C": {"in_degree": 0, "out_degree": 1}}
This example only demonstrates the format. Do NOT copy its values; answer for
the actual graph above.""",
}


def build_prompt(graph, question, encoding=None):
    encoding = encoding or "twinport_compressed"
    if encoding in ("twinport", "twinport_compressed"):
        description = graph.twinport_description(compressed=encoding == "twinport_compressed")
        explanation = COMPRESSED_TWINPORT_EXPLANATION if encoding == "twinport_compressed" else TWINPORT_EXPLANATION
    else:
        raise ValueError(f"Unknown encoding: {encoding}")
    vertices = sorted(graph.vertices, key=Graph._natural_sort_key)
    return ("DO NOT USE THE INTERNET.\n" + explanation + "\nGRAPH:\n" + description
            + "\nVERTEX ORDER: " + ", ".join(vertices) + "\n\nQUESTION:\n"
            + QUESTION_TEXT[question] + "\nDo not include an explanation or any other text.\n")


class ContextTooLargeError(RuntimeError):
    """The model server rejected the prompt for exceeding its context limit."""


def is_context_limit_error(message):
    text = str(message).lower()
    return any(phrase in text for phrase in (
        "context length", "context window", "context size", "context limit",
        "context_length_exceeded", "maximum context", "max context", "too many tokens",
        "prompt is too long", "prompt too long", "input is too long", "input too long",
        "exceeds the available context", "exceeds context"))


def call_model(prompt):
    import requests
    response = requests.post(LM_STUDIO_URL, json={"model": LM_STUDIO_MODEL,
        "messages": [{"role": "user", "content": prompt}], "temperature": SLM_TEMPERATURE,
        "seed": random.randint(1, 10000000)}, timeout=600)
    if not response.ok:
        if is_context_limit_error(response.text):
            raise ContextTooLargeError(response.text)
        response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def find_cycle(graph):
    """Find a simple cycle, excluding self-loops and undirected backtracking."""
    visited, active, parent = set(), set(), {}
    for root in graph.vertices:
        if root in visited:
            continue
        visited.add(root)
        active.add(root)
        parent[root] = None
        stack = [(root, iter(graph.adjacency[root]))]
        while stack:
            u, neighbors = stack[-1]
            v = next(neighbors, None)
            if v is None:
                active.remove(u)
                stack.pop()
                continue
            if v == u:
                continue
            if not graph.is_directed() and v == parent[u]:
                continue
            if v in active:
                path = [u]
                while path[-1] != v:
                    path.append(parent[path[-1]])
                return list(reversed(path)) + [v]
            if v not in visited:
                visited.add(v)
                active.add(v)
                parent[v] = u
                stack.append((v, iter(graph.adjacency[v])))
    return None


def valid_cycle(graph, cycle):
    if len(cycle) < 3 or cycle[0] != cycle[-1]:
        return False
    nodes = cycle[:-1]
    if len(set(nodes)) != len(nodes):
        return False
    if len(nodes) == 2 and not graph.is_directed():
        return False
    return all(u in graph.adjacency and v in graph.adjacency[u]
               for u, v in zip(cycle, cycle[1:]))


# Reading the answers is lenient on purpose: only the graph reasoning is graded, not the formatting. The label may
# be missing, in any case, with ':' or '=', in bold / bullets / quotes / a code fence ("```python"), the value may
# have prose or a trailing period around it. The LAST occurrence of a label wins (echoed format lines come first).
_UNICODE = {0x2212: "-", 0x2013: "-", 0x2014: "-", 0x2010: "-", 0xFF1A: ":", 0x201C: '"', 0x201D: '"',
            0x2018: "'", 0x2019: "'", 0x00A0: " "}


def _clean(response):
    text = re.sub(r"(?m)^([ \t]*)\*[ \t]+", r"\1- ", str(response).replace("\r\n", "\n").replace("\r", "\n"))
    return text.replace("*", "").replace("`", "").translate(_UNICODE)


def _after_label(response, label):
    """The cleaned text after the last 'LABEL:' / 'LABEL =' (the label may be quoted or have spaces/underscores
    in either place), or None if the label is absent."""
    words = [re.escape(w) for w in re.split(r"[_\s]+", label) if w]
    pattern = re.compile(r"(?<![A-Za-z0-9])[\"']?" + r"[_ \t\-]*".join(words) + r"[\"']?[ \t]*[:=][ \t]*", re.IGNORECASE)
    text = _clean(response)
    found = list(pattern.finditer(text))
    return text[found[-1].end():] if found else None


def _balanced(text, opener):
    """The first bracketed group of text that starts with `opener` ('[' or '{'), or None."""
    closer, start = {"[": "]", "{": "}"}[opener], text.find(opener)
    if start < 0:
        return None
    depth, quote = 0, None
    for i in range(start, len(text)):
        c = text[i]
        if quote:
            quote = None if c == quote else quote
        elif c in "\"'":
            quote = c
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1] if c == closer else None
    return None


def _literal(response, label, opener):
    """The Python literal (list for '[', dict for '{') of the answer: after the label if it is there, otherwise
    the first such bracket group anywhere in the reply."""
    for text in (_after_label(response, label), _clean(response)):
        group = _balanced(text, opener) if text is not None else None
        if group is None:
            continue
        for load in (ast.literal_eval, json.loads):
            try:
                return load(group)
            except (ValueError, SyntaxError, TypeError):
                pass
    return None


def _line_value(response, label):
    """The rest of the line after the last 'LABEL:' with quotes / trailing punctuation removed, or None."""
    rest = _after_label(response, label)
    if rest is None:
        return None
    return rest.split("\n", 1)[0].strip().strip("\"'").rstrip(".,;").strip().strip("\"'").strip()


def _boolean(response, label):
    value = _line_value(response, label)
    match = re.match(r"(true|false|yes|no)\b", value or "", re.IGNORECASE)
    return None if not match else match.group(1).lower() in ("true", "yes")


def _vertex_chain(value):
    """'A-B-C-A', 'A -> B -> C -> A' or 'A, B, C, A' as a list of vertex names."""
    return [t for t in re.split(r"\s*(?:->|-+|\u2192|,)\s*", value.strip("[]() ")) if t]


def score_response(response, graph, question):
    """Return an exact result and an interpretable partial score out of 100."""
    if question == "cycles":
        loop, cyclic = _boolean(response, "HAS_SELF_LOOPS"), _boolean(response, "HAS_CYCLE")
        loop_example = _line_value(response, "EXAMPLE_SELF_LOOP")
        example = _line_value(response, "EXAMPLE_CYCLE")
        loop_vertices = [v for v, neighbors in graph.adjacency.items() if v in neighbors]
        if loop_vertices:
            parts = _vertex_chain(loop_example) if loop_example is not None else []
            loop_example_ok = len(parts) == 2 and parts[0] == parts[1] and parts[0] in loop_vertices
        else:
            loop_example_ok = loop_example is not None and loop_example.lower() == "none"
        witness = find_cycle(graph)
        cycle_ok = (example is not None and example.lower() == "none") if witness is None else (
            example is not None and valid_cycle(graph, _vertex_chain(example)))
        checks = [loop == graph.has_self_loops(), loop_example_ok, cyclic == bool(witness), cycle_ok]
        score = sum(weight for ok, weight in zip(checks, (10, 40, 10, 40)) if ok)
        return {"score": score, "exact": all(checks),
                "expected": {"has_self_loops": graph.has_self_loops(), "has_cycle": bool(witness),
                             "example_self_loop": [loop_vertices[0], loop_vertices[0]] if loop_vertices else None,
                             "example_cycle": witness},
                "parsed": {"has_self_loops": loop, "example_self_loop": loop_example,
                           "has_cycle": cyclic, "example_cycle": example},
                "detail": {"self_loops_correct": checks[0], "example_self_loop_valid": checks[1],
                           "cycle_verdict_correct": checks[2], "example_cycle_valid": checks[3]}}
    if question == "adjacency_matrix":
        value = _literal(response, "ADJACENCY MATRIX", "[")
        n = len(graph.vertices)
        valid = (isinstance(value, list) and len(value) == n and all(
            isinstance(row, list) and len(row) == n and all(type(x) in (int, float) for x in row)
            for row in value))
        matrix = value if valid else None
        score = graph.get_adjacency_matrix_entry_score(matrix) if valid else 0.0
        return {"score": round(score * 100, 2), "exact": bool(valid and graph.adjacency_matrix_matches(matrix)),
                "expected": graph.get_adjacency_matrix(), "parsed": matrix,
                "detail": {"row_score": graph.get_adjacency_matrix_row_score(matrix) if valid else 0.0}}
    if question == "vertex_degrees":
        value = _literal(response, "VERTEX_DEGREES", "{")
        valid = isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, dict) and
            all(type(v.get(key)) is int and v[key] >= 0 for key in ("in_degree", "out_degree"))
            for k, v in value.items())
        degrees = value if valid else None
        truth = {v: {k: d[k] for k in ("in_degree", "out_degree")} for v, d in
                 graph.get_indegree_and_outdegree_of_every_vertex().items()}
        score = graph.get_vertex_degrees_score(degrees) if valid else 0.0
        exact = valid and set(degrees) == set(truth) and all(
            all(degrees[v][k] == truth[v][k] for k in ("in_degree", "out_degree")) for v in truth)
        return {"score": round(score * 100, 2), "exact": bool(exact), "expected": truth,
                "parsed": degrees, "detail": {}}
    raise ValueError(f"Unknown question: {question}")


def make_combinations(mode="main"):
    candidates = [(kind, p.name) for kind in ("directed", "undirected")
                  for p in sorted((BASE_DIR / "Graph samples" / kind).glob("*.txt"))]
    if mode == "paired":
        candidates = [(kind, filename) for kind, filename in candidates
                      if Graph.from_file(str(BASE_DIR / "Graph samples" / kind / filename)
                                         ).get_number_of_vertices() <= PAIRED_MAX_VERTICES]
    elif NUMBER_OF_GRAPHS is not None:
        candidates = random.Random(ITEM_SEED).sample(candidates, min(NUMBER_OF_GRAPHS, len(candidates)))
    encodings = ("twinport_compressed", "twinport") if mode == "paired" else ("twinport_compressed",)
    items = [{"graph_type": kind, "graph_file": filename, "question": question, "attempt": attempt, "encoding": encoding}
             for attempt in range(1, NUMBER_OF_PROMPTS_PER_GRAPH + 1)
             for kind, filename in candidates for question in QUESTIONS for encoding in encodings]
    if MAX_PROMPTS_COUNT is None:
        return items
    limit = MAX_PROMPTS_COUNT - MAX_PROMPTS_COUNT % 2 if mode == "paired" else MAX_PROMPTS_COUNT
    return items[:limit]


FIELDS = ["Graph Type", "Graph File", "Question", "Attempt", "Encoding", "Number of Nodes", "Density",
          "Number of Edges", "Execution Time (s)", "Prompt", "Raw Response", "Status",
          "Total Score (100)", "Exact", "Expected Answer", "Parsed Answer", "Score Detail"]


def make_all_combinations():
    """Main prompts first, then the paired ones, each tagged with its mode ("main" or "paired")."""
    return [dict(item, mode=mode) for mode in MODES for item in make_combinations(mode)]


def mode_files(mode):
    return OUTPUT_DIR / f"llm_log_structure_{mode}.csv", OUTPUT_DIR / f"llm_log_structure_{mode}.txt"


def read_replies(csv_file):
    """Finished (ok) rows of a results CSV, keyed by (graph type, graph file, question, attempt, encoding)."""
    if not csv_file.exists():
        return {}
    with csv_file.open(newline="", encoding="utf-8") as f:
        return {(r["Graph Type"], r["Graph File"], r["Question"], r["Attempt"], r["Encoding"]): r
                for r in csv.DictReader(f) if r["Status"] == "ok"}


def run_slm_inference():
    """Asks every main prompt, then every paired prompt, in one run. A paired prompt in the compressed
    encoding is identical to its main prompt, so it reuses main's reply instead of asking again.
    Main and paired rows go to separate CSV files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROGRESS_FILE.exists():
        state = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
        combinations, start = state["combinations"], state["next_idx"]
    else:
        combinations, start = make_all_combinations(), 0
        for mode in MODES:
            if mode_files(mode)[0].exists():
                raise RuntimeError(f"Results already exist at {mode_files(mode)[0]}; move them to start a new run.")
        for mode in MODES:
            with mode_files(mode)[0].open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    main_replies = read_replies(mode_files("main")[0])
    to_send = sum(1 for i in combinations if not (i["mode"] == "paired" and i["encoding"] == "twinport_compressed"))
    print(f"Processing {len(combinations)} prompts ({to_send} sent to the model, the rest reuse main's replies); "
          f"resuming at {start}.", flush=True)
    for index in range(start, len(combinations)):
        item = combinations[index]
        mode, encoding = item["mode"], item["encoding"]
        graph = Graph.from_file(str(BASE_DIR / "Graph samples" / item["graph_type"] / item["graph_file"]))
        prompt = build_prompt(graph, item["question"], encoding)
        started = time.time()
        earlier = main_replies.get((item["graph_type"], item["graph_file"], item["question"],
                                    str(item["attempt"]), encoding)) if mode == "paired" else None
        reused = earlier is not None and earlier["Prompt"] == prompt
        try:
            if reused:
                response, status = earlier["Raw Response"], "ok"
            else:
                response = call_model(prompt)
                if not response:
                    raise ValueError("Empty model response")
                status = "ok"
        except Exception as exc:
            response = f"ERROR: {exc}"
            status = "context_limit" if isinstance(exc, ContextTooLargeError) else "error"
        row = {"Graph Type": item["graph_type"], "Graph File": item["graph_file"],
               "Question": item["question"], "Attempt": item["attempt"], "Encoding": encoding,
               "Number of Nodes": graph.get_number_of_vertices(), "Number of Edges": graph.get_number_of_edges(),
               "Density": "dense" if graph.is_dense() else "sparse",
               "Execution Time (s)": earlier["Execution Time (s)"] if reused else round(time.time() - started, 2),
               "Prompt": prompt, "Raw Response": response, "Status": status}
        with mode_files(mode)[0].open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        if mode == "main" and status == "ok":
            main_replies[(item["graph_type"], item["graph_file"], item["question"],
                          str(item["attempt"]), encoding)] = row
        PROGRESS_FILE.write_text(json.dumps({"combinations": combinations, "next_idx": index + 1}, indent=2), encoding="utf-8")
        print(f"[{index + 1}/{len(combinations)}] {mode} {item['graph_type']}/{item['graph_file']} {item['question']} "
              f"{encoding}: {status}" + (" (reused from main)" if reused else ""), flush=True)
    PROGRESS_FILE.unlink(missing_ok=True)


def run_graph_structure_judge():
    with LLM_CSV_LOG_FILE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = {q: [] for q in QUESTIONS}
    lines = []
    for row in rows:
        if row["Status"] != "ok":
            continue
        graph = Graph.from_file(str(BASE_DIR / "Graph samples" / row["Graph Type"] / row["Graph File"]))
        result = score_response(row["Raw Response"], graph, row["Question"])
        row.update({"Total Score (100)": result["score"], "Exact": result["exact"],
                    "Expected Answer": json.dumps(result["expected"]), "Parsed Answer": json.dumps(result["parsed"]),
                    "Score Detail": json.dumps(result["detail"])})
        summary[row["Question"]].append(result)
        lines.append(f"{row['Graph Type']}/{row['Graph File']} {row['Question']}: {result['score']}/100 exact={result['exact']}")
    with LLM_CSV_LOG_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for question, results in summary.items():
        if results:
            lines.append(f"{question}: {len(results)} judged, mean {sum(r['score'] for r in results)/len(results):.2f}, exact {sum(r['exact'] for r in results)}/{len(results)}")
    lines.append(f"Inference errors: {sum(row['Status'] != 'ok' for row in rows)}")
    pairs = {}
    for row in rows:
        key = (row["Graph Type"], row["Graph File"], row["Question"], row["Attempt"])
        pairs.setdefault(key, {})[row["Encoding"]] = row
    paired = [p for p in pairs.values() if set(p) == {"twinport", "twinport_compressed"}]
    if paired:
        lines.append("PAIRED COMPARISON (only pairs with two successful calls; errors listed separately)")
        for question in QUESTIONS:
            group = [p for p in paired if p["twinport"]["Question"] == question]
            complete = [p for p in group if all(r["Status"] == "ok" for r in p.values())]
            lines.append(f"{question}: complete={len(complete)}/{len(group)}; incomplete={len(group)-len(complete)}")
            if complete:
                for enc in ("twinport_compressed", "twinport"):
                    vals = [p[enc] for p in complete]
                    lines.append(f"  {enc}: mean={sum(float(r['Total Score (100)']) for r in vals)/len(vals):.2f}; exact={sum(str(r['Exact']).lower() == 'true' for r in vals)}/{len(vals)}")
                delta = sum(float(p['twinport']['Total Score (100)']) - float(p['twinport_compressed']['Total Score (100)']) for p in complete) / len(complete)
                lines.append(f"  mean paired difference (full minus compressed): {delta:.2f}")
        for key, pair in pairs.items():
            if len(pair) != 2 or any(r["Status"] != "ok" for r in pair.values()):
                lines.append(f"Incomplete pair {key}: " + ", ".join(f"{enc}={r['Status']}" for enc, r in pair.items()))
    for status in sorted({r['Status'] for r in rows if r['Status'] != 'ok'}):
        lines.append(f"{status}: {sum(r['Status'] == status for r in rows)}")
    groups = {}
    for row in rows:
        n = int(row["Number of Nodes"])
        size = "small" if n < 20 else "medium" if n <= 50 else "large"
        key = (row["Graph Type"], size, row["Density"], row["Question"], row["Encoding"])
        groups.setdefault(key, []).append(row)
    lines.append("BREAKDOWN BY DIRECTION, SIZE, DENSITY, QUESTION AND ENCODING")
    for key, group in sorted(groups.items()):
        ok = [r for r in group if r["Status"] == "ok"]
        mean = f"{sum(float(r['Total Score (100)']) for r in ok)/len(ok):.2f}" if ok else "N/A"
        lines.append(f"{key}: attempted={len(group)}, completed={len(ok)}, context_limit={sum(r['Status'] == 'context_limit' for r in group)}, other_errors={sum(r['Status'] == 'error' for r in group)}, mean={mean}")
    LLM_LOG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-4:]))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run_slm_inference()
    for mode in MODES:          # scored separately: main and paired each get their own CSV and summary
        LLM_CSV_LOG_FILE, LLM_LOG_FILE = mode_files(mode)
        run_graph_structure_judge()
