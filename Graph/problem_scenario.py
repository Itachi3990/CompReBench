"""Select one algorithm for each scenario and grade the selection deterministically."""
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USE_SLM = True
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_STUDIO_MODEL = "qwen/qwen3-4b-2507"
SLM_TEMPERATURE = 0.3
LLM = "gemini-3.8-flash-high"
MAX_PROMPTS_COUNT = None
PROBLEMS_FROM_EACH_CATEGORY = None
NUMBER_OF_PROMPTS_PER_PROBLEM_SCENARIO = 3
PROBLEM_TYPE_FILTER = "all"  # all, standard, distractor
SEED = 42

BASE_DIR = Path(__file__).resolve().parent
PROBLEMS_BASE = BASE_DIR / "Problems"
OUTPUT_DIR = BASE_DIR / (LM_STUDIO_MODEL if USE_SLM else LLM)
CSV_FILE = OUTPUT_DIR / "llm_log_problem_choices.csv"
LOG_FILE = OUTPUT_DIR / "llm_log_problem_choices.txt"
PROGRESS_FILE = OUTPUT_DIR / "progress_problem_choices.json"

# Graph methods and seven additional choices. The order is the same for
# all scenarios, so the correct answer's position does not reveal its category.
ALGORITHM_CHOICES = [
    "Floyd-Warshall algorithm",
    "Breadth-first search",
    "Hopcroft-Karp algorithm",
    "Depth-first search",
    "Kruskal's algorithm",
    "Dinic's algorithm",
    "Edmonds-Karp algorithm",
    "Tarjan's strongly connected components algorithm",
    "Bellman-Ford algorithm",
    "Dijkstra's algorithm",
    "Kahn's algorithm",
    "Held-Karp algorithm",
    "Quicksort",
    "Merge sort",
    "Binary search",
    "Euclidean algorithm",
    "Fast Fourier transform",
    "K-means clustering",
    "Newton's method",
]

# These keys describe direct applications and standard reductions. Edmonds-Karp
# and Dinic solve source-sink minimum cuts through the residual network and can
# solve bipartite matching through a unit-capacity flow reduction. Floyd-Warshall
# also computes a single pair's shortest distance. Scenario-specific exceptions
# can be added by (category, filename) to SCENARIO_ANSWERS.
ACCEPTED_BY_CATEGORY = {
    "All_Pairs_Shortest_Path": {"Floyd-Warshall algorithm"},
    "BFS_DFS": {"Breadth-first search", "Depth-first search"},
    "Bipartite_Matching": {"Hopcroft-Karp algorithm", "Dinic's algorithm", "Edmonds-Karp algorithm"},
    "Cycle_Check": {"Depth-first search", "Kahn's algorithm"},
    "MST": {"Kruskal's algorithm"},
    "Max_Flow": {"Dinic's algorithm", "Edmonds-Karp algorithm"},
    "Minimum_Cut": {"Dinic's algorithm", "Edmonds-Karp algorithm"},
    "SCC": {"Tarjan's strongly connected components algorithm"},
    "Shortest_Path": {"Bellman-Ford algorithm", "Floyd-Warshall algorithm", "Dijkstra's algorithm"},
    "Shortest_Path_Negative_Weights": {"Bellman-Ford algorithm", "Floyd-Warshall algorithm"},
    "Topological_Sort": {"Kahn's algorithm", "Depth-first search"},
    "TSP": {"Held-Karp algorithm"},
}
SCENARIO_ANSWERS = {}

PROBLEM_PROMPT = """DO NOT USE THE INTERNET.
Read the scenario and select exactly one algorithm from the list below that can
solve its main objective. Do not solve the scenario. Give an explanation in one or two brief sentences.

ALGORITHM CHOICES:
{choices}

Use exactly these two labelled lines below. Copy the selected algorithm name exactly
as it appears in the list. Do not give a problem category or multiple choices.
ALGORITHM NAME: <one algorithm from the list>
EXPLANATION OF ALGORITHM CHOICE: <one or two brief sentences>

SCENARIO:
{problem_description}
"""


def call_model(prompt):
    if USE_SLM:
        import requests
        response = requests.post(LM_STUDIO_URL, json={
            "model": LM_STUDIO_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": SLM_TEMPERATURE,
            "seed": random.randint(1, 10000000),
        }, timeout=600)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    result = subprocess.run(["agy", "--model", LLM, "-p", prompt],
                            capture_output=True, text=True, timeout=600, check=True)
    return result.stdout.strip()


def make_combinations():
    if PROBLEM_TYPE_FILTER not in ("all", "standard", "distractor"):
        raise ValueError("Unknown PROBLEM_TYPE_FILTER")
    rng = random.Random(SEED)
    selected = []
    categories = sorted(p for p in PROBLEMS_BASE.iterdir() if p.is_dir())
    if {p.name for p in categories} != set(ACCEPTED_BY_CATEGORY):
        raise ValueError("Scenario categories and answer key do not match")
    for category in categories:
        files = sorted(category.glob("*.txt"))
        if PROBLEM_TYPE_FILTER != "all":
            want_distractor = PROBLEM_TYPE_FILTER == "distractor"
            files = [p for p in files if p.stem.endswith("_distractor") == want_distractor]
        if PROBLEMS_FROM_EACH_CATEGORY is not None:
            files = rng.sample(files, min(PROBLEMS_FROM_EACH_CATEGORY, len(files)))
        selected.extend((category.name, p.name) for p in files)
    combinations = [{"category": category, "file": filename, "attempt": attempt}
                    for attempt in range(1, NUMBER_OF_PROMPTS_PER_PROBLEM_SCENARIO + 1)
                    for category, filename in selected]
    return combinations if MAX_PROMPTS_COUNT is None else combinations[:MAX_PROMPTS_COUNT]


def normalize_algorithm(text):
    """Normalize typography and optional wording without matching partial names."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"['’]s\b", "", text)
    text = re.sub(r"\b(?:the|algorithm)\b", " ", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


ALGORITHM_ALIASES = {
    "bfs": "Breadth-first search",
    "breadth first": "Breadth-first search",
    "dfs": "Depth-first search",
    "depth first": "Depth-first search",
    "tarjan": "Tarjan's strongly connected components algorithm",
    "tarjan scc": "Tarjan's strongly connected components algorithm",
    "tarjan strongly connected components": "Tarjan's strongly connected components algorithm",
    "fft": "Fast Fourier transform",
}
for _algorithm in ALGORITHM_CHOICES:
    ALGORITHM_ALIASES[normalize_algorithm(_algorithm)] = _algorithm


def score_response(response, category, filename):
    """Accept recognizable variants of one listed choice; log the explanation."""
    accepted = SCENARIO_ANSWERS.get((category, filename), ACCEPTED_BY_CATEGORY[category])
    algorithm_lines = re.findall(r"(?im)^[ \t]*(?:[-*][ \t]+)?\*{0,2}ALGORITHM[ _]+NAME\*{0,2}[ \t]*:[ \t]*\*{0,2}(.*?)[ \t]*$", response)
    explanation_lines = re.findall(r"(?im)^[ \t]*(?:[-*][ \t]+)?\*{0,2}EXPLANATION OF ALGORITHM CHOICE\*{0,2}[ \t]*:[ \t]*\*{0,2}(.*?)[ \t]*$", response)
    choice = algorithm_lines[0] if len(algorithm_lines) == 1 else ""
    explanation = explanation_lines[0] if len(explanation_lines) == 1 else ""
    canonical = ALGORITHM_ALIASES.get(normalize_algorithm(choice))
    listed = canonical is not None
    return {
        "choice": choice,
        "explanation": explanation,
        "listed": listed,
        "correct": listed and canonical in accepted,
        "accepted": sorted(accepted),
    }


FIELDS = ["Problem Category", "Problem Name", "Is Distractor", "Attempt", "Status",
          "Execution Time (s)", "Prompt", "Raw Response", "Algorithm Choice",
          "Explanation", "Choice Listed", "Correct", "Accepted Answers", "Error"]


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROGRESS_FILE.exists():
        state = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
        combinations, start = state["combinations"], state["next_idx"]
    else:
        combinations, start = make_combinations(), 0
        if CSV_FILE.exists():
            raise RuntimeError(f"Results already exist at {CSV_FILE}. Move them before starting a new run.")
        with CSV_FILE.open("w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    for index in range(start, len(combinations)):
        item = combinations[index]
        scenario = (PROBLEMS_BASE / item["category"] / item["file"]).read_text(encoding="utf-8")
        prompt = PROBLEM_PROMPT.format(choices="\n".join(f"- {name}" for name in ALGORITHM_CHOICES),
                                       problem_description=scenario)
        started = time.time()
        try:
            response = call_model(prompt)
            if not response:
                raise ValueError("Empty model response")
            result = score_response(response, item["category"], item["file"])
            status, error = "ok", ""
        except Exception as exc:
            response, result, status, error = "", {}, "error", str(exc)
        row = {"Problem Category": item["category"], "Problem Name": item["file"],
               "Is Distractor": item["file"].endswith("_distractor.txt"), "Attempt": item["attempt"],
               "Status": status, "Execution Time (s)": round(time.time() - started, 2),
               "Prompt": prompt, "Raw Response": response, "Algorithm Choice": result.get("choice", ""),
               "Explanation": result.get("explanation", ""), "Choice Listed": result.get("listed", ""),
               "Correct": result.get("correct", ""), "Accepted Answers": json.dumps(result.get("accepted", [])),
               "Error": error}
        with CSV_FILE.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        PROGRESS_FILE.write_text(json.dumps({"combinations": combinations, "next_idx": index + 1}, indent=2),
                                 encoding="utf-8")
        print(f"[{index + 1}/{len(combinations)}] {item['category']}/{item['file']} {status}", flush=True)
    PROGRESS_FILE.unlink(missing_ok=True)
    summarize()


def summarize():
    with CSV_FILE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    lines = ["Deterministic algorithm selection results"]
    for category in sorted(ACCEPTED_BY_CATEGORY):
        group = [r for r in rows if r["Problem Category"] == category]
        completed = [r for r in group if r["Status"] == "ok"]
        correct = sum(r["Correct"] == "True" for r in completed)
        lines.append(f"{category}: {correct}/{len(completed)} correct; {len(group)-len(completed)} inference errors")
    completed = [r for r in rows if r["Status"] == "ok"]
    lines.append(f"Overall: {sum(r['Correct'] == 'True' for r in completed)}/{len(completed)} correct; "
                 f"{len(rows)-len(completed)} inference errors")
    lines.append("Explanations are recorded but not scored.")
    LOG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
