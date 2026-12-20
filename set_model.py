DESIRED_MODEL = "qwen"                 # "qwen", "mistral" or "gemma"
DESIRED_MAX_PROMPTS_COUNT = None   # None (all prompts), any whole number (e.g. 20), or "keep" (leave each file as it is)

# Writes the two values above into every task script.
# Edit them, then run:   python set_model.py
#
# Files changed: the 18 CSP task scripts (CSP/sudoku, CSP/graph_coloring, CSP/n_queens)
# and Graph/problem_scenario.py, Graph/structure.py.
# Only the value after  LM_STUDIO_MODEL =  and  MAX_PROMPTS_COUNT =  changes;
# the comments on those lines stay as they are.
#
# Tip: the structure tasks and n_queens_attack_counting ask 3, 4 or 6 question types,
# so a multiple of 12 (12, 24, 36, ...) keeps their question types equally represented.

import os
import re

# The names LM Studio uses for these models (what `lms load <name>` accepts and what the scripts send to the API).
# They also name the result folders (CSP/<name>/ and Graph/<name>/), so results of the old names stay in their old
# folders. Check the names on your machine with:   lms ls
MODELS = {
    "qwen": "qwen3-4b-instruct-2507",
    "mistral": "ministral-3-3b-instruct-2512",
    "gemma": "gemma-3-4b-it",
}

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = [
    "CSP/sudoku/sudoku_domain_reduction.py",
    "CSP/sudoku/sudoku_constraint_violation.py",
    "CSP/sudoku/sudoku_heuristics.py",
    "CSP/sudoku/sudoku_dead_end.py",
    "CSP/sudoku/sudoku_structure.py",
    "CSP/sudoku/sudoku_domain_restoration.py",
    "CSP/graph_coloring/graph_coloring_violation.py",
    "CSP/graph_coloring/graph_coloring_domain_reduction.py",
    "CSP/graph_coloring/graph_coloring_heuristics.py",
    "CSP/graph_coloring/graph_coloring_dead_end.py",
    "CSP/graph_coloring/graph_coloring_structure.py",
    "CSP/graph_coloring/graph_coloring_domain_restoration.py",
    "CSP/n_queens/n_queens_domain_reduction.py",
    "CSP/n_queens/n_queens_constraint_violation.py",
    "CSP/n_queens/n_queens_attack_counting.py",
    "CSP/n_queens/n_queens_dead_end.py",
    "CSP/n_queens/n_queens_heuristics.py",
    "CSP/n_queens/n_queens_domain_restoration.py",
    "Graph/problem_scenario.py",
    "Graph/structure.py",
]

MODEL_LINE = re.compile(r'^(LM_STUDIO_MODEL\s*=\s*)(["\'])(.*?)\2', re.MULTILINE)
# name = value   [spaces  # comment]   (the value is everything before the comment)
COUNT_LINE = re.compile(r'^(MAX_PROMPTS_COUNT[ \t]*=[ \t]*)([^#\r\n]*?)([ \t]*)(#[^\r\n]*)?(?=\r?$)',
                        re.MULTILINE)

if DESIRED_MODEL not in MODELS:
    raise SystemExit(f'DESIRED_MODEL must be one of {list(MODELS)}, not "{DESIRED_MODEL}"')
keep_count = DESIRED_MAX_PROMPTS_COUNT == "keep"
if not keep_count and not (DESIRED_MAX_PROMPTS_COUNT is None
                           or (type(DESIRED_MAX_PROMPTS_COUNT) is int and DESIRED_MAX_PROMPTS_COUNT > 0)):
    raise SystemExit(f'DESIRED_MAX_PROMPTS_COUNT must be None, a whole number above 0, or "keep", '
                     f'not {DESIRED_MAX_PROMPTS_COUNT!r}')
model = MODELS[DESIRED_MODEL]
count = repr(DESIRED_MAX_PROMPTS_COUNT)


def warn_if_not_installed():
    """Only a warning (the scripts are still written): is the chosen name one of LM Studio's model keys?"""
    import json
    import subprocess
    try:
        out = subprocess.run(["lms", "ls", "--json"], capture_output=True, text=True, timeout=30, shell=(os.name == "nt"))
        keys = {m.get("modelKey") for m in json.loads(out.stdout) if m.get("type") == "llm"}
    except Exception:
        return                                     # lms not installed / not on PATH: nothing to compare with
    if model not in keys:
        print(f"WARNING: '{model}' is not in the output of  lms ls  (LLMs found: {', '.join(sorted(k for k in keys if k))}).\n"
              f"         LM Studio will not find this model. Fix MODELS at the top of set_model.py.\n")


warn_if_not_installed()


def set_count(m):
    """New value, padded so a trailing comment stays in its column."""
    prefix, old, gap, comment = m.group(1), m.group(2), m.group(3), m.group(4)
    if not comment:
        return prefix + count
    width = len(old) + len(gap)
    return prefix + count + " " * max(2 if len(gap) >= 2 else 1, width - len(count)) + comment


for rel in FILES:
    path = os.path.join(HERE, *rel.split("/"))
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    models, counts = MODEL_LINE.findall(text), COUNT_LINE.findall(text)
    if len(models) != 1 or (not keep_count and len(counts) != 1):
        print(f"SKIPPED  {rel}  (found {len(models)} LM_STUDIO_MODEL and {len(counts)} "
              f"MAX_PROMPTS_COUNT lines, expected 1 of each)")
        continue
    old_model = models[0][2]
    text = MODEL_LINE.sub(lambda m: m.group(1) + m.group(2) + model + m.group(2), text, count=1)
    changes = [f"model {old_model} -> {model}" if old_model != model else f"model {model}"]
    if not keep_count:
        old_count = counts[0][1].strip()
        text = COUNT_LINE.sub(set_count, text, count=1)
        changes.append(f"max prompts {old_count} -> {count}" if old_count != count else f"max prompts {count}")
    with open(path, encoding="utf-8", newline="") as f:
        unchanged = f.read() == text
    if not unchanged:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    print(f"{rel:<55} {' | '.join(changes)}")

print(f"\nAll task scripts now use: {model}"
      + ("" if keep_count else f", MAX_PROMPTS_COUNT = {count}"))
