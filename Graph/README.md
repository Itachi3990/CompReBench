# Graph benchmark

How well do small language models (SLMs) and large language models (LLMs) understand graphs? Every graph is
shown to the model as text (the **twinport** encoding) and the model's answer is checked by code.
All graphs have at most 40 vertices in the runs described here.

## What is tested

| Test | Script | Question to the model |
|---|---|---|
| Structure | `structure.py` | For each graph: does it have a cycle or self-loop, give the adjacency matrix, give every vertex's in/out degree. |
| Algorithm choice | `problem_scenario.py` | For 92 short real-world scenarios: which graph algorithm solves it? |
| Path cost | `path_cost.py` | Given a path: is it valid, which edge is missing, what does it cost? (20 + 30 + 50 points) |
| Topological order | `topological_order.py` | Given a proposed order of a DAG: is it valid, which edge breaks it? (40 + 60 points) |
| One-step execution | `one_step.py` | Given the state of BFS, Dijkstra, Prim or Kahn halfway through: do exactly one step. |

`structure.py` sends two prompt sets in one run, each saved to its own files:
**main** (every graph, compressed twinport encoding) and **paired** (graphs with at most 40 vertices, compressed
**and** full encoding, to compare the two encodings). Identical prompts in both sets are sent once.

## Files

| File | What it does |
|---|---|
| `graph.py` | The `Graph` class: reading sample files, twinport encodings, adjacency matrix, degrees, scoring helpers, and graph properties (connected, acyclic, negative weights, density, dense/sparse). |
| `structure.py` | The structure test for **SLMs** served through an OpenAI-compatible local server (LM Studio / llama.cpp). Also holds the prompts and the scoring that `claude.py` and `gpt.py` reuse. |
| `problem_scenario.py` | The algorithm-choice test for SLMs, plus its scoring. A choice is correct if it is any accepted algorithm for the scenario, including well-known ones that are not in the list shown to the model (Ford-Fulkerson, Prim, Kosaraju ...) and the plain name of the right problem ("Topological sort", "Max flow"); with several `ALGORITHM NAME` lines the last one counts. Wrong algorithms (Dijkstra for TSP, Kruskal for matching) are never accepted. `rescore(csv, txt)` scores a finished run again without model calls. |
| `path_cost.py`, `topological_order.py`, `one_step.py` | The three new tests for **SLMs** (`python Graph/<file>.py`): prompts, answer format and scoring of each. |
| `task_runner.py` | Shared by those three: loads the instances, builds the prompts, runs an SLM (resumable), reads the answers, writes the CSV/txt. |
| `algorithms.py` | Reference solvers (path check, topological order, BFS, Dijkstra, Prim, Kahn) that produce the correct answers. |
| `make_task_instances.py` | Builds `Instances/` from the graphs (seeded). |
| `run_sample.py` | Runs a fair, seeded random sample (default 100 prompts: path cost 30%, topological order 20%, one-step 50%) on one SLM. `claude.py --sample 100` and `gpt.py --sample 100` send the same prompts. |
| `compare_runs.py` | Puts all models side by side: reads every `llm_log_<test>.csv` of the new tests and writes `comparison.md` (one table per comparison, one column per model). |
| `test_tasks.py` | Checks the solvers against independent methods, the examples written in the prompts, the scoring and the plumbing (`python Graph/test_tasks.py`). |
| `claude.py` | Runs the tests on Claude (`--model haiku` or `--model sonnet`) through the Claude Code CLI, one memoryless call per prompt, no tools. Resumes where it stopped. `--parts` picks the tests. |
| `gpt.py` | The same for OpenAI models (luna, terra) through the Codex CLI. |
| `kaggle_scenario.py` | Self-contained Kaggle notebook cell (not committed: `kaggle*` is git-ignored): clones the repo, builds llama.cpp, downloads gemma, mistral or qwen and runs `run_sample.py` (100 sampled prompts of the new tests) on it. The new Graph files must be pushed first. |
| `make_task_graphs.py` | Builds `Task graphs/` from `Graph samples/` (see below). |
| `Twinport encoding.txt`, `Twinport encoding compressed.txt` | Description of the two encodings. |

## Folders

| Folder | Content |
|---|---|
| `Graph samples/` | The base dataset: `directed/` and `undirected/`, each `graph_01.txt` ... `graph_61.txt`, **sorted by number of vertices** (`graph_01` has the fewest). `graph_template.md` shows the file format. |
| `Task graphs/` | Graphs derived from the samples for tasks that need special properties, plus `manifest.json` (source, changes, size, density, dense/sparse label of every file). |
| `Instances/` | The saved questions of the three new tests (`path_cost.json`, `topological_order.json`, `one_step.json`): graph file, the path / order / algorithm state shown to the model, and the correct answer. Every model gets exactly these. |
| `Problems/` | The 92 scenario texts for the algorithm-choice test, one folder per algorithm; files named `*_distractor` are scenarios that look like that algorithm but are not. |
| `Runs/<model>-<effort>/` | Results of `claude.py` / `gpt.py`: `responses.jsonl` (every call: reply, tokens, cost, time) and the `llm_log_*.csv/.txt` files with the scores. Not committed to git. |
| `<model name>/` e.g. `qwen3-4b-instruct-2507/` | Results for one SLM: `llm_log_structure_main.*`, `llm_log_structure_paired.*`, `llm_log_problem_choices.*`, and for the new tests `llm_log_path_cost.*`, `llm_log_topological_order.*`, `llm_log_one_step.*` plus `responses_<test>.jsonl` (every reply, used for resuming). |

## Graph sample files

```
DIRECTED            (or UNDIRECTED)
4 6                 number of vertices, number of edges
A B 2               one edge per line: source target weight
...
V7                  a vertex alone on a line is isolated
```

Weights may be negative or decimal. Many samples contain self-loops.

## Task graphs

Some tasks cannot run on every sample (only 9 of the 39 directed samples with at most 40 vertices are acyclic;
28 of 39 in each folder have negative weights). `python Graph/make_task_graphs.py` rebuilds these folders
deterministically (seed 42); `Graph samples/` is never modified.

| Folder | Guarantee | Made by | For |
|---|---|---|---|
| `Task graphs/dag/` | Directed, acyclic, no self-loops | Remove self-loops, then point every edge forward in a hidden random vertex order (opposite edges between the same two vertices merge). | Topological order |
| `Task graphs/clean/directed/`, `clean/undirected/` | Non-negative weights, no self-loops, connected (directed: ignoring directions) | Absolute weights, remove self-loops, keep the largest connected piece. | Dijkstra, spanning tree, s-t cut |

Dense / sparse: a graph is **dense** if it has at least half of the possible edges. For `dag/` the possible edges
are counted as n(n-1)/2 (`Graph.is_dense_dag`), because a DAG can never have more than that; everywhere else
it is `Graph.is_dense`. Counts at most 40 vertices: `dag` 21 dense / 18 sparse, `clean/directed` 12 / 27,
`clean/undirected` 15 / 24.

## The new tests

All use graphs with at most 40 vertices (dense and sparse), the compressed twinport encoding, and the same
prompt layout as `structure.py`. Every question gives an exact answer format with an example and a score out of 100.
Per-test details (rules, tie-breaks, scoring) are in the docstring at the top of each file.

Answers are read leniently, so the score reflects graph reasoning and not formatting: labels in any case, `:` or `=`,
bold / bullets / numbering / code fences / JSON-style quotes, prose around the answer, a value on the next line,
lists with or without brackets, edges as `B->D`, `B-D`, `(B, D)` or `between B and D`, `yes`/`valid` for True,
unicode minus, thousands commas. Vertex names are matched against the graph's own vertex list. Only a missing label
or an unreadable value counts as unparsed (CSV column `Unreadable Lines`). `python Graph/test_tasks.py` checks ~20 formats.
BFS queue credit: 50 points for the right members (a missing or an extra vertex both cost), 20 more only for the exact order.

| Test | Graphs | Instances | Answer lines |
|---|---|---|---|
| `path_cost.py` | `Graph samples/` (all, with self-loops, negative and decimal weights) | 386: per graph and length class (short 3-5 edges, medium 6-9, long 10-20) one valid and one invalid path of the same length (missing edge, edge used backwards, two missing edges; the first defect early / middle / late in the path) | `IS_VALID_PATH`, `MISSING_EDGE: between A and B` or `None`, `PATH_COST` |
| `topological_order.py` | `Task graphs/dag/` | 144: per graph 2 valid orders and 2 invalid (swapped endpoints, vertex moved to front/back) | `IS_VALID_ORDER`, `VIOLATED_EDGE: U->V` or `None` |
| `one_step.py` BFS | `Graph samples/` | 231 | `DEQUEUED`, `NEXT_QUEUE` |
| `one_step.py` Dijkstra | `Task graphs/clean/` | 230 | `NEXT_NODE`, `UPDATED_DISTANCES` |
| `one_step.py` Prim | `Task graphs/clean/undirected/` | 117 | `NEXT_EDGE`, `EDGE_WEIGHT` |
| `one_step.py` Kahn | `Task graphs/dag/` | 117 | `NEXT_VERTEX`, `NEWLY_READY` |

One-step states are taken early, in the middle and late in a run, and states where a tie-break decides the
answer are included on purpose (the rule is written in the prompt). Total: 1,225 prompts per model and encoding.

### Comparisons (what each summary compares)

Every prompt is tagged, and each test's `llm_log_<test>.txt` shows the mean score per group, cross-tables, and
a list of the biggest gaps. `Size` is small (n < 20) or medium (20 to 40 vertices); `Density` is dense or sparse.

| Test | Compared in the summary |
|---|---|
| all | size x density (small-dense, small-sparse, medium-dense, medium-sparse), directed vs undirected, integer vs decimal weights |
| `path_cost` | short vs medium vs long paths (also by size, density and valid/invalid), valid vs invalid, where the first missing edge is (early / middle / late), kind of defect (missing edge, wrong direction, two missing edges), path with a negative edge or not |
| `topological_order` | valid vs invalid orders, number of violated edges (1 / 2-3 / 4+), distance between the ends of a violated edge (adjacent / near / far), shallow vs medium vs deep DAGs (longest chain) |
| `one_step` BFS | early / middle / late in the run, queue length, how many vertices are added, trap: self-loop or already-visited neighbours |
| `one_step` Dijkstra | progress, number of candidate vertices, number of distances that change, ties, trap: visited neighbours to skip, neighbours that do not improve |
| `one_step` Prim | progress, number of candidate edges, ties, trap: a lighter edge outside the tree (Kruskal's choice) or inside it (would close a cycle) |
| `one_step` Kahn | progress, number of ready vertices, number of newly ready vertices, ties, trap: the first label not yet removed is not ready |

`python Graph/compare_runs.py` repeats these tables with one column per model, SLMs and LLMs together.

To rebuild everything from scratch: `make_task_graphs.py`, then `make_task_instances.py`, then `test_tasks.py`.

## Running

```
python Graph/structure.py                       # one SLM, both prompt sets, needs the model server running
python Graph/problem_scenario.py                # one SLM, algorithm choice
python Graph/path_cost.py [--limit N]           # one SLM, path validity / missing edge / cost
python Graph/topological_order.py [--limit N]   # one SLM, topological order check
python Graph/one_step.py [--limit N]            # one SLM, one step of BFS / Dijkstra / Prim / Kahn
python Graph/claude.py --model haiku            # or sonnet; add --effort low|medium|high
python Graph/claude.py --model haiku --parts path_cost,topological_order,one_step   # the new tests
python Graph/gpt.py                             # luna or terra, see MODEL_CHOICE at the top of the file; same --parts
python Graph/run_sample.py --model qwen3-4b-instruct-2507   # fair sample of 100 prompts on one SLM
python Graph/claude.py --model haiku --sample 100        # the same 100 prompts on an LLM (also gpt.py)
python Graph/make_task_graphs.py                # rebuild Task graphs/
python Graph/make_task_instances.py             # rebuild Instances/
python Graph/compare_runs.py                    # all models side by side -> comparison.md
```

The SLM tests share the model settings of `structure.py` (`set_model.py` changes them for all of them).
`claude.py` / `gpt.py` send only `structure` and `scenario` unless you pass `--parts` (a comma-separated list of
`structure, scenario, path_cost, topological_order, one_step`, or `all`).

Settings (model, workers, how many prompts) are the constants at the top of each script. Stop a run with
Ctrl+C and start it again: finished prompts are kept and skipped. The default total is 926 prompts (366 structure
main, 468 structure paired, 92 scenarios); 234 paired prompts are identical to main prompts, so 692 calls are sent.
An SLM run of the new tests stops after 5 failed calls in a row (server down?) and keeps what it has.
