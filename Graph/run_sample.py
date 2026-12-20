"""Runs a FAIR RANDOM SAMPLE of the new tests (path cost, topological order, one-step execution) on ONE SLM.

    python Graph/run_sample.py --model qwen3-4b-instruct-2507                    # 100 prompts, seed 42
    python Graph/run_sample.py --model gemma-3-4b-it --count 100 --seed 42

The sample is the same one that `claude.py --sample 100` and `gpt.py --sample 100` send (same --count and --seed
give the same prompts), so SLM and LLM results can be compared prompt for prompt. It is "fair" because
task_runner.fair_sample() gives path cost 30%, topological order 20%, one-step 50% and draws round-robin from the
groups of each task (path length class x valid/invalid x size, valid/invalid x density x size, algorithm x density
x size), instead of letting the most common kind of prompt dominate.

The model server is the OpenAI-compatible one of structure.py (LM Studio or llama-server). --model, --url and
--temperature override structure.py's settings for this run only; nothing in any file is edited.

Results (default folder  Graph/<model>/sample-<count>-seed<seed>/ ):
    sample_ids.json                the prompts that were selected
    llm_log_<test>.csv / .txt      every reply with its score and the comparison tables, per test
    responses_<test>.jsonl         the raw replies (a rerun skips the answered prompts and retries the failed ones)
    summary_sample.txt             one table over the whole sample
Exit code 2 = some prompts still have no usable reply (for example the server stopped): run it again.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import structure as st
import task_runner as tr

csv.field_size_limit(2**31 - 1)
BASE_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=st.LM_STUDIO_MODEL, help="model name the server knows (default: structure.py's)")
    parser.add_argument("--url", default=st.LM_STUDIO_URL, help="chat completions URL (default: structure.py's)")
    parser.add_argument("--temperature", type=float, default=st.SLM_TEMPERATURE)
    parser.add_argument("--count", type=int, default=100, help="prompts in the sample (default 100)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="results folder (default Graph/<model>/sample-<count>-seed<seed>)")
    return parser.parse_args()


def write_summary(out_dir, sample):
    lines = [f"Sample of {len(sample)} prompts on {st.LM_STUDIO_MODEL}", ""]
    total_rows, total_score, failed = 0, 0.0, 0
    for name in tr.TASK_NAMES:
        path = out_dir / f"llm_log_{name}.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ok = [r for r in rows if r["Status"] == "ok"]
        mean = sum(float(r["Score"]) for r in ok) / len(ok) if ok else 0.0
        lines.append(f"{name:<20} {len(rows):>3} answered, {len(ok):>3} scored, mean {mean:5.1f} / 100, "
                     f"{len(rows) - len(ok)} failed (error or context limit)")
        total_rows, total_score, failed = total_rows + len(ok), total_score + mean * len(ok), failed + len(rows) - len(ok)
    if total_rows:
        lines.append(f"{'ALL':<20} {total_rows + failed:>3} answered, {total_rows:>3} scored, mean {total_score / total_rows:5.1f} / 100, {failed} failed")
    (out_dir / "summary_sample.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def main():
    args = parse_args()
    st.LM_STUDIO_MODEL, st.LM_STUDIO_URL, st.SLM_TEMPERATURE = args.model, args.url, args.temperature
    out_dir = Path(args.out) if args.out else BASE_DIR / args.model / f"sample-{args.count}-seed{args.seed}"
    everything = [item for name in tr.TASK_NAMES for item in tr.task_items(name)]
    sample = tr.fair_sample(everything, args.count, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample_ids.json").write_text(json.dumps([i["id"] for i in sample], indent=1), encoding="utf-8")
    print(f"{len(sample)} prompts sampled from {len(everything)} (seed {args.seed}); model {args.model}; results in {out_dir}")
    for name in tr.TASK_NAMES:
        ids = {i["id"] for i in sample if i["part"] == name}
        if ids:
            tr.run_slm(name, only_ids=ids, out_dir=out_dir)
    write_summary(out_dir, sample)
    open_prompts = 0                                  # failed for a reason a rerun may fix (not a context limit)
    for name in tr.TASK_NAMES:
        saved = tr.load_jsonl(out_dir / f"responses_{name}.jsonl")
        open_prompts += sum(1 for i in sample if i["part"] == name
                            and saved.get(i["id"], {}).get("status") not in ("ok", "context_limit"))
    if open_prompts:
        print(f"\n{open_prompts} prompts have no usable reply yet (server problem?). Run again to retry them.")
        sys.exit(2)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
