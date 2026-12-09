"""Shared parsing and scoring for the three DOMAIN RESTORATION tasks
(sudoku_domain_restoration.py, graph_coloring_domain_restoration.py,
n_queens_domain_restoration.py).

The task is the reverse of domain reduction, the step a backtracking search
takes when it UNDOES an assignment: one variable is cleared (a digit removed,
a vertex uncolored, a queen taken off) and the values that assignment had
removed from other domains may come back. A value comes back to a variable only
if no OTHER assigned variable still rules it out.

The model answers three labels:
    OLD_DOMAINS     {variable: [values]} for every variable in scope, before the removal
    NEW_DOMAINS     the same variables after the removal
    CLEARED_DOMAIN  [values] of the cleared variable after the removal

"Scope" = the unassigned variables that share a constraint with the cleared one
(Sudoku: its empty peers; graph coloring: its uncolored neighbors; N-Queens: every
empty row, because a queen's column runs through every row). Only these can change.

SCORING (100 points, deterministic; format is reported but never scored)
    15  scope         F1 between the variables listed (either object) and the true scope
    25  old domains   share of scope variables whose OLD domain is exactly right
    25  new domains   share of scope variables whose NEW domain is exactly right
    15  cleared       the cleared variable's new domain is exactly right
    20  restored      F1 over (variable, value) pairs that come back (NEW minus OLD),
                      the heart of undoing an assignment
"""
import ast
import json
import re

import answer_format

LABEL_RES = {
    "old": re.compile(r"\bOLD[_ ]?DOMAINS?\b\W{0,4}?[:=]", re.IGNORECASE),
    "new": re.compile(r"\bNEW[_ ]?DOMAINS?\b\W{0,4}?[:=]", re.IGNORECASE),
    "cleared": re.compile(r"\bCLEARED[_ ]?DOMAINS?\b\W{0,4}?[:=]", re.IGNORECASE),
}
ANY_LABEL_RE = re.compile(r"\b(?:OLD|NEW|CLEARED)[_ ]?DOMAINS?\b\W{0,4}?[:=]", re.IGNORECASE)
GROUP_RE = re.compile(r"[\[({]([^\[\](){}]*)([\])}])?")

WEIGHTS = {"scope": 15, "old": 25, "new": 25, "cleared": 15, "restored": 20}
SCORE_COLUMNS = [
    "Total Score (100)", "Scope Score (15)", "Old Domains Score (25)", "New Domains Score (25)",
    "Cleared Score (15)", "Restored Score (20)", "Format Check (0-10, not scored)", "Exact",
    "Parsed", "LLM Old Domains", "LLM New Domains", "LLM Cleared Domain", "Missing Variables",
    "Extra Variables", "Judge Note",
]
METRICS = [("Exact", "Exact", "bool"), ("Avg Restored", "Restored Score (20)", "mean"),
           ("Avg New", "New Domains Score (25)", "mean")]


def strip_reasoning(text: str) -> str:
    """The answer part of a reply (after </think> and after the last FINAL ANSWER line)."""
    return answer_format.answer_part(text)


def _region(text: str, which: str):
    """Text after the last occurrence of the label, up to the next label."""
    found = list(LABEL_RES[which].finditer(text))
    if not found:
        return None
    region = text[found[-1].end():]
    nxt = ANY_LABEL_RE.search(region)
    return region[:nxt.start()] if nxt else region


def _balanced_object(text: str):
    """The first {...} object in ``text``, matching braces outside strings."""
    i = text.find("{")
    if i < 0:
        return None
    depth, in_str, esc = 0, None, False
    for j in range(i, len(text)):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
        elif ch in "\"'":
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return None


def _parse_dict(region, key_re, key_fn, values_fn):
    """{variable: set of values} from a labelled region: strict JSON / Python
    literal first, then a lenient ``key -> bracketed list`` scan (missing quotes,
    trailing commas, prose, a cut-off answer). A variable written twice: the
    first one counts."""
    if region is None:
        return None
    obj = _balanced_object(region)
    if obj is not None:
        for loader in (json.loads, ast.literal_eval):
            try:
                raw = loader(obj)
            except Exception:
                continue
            if isinstance(raw, dict):
                out = {}
                for k, v in raw.items():
                    key = key_fn(k)
                    if key is None or key in out:
                        continue
                    vals = v if isinstance(v, (list, tuple, set)) else [v]
                    out[key] = values_fn(" , ".join(str(x) for x in vals))
                return out
            break
    out = {}
    matches = list(key_re.finditer(region))
    for i, m in enumerate(matches):
        key = key_fn(m.group(0).rstrip(":= \t"))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(region)
        value_text = region[m.end():end]
        group = GROUP_RE.search(value_text)
        text = group.group(1) if group else re.split(r"[}\n]", value_text, 1)[0]
        if key is not None and key not in out:
            out[key] = values_fn(text)
    return out


def _parse_list(region, values_fn):
    if region is None:
        return None
    group = GROUP_RE.search(region)
    return values_fn(group.group(1) if group else region.strip().split("\n", 1)[0])


def parse_response(response: str, key_re, key_fn, values_fn) -> dict:
    """{"old", "new": {var: set} or None, "cleared": set or None, "labels_found": 0-3}."""
    text = strip_reasoning(str(response))
    regions = {w: _region(text, w) for w in LABEL_RES}
    return {"old": _parse_dict(regions["old"], key_re, key_fn, values_fn),
            "new": _parse_dict(regions["new"], key_re, key_fn, values_fn),
            "cleared": _parse_list(regions["cleared"], values_fn),
            "labels_found": sum(r is not None for r in regions.values())}


def _f1(pred: set, true: set) -> float:
    if not pred and not true:
        return 1.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(true)
    return 2 * p * r / (p + r)


def make_truth(cleared_var, scope, old, new, cleared) -> dict:
    """Ground truth; ``old`` / ``new`` map each scope variable to its values."""
    restored = {v: [x for x in new[v] if x not in old[v]] for v in scope}
    return {"cleared_var": cleared_var, "scope": list(scope),
            "old": {v: list(old[v]) for v in scope}, "new": {v: list(new[v]) for v in scope},
            "cleared": list(cleared), "restored": restored,
            "blocked": [v for v in scope if not restored[v]]}


def score(truth: dict, p: dict) -> dict:
    scope, cv = truth["scope"], truth["cleared_var"]
    old = {v: set(x) for v, x in truth["old"].items()}
    new = {v: set(x) for v, x in truth["new"].items()}
    po, pn, pc = p["old"], p["new"], p["cleared"]
    parsed = po is not None or pn is not None or pc is not None
    listed = (set(po or {}) | set(pn or {})) - {cv}
    scope_f1 = _f1(listed, set(scope)) if (po is not None or pn is not None) else 0.0
    old_ok = [v for v in scope if po is not None and po.get(v) == old[v]]
    new_ok = [v for v in scope if pn is not None and pn.get(v) == new[v]]
    cleared_ok = pc is not None and pc == set(truth["cleared"])
    true_rest = {(v, x) for v in scope for x in truth["restored"][v]}
    if po is None or pn is None:
        rest_f1 = 0.0
    else:
        both = (set(po) & set(pn)) - {cv}
        pred_rest = {(v, x) for v in both for x in pn[v] - po[v]}
        rest_f1 = _f1(pred_rest, true_rest)
    n = len(scope) or 1
    parts = {"scope": scope_f1, "old": len(old_ok) / n, "new": len(new_ok) / n,
             "cleared": float(cleared_ok), "restored": rest_f1}
    scores = {k: round(WEIGHTS[k] * v, 2) for k, v in parts.items()}
    total = round(sum(scores.values()), 2)
    return {"parsed": parsed, "scores": scores, "total": total, "exact": total >= 100,
            "format": round(10 * p["labels_found"] / 3, 2),
            "missing": [v for v in scope if v not in listed], "extra": sorted(listed - set(scope)),
            "old_ok": len(old_ok), "new_ok": len(new_ok), "cleared_ok": cleared_ok,
            "rest_f1": round(rest_f1, 4)}


def score_updates(sc: dict, p: dict, sort_values) -> dict:
    """The judge's CSV columns for one scored row."""
    def dump(d):
        return "" if d is None else json.dumps({k: sort_values(v) for k, v in d.items()})
    s = sc["scores"]
    return {"Total Score (100)": sc["total"], "Scope Score (15)": s["scope"],
            "Old Domains Score (25)": s["old"], "New Domains Score (25)": s["new"],
            "Cleared Score (15)": s["cleared"], "Restored Score (20)": s["restored"],
            "Format Check (0-10, not scored)": sc["format"], "Exact": sc["exact"],
            "Parsed": sc["parsed"], "LLM Old Domains": dump(p["old"]), "LLM New Domains": dump(p["new"]),
            "LLM Cleared Domain": "" if p["cleared"] is None else json.dumps(sort_values(p["cleared"])),
            "Missing Variables": json.dumps(sc["missing"]), "Extra Variables": json.dumps(sc["extra"]),
            "Judge Note": "ok" if sc["parsed"] else "could not parse response"}


def score_lines(sc: dict, truth: dict) -> list:
    s, n = sc["scores"], len(truth["scope"])
    return [f"  Scope    (15): {s['scope']:.2f}  [missing {sc['missing']}, extra {sc['extra']}]",
            f"  Old      (25): {s['old']:.2f}  [{sc['old_ok']}/{n} exactly right]",
            f"  New      (25): {s['new']:.2f}  [{sc['new_ok']}/{n} exactly right]",
            f"  Cleared  (15): {s['cleared']:.2f}",
            f"  Restored (20): {s['restored']:.2f}  [F1 {sc['rest_f1']}]",
            f"  Format check (0-10, not scored): {sc['format']:.2f}"]


def scope_bucket(k: int) -> str:
    return "1-3" if k <= 3 else "4-6" if k <= 6 else "7-10" if k <= 10 else "11+"


SCOPE_BUCKETS = ["1-3", "4-6", "7-10", "11+"]
VARIANTS = ["some_blocked", "none_blocked"]
