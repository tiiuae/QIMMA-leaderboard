#!/usr/bin/env python3
"""Add a size-weighted "score,none" to lm-eval groups whose subtasks use different metrics.

qimma_medarabiq has three exact-match subtasks and a judge-scored one
(fib_no_choices); lm-eval only averages a shared metric key, so it reports no
group score. Usage: python group_scores.py <lm-eval output dir> [...]
"""
import glob
import json
import sys


def primary(entry):
    for key, value in entry.items():
        if "," in key and "_stderr" not in key and isinstance(value, (int, float)):
            return key, value
    return None, None


def add_group_scores(path):
    with open(path) as f:
        data = json.load(f)
    changed = []
    for group, subtasks in data.get("group_subtasks", {}).items():
        entry = data.get("groups", {}).get(group, data["results"].get(group))
        if not subtasks or entry is None or primary(entry)[0]:
            continue  # leaf task, or lm-eval already aggregated it
        total, weighted, used = 0, 0.0, {}
        for task in subtasks:
            key, value = primary(data["results"].get(task, {}))
            n = data.get("n-samples", {}).get(task, {}).get("effective")
            if key is None or not n:
                break
            total += n
            weighted += value * n
            used[task] = key
        else:
            score = {"score,none": weighted / total, "score_stderr,none": "N/A",
                     "sample_len": total, "sample_count": {"score,none": total},
                     "score_subtask_metrics": used}
            for section in ("groups", "results"):
                data.setdefault(section, {}).setdefault(group, {"alias": group, "name": group}).update(score)
            changed.append(f"{group}={weighted / total:.4f}")
    if changed:
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        print(f"{path}: added {', '.join(changed)}")


for root in sys.argv[1:]:
    for p in glob.glob(f"{root}/**/results_*.json", recursive=True):
        add_group_scores(p)
