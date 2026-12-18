"""Audit native RoboDojo Memory results for a run without changing its files."""

import argparse
import json
import math
from pathlib import Path

SEEDS = (1, 0, 2)
EPISODES = 50
# Layout pools include spare layouts for unstable initial scenes.
LAYOUTS = {
    "cover_blocks": 55,
    "match_and_pick_from_conveyor": 55,
    "swap_T": 55,
    "press_by_number": 65,
    "imitate_sorting_sequence": 65,
    "swap_blocks": 55,
}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated key {key!r}")
        result[key] = value
    return result


def _number(value, upper):
    return type(value) in (int, float) and 0 <= value <= upper


def _audit_task(root, seed, task):
    lane = root / f"seed_{seed}" / task
    result = (
        lane / "eval_result" / "RoboDojo" / task / "PhysBrainVLA" / "arx_x5"
        / f"{seed}_ckpt_name=pb-default,action_type=joint" / f"{root.name}_s{seed}" / "_result.json"
    )
    errors, layouts = [], []
    report = dict(complete=False, valid=0, expected=EPISODES, errors=errors,
                  layout_ids=layouts, result_path=str(result.relative_to(root)))
    try:
        with (lane / "sim.log").open(encoding="utf-8", errors="replace") as log:
            if any("[Eval] unhandled exception" in line for line in log):
                errors.append("Unhandled simulator exception in sim.log")
    except OSError as exc:
        errors.append(f"Cannot read sim.log ({exc.strerror})")

    try:
        native = json.loads(result.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        errors.append(f"Cannot read _result.json ({exc})")
        return report
    if not isinstance(native, dict) or not isinstance(native.get("details"), dict):
        errors.append("Expected a details object in _result.json")
        return report

    details = native["details"]
    ids = [str(i) for i in range(EPISODES)]
    if type(native.get("eval_time")) is not int or native["eval_time"] != EPISODES:
        errors.append(f"Expected eval_time={EPISODES}, got {native.get('eval_time')!r}")
    if set(details) != set(ids):
        errors.append(f"Expected episode IDs 0 through {EPISODES - 1}, found {len(details)} entries")

    wins = 0
    scores = []
    for key in ids:
        if key not in details:
            continue
        row = details[key]
        if not isinstance(row, dict) or row.get("error"):
            errors.append(f"Episode {key} is malformed or flagged as an error")
            continue
        layout = row.get("layout_id")
        success, score = row.get("success"), row.get("score")
        if type(layout) is not int or not 0 <= layout < LAYOUTS[task] or layout in layouts:
            errors.append(f"Episode {key} has an invalid or repeated layout {layout!r}")
        elif type(success) is not bool or not _number(score, 1) or (success and score != 1):
            errors.append(f"Episode {key} has invalid success or score")
        else:
            layouts.append(layout)
            scores.append(score)
            wins += int(success)

    report["valid"] = len(scores)
    if len(scores) != EPISODES:
        return report
    # Per-episode scores and native success rates are fractions. The native
    # aggregate score is already on a 0 to 100 scale.
    rate = wins / EPISODES
    points = 100 * math.fsum(scores) / EPISODES
    for key, expected, upper in (("success_rate", rate, 1), ("score", points, 100)):
        value = native.get(key)
        if not _number(value, upper) or not math.isclose(value, expected, abs_tol=1e-8):
            errors.append(f"Native {key}={value!r} differs from episode mean {expected}")
    if not errors:
        report.update(complete=True, successes=wins, success_rate_pct=100 * rate, score_100=points)
    return report


def _combine(groups):
    """Report scores only for complete, equally weighted groups."""
    report = {
        "complete": all(item["complete"] for item in groups),
        "valid": sum(item["valid"] for item in groups),
        "expected": sum(item["expected"] for item in groups),
    }
    if report["complete"]:
        report["successes"] = sum(item["successes"] for item in groups)
        for metric in ("success_rate_pct", "score_100"):
            report[metric] = math.fsum(item[metric] for item in groups) / len(groups)
    return report


def summarize(root: Path, seeds: list[int]) -> dict:
    """Score the requested seeds. Reserve 'memory' for the full 900-episode benchmark."""
    if not seeds or any(type(s) is not int or s not in SEEDS for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Select one or more distinct seeds from 0, 1 and 2")
    root = Path(root).resolve()
    by_seed = {}
    for seed in seeds:
        tasks = {task: _audit_task(root, seed, task) for task in LAYOUTS}
        by_seed[str(seed)] = dict(_combine(tasks.values()), tasks=tasks)
    by_task = {
        task: _combine([entry["tasks"][task] for entry in by_seed.values()])
        for task in LAYOUTS
    }
    summary = _combine(by_task.values())
    if summary["complete"] and set(seeds) == set(SEEDS):
        summary["memory"] = {key: summary[key] for key in ("successes", "success_rate_pct", "score_100")}
    summary.update(run_id=root.name, seeds=list(seeds), by_seed=by_seed, by_task=by_task)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory named after the run ID")
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Repeated seeds are not allowed")
    summary = summarize(args.root, args.seeds)
    print(json.dumps(summary, indent=2, allow_nan=False))
    raise SystemExit(0 if summary["complete"] else 1)
