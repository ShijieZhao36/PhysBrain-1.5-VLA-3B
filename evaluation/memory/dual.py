"""Coordinate two Memory workers on shared storage after two verified regression runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import threading
import time
import traceback

import run
from run import now, require, write_json
from score import SEEDS, audit_task, summarize

SORT, COVER, PRESS, SWAP, BELT, T = run.TASKS
# (simulator device, policy device, jobs in order). Start the three long jobs first.
# The first host uses GPU 0 for CUDA inference only, never for Vulkan.
SLOTS = {
    "a": [(1, 6, [(0, SORT)]),
          (2, 7, [(0, SWAP), (1, SWAP)]),
          (3, 0, [(0, COVER), (0, T)]),
          (4, 6, [(0, BELT), (0, PRESS)]),
          (5, 7, [(1, COVER), (1, T)])],
    "b": [(0, 6, [(1, SORT)]),
          (1, 7, [(2, SORT)]),
          (2, 6, [(1, BELT), (1, PRESS)]),
          (3, 7, [(2, BELT)]),
          (4, 6, [(2, COVER), (2, T)]),
          (5, 7, [(2, SWAP), (2, PRESS)])],
}


def read(path):
    return json.loads(path.read_bytes())


def validate_schedule():
    jobs = []
    for group in SLOTS.values():
        sims = [s for s, _, _ in group]
        policies = {p for _, p, _ in group}
        require(len(set(sims)) == len(sims) and not policies.intersection(sims)
                and policies.union(sims) == set(range(8)), "Bad GPU assignment")
        block = [job for _, _, queue in group for job in queue]
        require(len(block) == 9, "Unbalanced schedule")
        jobs.extend(block)
    require(sorted(jobs) == sorted((s, t) for s in SEEDS for t in run.TASKS), "Bad task coverage")


def verify_job(out, seed, task, probe=False):
    path = out / f"seed_{seed}" / task
    receipt = read(path / "exit.json")
    ready = read(path / "ready.json")
    for key in ("ok", "result_ok", "process_ok"):
        require(receipt.get(key) is True, f"{path} failed {key}")
    require(receipt["returncode"] == 0 and receipt["regression"] is probe and
            receipt["seed"] == seed and receipt["task"] == task and receipt["renderer_verified"],
            f"Wrong receipt: {path}")
    require((ready["pid"], ready["visible"], ready["port"], ready["task_name"], ready["seed"],
             ready["policy_seed"], ready["action_type"]) ==
            (receipt["policy_pid"], receipt["policy"], receipt["port"], task, seed, 42, "joint"),
            f"Unexpected policy: {path}")
    contract = ready["contract"]
    require([contract[k] for k in ("action_mode", "action_horizon", "execute_steps", "denoise_steps",
                                   "history_frames", "control_frequency_hz")] ==
            ["absolute", 32, 16, 10, 250, 25], "Invalid action or observation contract")
    require(run.check_renderer(path / "sim.log", receipt["sim"]), "Missing renderer")
    result = audit_task(out, seed, task, 5 if probe else 50)
    require(result["complete"] and result == read(path / "audit.json"), f"Native audit failed {path}")
    if probe and task == BELT and seed == 0:
        require(set(range(45, 50)).issubset(result["layout_ids"]), "Missing target conveyor layouts")
    return result


def verify_probe(root, spec, task):
    out = root / "checks" / spec["id"]
    end = read(out / "exit.json")
    plan = read(out / "started.json")
    require(end["ok"] is True and end["run_id"] == out.name == plan["run_id"] and
            plan["code"] == spec["code"] and plan["host"] == spec["host"] and
            plan["controller_pid"] == spec["pid"] and plan["regression"] == task and
            plan["seeds"] == [0] and plan["episodes"] == 5 and plan["num_envs"] == 5 and
            plan["policy_seed"] == 42 and plan["model_revision"] == spec["model_revision"],
            f"Unexpected probe identity or status {out}")
    require(read(out / "object-audit.json")["ok"], "Probe asset check failed")
    result = verify_job(out, 0, task, probe=True)
    return dict(id=out.name, ended=end["ended"], task=task, audit=result)


def wait_for(paths, seconds):
    deadline = time.monotonic() + seconds
    while not all(path.is_file() for path in paths):
        for path in paths:
            receipt = path.with_name("exit.json")
            if path.name == "started.json" and receipt.exists():
                require(read(receipt)["ok"], f"Peer failed at {receipt}")
        require(time.monotonic() < deadline and not run.STOP.wait(5), f"Interrupted/timeout: {paths}")


def gate(root, config):
    checks = config["probes"]
    paths = [root / "checks" / checks[key]["id"] / "exit.json" for key in SLOTS]
    deadline = time.monotonic() + 7200
    while not all(p.is_file() for p in paths):
        for path in paths:
            if path.exists():
                require(read(path)["ok"], f"Probe failed: {path}")
        require(time.monotonic() < deadline and not run.STOP.wait(5), "Probe wait interrupted or timed out")
    return [verify_probe(root, checks[k], t) for k, t in (("a", SORT), ("b", BELT))]


def assign(cards, node):
    return [dict(slot=s, policy=cards[p]["uuid"], sim=cards[s]["uuid"], jobs=q)
            for s, p, q in SLOTS[node]]


def evaluate(root, out, work, cache, plan):
    lanes = plan["lanes"]
    locks = {lane["slot"]: threading.Lock() for lane in lanes}
    bad = set()
    guard = threading.Lock()

    @contextmanager
    def reserve(preferred, attempt):
        while not run.STOP.is_set():
            with guard:
                choices = [x for x in lanes if x["slot"] not in bad]
                require(choices, "No healthy simulator left")
                if attempt == 1 and preferred in choices:
                    choices = [preferred]
                else:
                    choices.sort(key=lambda x: x == preferred)
                target = next((x for x in choices if locks[x["slot"]].acquire(blocking=False)), None)
            if target:
                try:
                    yield target
                finally:
                    locks[target["slot"]].release()
                return
            run.STOP.wait(2)
        raise RuntimeError("Interrupted")

    def queue(index):
        record = []
        preferred = lanes[index]
        for seed, task in preferred["jobs"]:
            for attempt in range(1, 4):
                require(not run.STOP.is_set(), "Interrupted")
                with reserve(preferred, attempt) as target:
                    slot = target["slot"]
                    lane = dict(task=task, slot=slot, sim=target["sim"], renderer=target["renderer"],
                                policy=target["policy"])
                    path = out / f"seed_{seed}" / task
                    require(not path.exists(), f"Refusing to replace {path}")
                    print(now(), "start", seed, task, slot, "attempt", attempt, flush=True)
                    passed = run.pair(root, cache, out, lane, seed)
                    if passed:
                        try:
                            result = verify_job(out, seed, task)
                        except Exception:
                            write_json(path / "verification-error.json", dict(error=traceback.format_exc()))
                            passed = False
                    if passed:
                        record.append(dict(task=task, seed=seed, attempt=attempt, lane=lane,
                                           ended=now(), accepted=result["valid"]))
                        print(now(), "accepted", seed, task, flush=True)
                        break
                    receipt = read(path / "exit.json")
                    error = receipt.get("error", "")
                    require(not run.STOP.is_set(), "Interrupted")
                    if ("ERROR_DEVICE_LOST" in error or "GPU crash occurred" in error or
                            "Policy exited before binding" in error):
                        with guard:
                            bad.add(slot)
                    if attempt < 3:
                        archive = work / "failed" / f"s{seed}_{task}_attempt{attempt}"
                        archive.parent.mkdir(exist_ok=True)
                        path.rename(archive)
                        print(now(), "archived", archive, flush=True)
            else:
                raise RuntimeError(f"Exhausted attempts for {seed} {task}")
        return record

    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        results = list(pool.map(queue, range(len(lanes))))
    jobs = [job for group in results for job in group]
    require(len(jobs) == 9 and not run.STOP.is_set(), "Incomplete worker")
    return jobs


def finish(out, config):
    receipts = []
    for key, slots in SLOTS.items():
        work = out / "nodes" / key
        status = read(work / "exit.json")
        start = read(work / "started.json")
        require(status["ok"] and status["run_id"] == out.name == start["run_id"] and
                start["code"] == config["code"] and start["host"] == config["probes"][key]["host"] and
                start["pid"] == status["pid"] and start["node"] == key and
                read(work / "object-audit.json")["ok"], "Worker identity mismatch")
        expected = sorted(job for _, _, q in slots for job in q)
        require(sorted((j["seed"], j["task"]) for j in status["jobs"]) == expected,
                "Worker did not cover its tasks")
        for job in status["jobs"]:
            seed, task = job["seed"], job["task"]
            rec = read(out / f"seed_{seed}" / task / "exit.json")
            require(all(rec[k] == v for k, v in job["lane"].items()), "Task GPU mismatch")
            verify_job(out, seed, task)
        receipts.append(start)
    require(receipts[0]["gate"] == receipts[1]["gate"], "Probe results changed")
    summary = summarize(out, list(SEEDS))
    require(summary["complete"] and summary["accepted"] == 900 and "memory" in summary,
            "Incomplete 900 episode result")
    for seed in SEEDS:
        write_json(out / f"seed_{seed}" / "summary.json", summarize(out, [seed]))
    write_json(out / "summary.json", summary)
    return summary["memory"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("node", choices=SLOTS)
    args = parser.parse_args()
    validate_schedule()
    node = args.node
    out = args.output.resolve()
    root = out.parent
    config = read(out / "config.json")
    revision = run.output("git", "-C", str(run.CODE), "rev-parse", "HEAD")
    require(config["run_id"] == out.name and config["code"] == revision
            and not run.output("git", "-C", str(run.CODE), "status", "--porcelain"),
            "Revision or run ID mismatch")
    host = socket.gethostname()
    require(config["probes"][node]["host"] == host, "Wrong host")
    work = out / "nodes" / node
    work.mkdir(parents=True, exist_ok=False)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: run.STOP.set())
    plan = dict(run_id=out.name, node=node, host=host, pid=os.getpid(), created=now(),
                code=revision, command=sys.argv, seeds=list(SEEDS), policy_seed=42,
                model_revision=config["probes"][node]["model_revision"], num_envs=5, episodes=450)
    status = dict(run_id=out.name, node=node, pid=os.getpid(), ok=False)
    try:
        write_json(work / "waiting.json", plan)
        plan["gate"] = gate(root, config)
        plan["gpus"] = run.inventory()
        require(all("H100" in c["name"] for c in plan["gpus"]), "Wrong GPU model")
        plan["lanes"] = assign(plan["gpus"], node)
        plan["start"] = now()
        write_json(work / "plan.json", plan)
        print(now(), "closed-loop gate passed", flush=True)
        with tempfile.TemporaryDirectory(dir=run.scratch_parent(), prefix="pb900-") as tmp:
            cache = Path(tmp)
            plan["scratch"] = str(cache)
            run.prepare(root, cache, work, False)
            for attempt in range(2):
                try:
                    run.probe_kit(root, cache, work, plan)
                    break
                except Exception:
                    if attempt or run.STOP.is_set():
                        raise
                    print(traceback.format_exc(), flush=True)
                    for path in work.glob("kit_*"):
                        path.rename(path.with_name("failed_" + path.name))
                    plan["lanes"].append(plan["lanes"].pop(0))
            plan["started"] = now()
            write_json(work / "started.json", plan)
            wait_for([out / "nodes" / key / "started.json" for key in SLOTS], 1500)
            status["jobs"] = evaluate(root, out, work, cache, plan)
        status["ok"] = True
    except Exception:
        status["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        status["ended"] = now()
        write_json(work / "exit.json", status)
    if node == "a":
        final = dict(run_id=out.name, ok=False, code=revision)
        try:
            require(status["ok"], "Worker A failed")
            wait_for([out / "nodes/b/exit.json"], 12 * 3600)
            final["memory"] = finish(out, config)
            final["ok"] = True
        except Exception:
            final["error"] = traceback.format_exc()
            traceback.print_exc()
        finally:
            final["ended"] = now()
            write_json(out / "exit.json", final)
        require(final["ok"], "Final verification failed")
    require(status["ok"], f"Worker {node} failed")


if __name__ == "__main__":
    main()
