"""One foreground controller for one eight-GPU RoboDojo Memory allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
import traceback

from score import SEEDS, audit_task, summarize
from stage_memory import probe_client, stage

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
TASKS = ("imitate_sorting_sequence", "cover_blocks", "press_by_number",
         "swap_blocks", "match_and_pick_from_conveyor", "swap_T")
MANIFEST = "a669af065c36166dfa2d4565d150ecad4114ce10bcd14c59e6ee4c0ff58bc08c"
STOP = threading.Event()


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def output(*cmd):
    return sp.check_output(cmd, text=True, timeout=45).strip()


def inventory():
    raw = output("nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total",
                 "--format=csv,noheader,nounits")
    cards = []
    for line in raw.splitlines():
        index, uuid, name, pci, driver, mib = (v.strip() for v in line.split(","))
        cards.append(dict(index=int(index), uuid=uuid, name=name, pci=pci, driver=driver, mib=int(mib)))
    cards.sort(key=lambda item: item["index"])
    ids = {card["uuid"] for card in cards}
    require(len(ids) == 8 and [c["index"] for c in cards] == list(range(8)),
            "Allocate one complete eight-GPU node with distinct devices")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "all")
    if visible != "all":
        entries = visible.split(",")
        require(len(entries) == 8 and set(entries) in (ids, set(map(str, range(8)))),
                "CUDA_VISIBLE_DEVICES does not grant all eight devices")
    return cards


def plan(cards, slots=tuple(range(6))):
    require(slots and len(set(slots)) == len(slots) and set(slots) <= set(range(6)),
            "Provide unique simulator slots 0 through 5. Slots 6 and 7 host policies.")
    lanes = []
    for i, task in enumerate(TASKS):
        slot = slots[i % len(slots)]
        lanes.append(dict(task=task, slot=slot, sim=cards[slot]["uuid"], policy=cards[6 + i % 2]["uuid"]))
    return lanes


def scratch_parent():
    # Prefer local disk. tmpfs needs both executable mappings and sufficient RAM.
    for directory in [os.environ.get("PB_SCRATCH"), "/tmp", "/dev/shm"]:
        if not directory or not os.path.isdir(directory) or not os.access(directory, os.W_OK):
            continue
        if os.statvfs(directory).f_flag & os.ST_NOEXEC:
            continue
        if shutil.disk_usage(directory).free >= 65 * 2**30:
            return os.path.realpath(directory)
    raise RuntimeError("Set PB_SCRATCH to an executable volume with at least 65 GiB free")


def prepare(root, cache, out, reuse):
    print(now(), "Verifying software, weights and simulation assets", flush=True)
    for dirname, file in (("model", "bundle.sha256"), ("sim", "package.digest")):
        path = root / dirname
        if dirname == "model":
            require(output("sha256sum", path / file).split()[0] == MANIFEST, "Wrong model manifest")
        sp.run(["sha256sum", "--quiet", "-c", file], cwd=path, check=True)
        shutil.copyfile(path / file, out / file)
    if not reuse:
        sp.run(["bash", root / "sim/prepare.sh", cache], check=True)
    require((root / "sim/layouts.json").read_bytes() == (cache / "layouts.json").read_bytes(),
            "Layout fingerprints differ from the reference")
    shutil.copyfile(cache / "layouts.json", out / "layouts.json")
    write_json(out / "object-audit.json", stage(root, cache))
    sys.path.insert(0, str(CODE))
    from inference import install_adapter
    install_adapter(cache / "dojo")
    shutil.copyfile(root / "model/inference_contract.json", out / "inference_contract.json")
    shutil.copyfile(root / "model/source.json", out / "source.json")
    print(now(), "Verified model, adapter and scene layouts", flush=True)


def terminate(child):
    if child is None or child.poll() is not None:
        return
    # Each process is a session leader created by this controller.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
            child.wait(timeout=15)
            return
        except sp.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def check_gpu_failure(log):
    # A crashed Kit client can hang in the native crash reporter.
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 262144))
        tail = stream.read()
    for marker in (b"VkResult: ERROR_DEVICE_LOST", b"A GPU crash occurred.",
                   b"cudaErrorStreamCaptureUnsupported", b"previous error during capture"):
        require(marker not in tail, f"{marker.decode()} in {log}")


def check_renderer(log, uuid):
    with log.open("rb") as file:
        lines = file.read(2**21).decode(errors="replace").splitlines()
    devices = [lines[i + 1] for i, line in enumerate(lines[:-1])
               if "| Yes:" in line and lines[i + 1].rstrip().endswith("|")]
    if not devices:
        return False
    require(all(uuid[4:12].lower() in line.lower() for line in devices),
            f"Kit renderer does not match {uuid}: {devices}")
    return True


def kit_slots(log, cards):
    # Kit's table may differ from the driver's Vulkan enumeration order.
    lines = log.read_text(errors="replace").splitlines()
    mapping = {}
    for line, details in zip(lines, lines[1:]):
        slot = re.match(r"^\|\s*(\d+)\s*\|\s*NVIDIA", line)
        short_id = re.search(r"\|\s*([0-9a-fA-F]{8})\.\.\s*\|", details)
        if slot and short_id:
            mapping[short_id[1].lower()] = int(slot[1])
    result = {c["uuid"]: mapping.get(c["uuid"][4:12].lower()) for c in cards}
    require(set(result.values()) == set(range(8)), f"Cannot match all eight Kit devices in {log}")
    return result


def probe_kit(root, cache, out, run):
    print(now(), "Checking Isaac Sim and renderer UUIDs", flush=True)
    slot = run["lanes"][0]["slot"]
    first = run["gpus"][slot]["uuid"]
    renderer = slot
    for attempt in range(2):
        work = out / f"kit_{attempt}"
        work.mkdir()
        log = work / "kit.log"
        with log.open("xb") as stream:
            child = sp.Popen(["bash", HERE / "worker.sh", "kit", root, cache, work,
                              "cover_blocks", "1", str(slot), first, "0", str(renderer)],
                             start_new_session=True, stdout=stream, stderr=sp.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while child.poll() is None:
                require(not STOP.wait(1) and time.monotonic() < deadline, f"Kit interrupted: {log}")
                check_gpu_failure(log)
        finally:
            terminate(child)
        mapping = kit_slots(log, run["gpus"])
        if renderer != mapping[first] and attempt == 0:
            renderer = mapping[first]
            continue
        require(child.returncode == 0 and "MEMORY_KIT_READY" in log.read_text(errors="replace")
                and check_renderer(log, first), f"Isaac Sim preflight failed: {log}")
        for lane in run["lanes"]:
            lane["renderer"] = mapping[lane["sim"]]
        return


def pair(root, cache, out, lane, seed, test=False, regression=False):
    task, slot = lane["task"], lane["slot"]
    work = out / f"seed_{seed}" / task
    work.mkdir(parents=True, exist_ok=False)
    server = client = None
    record = dict(**lane, seed=seed, started=now(), ok=False, process_ok=False,
                  result_ok=False, regression=regression, commands={})

    def spawn(kind, device, port=0):
        cmd = ["bash", str(HERE / "worker.sh"), kind, str(root), str(cache),
               str(work), task, str(seed), str(slot), device, str(port), str(lane.get("renderer", slot))]
        record["commands"][kind] = cmd
        write_json(work / "processes.json", record)
        with (work / (kind + ".log")).open("xb") as log:
            return sp.Popen(cmd, cwd=work, start_new_session=True, stdin=sp.DEVNULL,
                            stdout=log, stderr=sp.STDOUT)

    try:
        require(not STOP.is_set(), "Interrupted")
        if regression:
            probe_client(cache, work / "probe_client.py")
        if test:
            client = spawn("help", "", 19740)
            require(client.wait(timeout=180) == 0, "Native CLI --help failed")
        server = spawn("cpu" if test else "policy", lane["policy"])
        record["policy_pid"] = server.pid
        deadline = time.monotonic() + 1200
        while not (work / "ready.json").exists():
            require(server.poll() is None, "Policy exited before binding its socket")
            require(time.monotonic() < deadline, "Policy loading timed out")
            require(not STOP.wait(0.5), "Interrupted")
        ready = json.loads((work / "ready.json").read_text())
        require(ready["pid"] == server.pid and ready["visible"] == lane["policy"],
                "Policy process identity mismatch")
        record["port"] = ready["port"]
        client = spawn("probe" if test else "sim", lane["sim"], ready["port"])
        record.update(client_pid=client.pid, ready=now())
        write_json(work / "processes.json", record)
        print(now(), seed, task, "policy ready, client started", flush=True)
        last = time.monotonic()
        deadline = last + (1800 if test else 12 * 3600)
        while client.poll() is None:
            require(time.monotonic() < deadline, "Client exceeded time limit")
            require(server.poll() is None, "Policy stopped")
            require(not STOP.wait(3), "Interrupted")
            if not test:
                check_gpu_failure(work / "sim.log")
            if not test and not record.get("renderer_verified"):
                if check_renderer(work / "sim.log", lane["sim"]):
                    record["renderer_verified"] = now()
                    write_json(work / "processes.json", record)
            if time.monotonic() - last >= 300:
                print(now(), seed, task, "running", flush=True)
                last = time.monotonic()
        record["returncode"] = client.returncode
        require(client.returncode == 0, f"Client exited with status {client.returncode}")
        if not test:
            require(check_renderer(work / "sim.log", lane["sim"]), "Missing Kit renderer identity")
        record["process_ok"] = True
        if not test:
            result = audit_task(out, seed, task, 5 if regression else 50)
            if regression and task == "match_and_pick_from_conveyor":
                require(result["layout_ids"] == list(range(45, 50)), "Probe missed original layouts")
            write_json(work / "audit.json", result)
            require(result["complete"], f"Native result failed: {result['errors']}")
        record["result_ok"] = True
        record["ok"] = True
    except Exception:
        record["error"] = traceback.format_exc()
        print(now(), "FAILED", work, record["error"], flush=True)
    finally:
        terminate(client)
        terminate(server)
        record["ended"] = now()
        write_json(work / "exit.json", record)
    return record["ok"]


def execute(args, root, cache, out, run):
    prepare(root, cache, out, bool(args.check_cache or args.probe_cache))
    if args.check:
        lane = dict(task="cover_blocks", slot=0, sim="", policy="")
        require(pair(root, cache, out, lane, 1, test=True), "CPU probe failed")
        print("PASS: CPU transport and inference only. No simulator episodes.", flush=True)
        return
    probe_kit(root, cache, out, run)
    run["started"] = now()
    write_json(out / "started.json", run)
    if args.regression:
        lane, = run["lanes"]
        require(pair(root, cache, out, lane, 0, regression=True), "Regression failed")
        print(now(), "PASS: five-episode regression only", flush=True)
        return

    def run_slot(lanes, seed):
        return [pair(root, cache, out, lane, seed) for lane in lanes]

    slots = {}
    for lane in run["lanes"]:
        slots.setdefault(lane["slot"], []).append(lane)
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        for seed in args.seeds:
            results = [pool.submit(run_slot, lanes, seed) for lanes in slots.values()]
            statuses = [status for job in results for status in job.result()]
            report = summarize(out, [seed])
            write_json(out / f"seed_{seed}/summary.json", report)
            require(all(statuses) and report["complete"], f"Incomplete seed {seed}, see logs and summary")
            print(now(), "seed", seed, "SR %", report["success_rate_pct"], "Score", report["score_100"],
                  flush=True)
    summary = summarize(out, args.seeds)
    require(summary["complete"], "Incomplete result set")
    write_json(out / "summary.json", summary)
    print(now(), "valid", summary["valid"], "SR %", summary["success_rate_pct"],
          "Score", summary["score_100"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    parser.add_argument("--check", action="store_true", help="CPU-only synthetic transport check")
    parser.add_argument("--check-cache", type=Path, help="Already staged scratch for CPU checks only")
    parser.add_argument("--regression", choices=["imitate_sorting_sequence", "match_and_pick_from_conveyor"],
                        help="Run a separate five-episode seed 0 diagnostic (default GPUs 0 and 6)")
    parser.add_argument("--sim-gpus", type=int, choices=range(6), nargs="+",
                        help="Ordered simulator slots. Tasks on each slot run sequentially.")
    parser.add_argument("--probe-cache", type=Path, help="Private diagnostic cache from sim/prepare.sh")
    args = parser.parse_args()
    if args.regression and args.check or args.probe_cache and not args.regression:
        parser.error("Probe cache requires a standalone GPU regression")
    if args.sim_gpus and (args.check or len(set(args.sim_gpus)) != len(args.sim_gpus)
                          or (args.regression and len(args.sim_gpus) != 1)):
        parser.error("Specify distinct GPU slots for evaluation or one slot for regression")
    if args.regression:
        args.seeds = [0]
    if len(set(args.seeds)) != len(args.seeds) or (args.check_cache and not args.check):
        parser.error("Seeds must be unique. Only --check may reuse a check cache.")
    root = Path(os.environ["PB_ROOT"]).resolve()
    out = Path(os.environ["PB_OUT"]).resolve()
    run = dict(run_id=out.name, host=socket.gethostname(), created=now(), cpu_check=args.check,
               controller_pid=os.getpid(), command=sys.argv, code=os.environ["PB_REVISION"],
               seeds=[] if args.check else args.seeds, policy_seed=42, num_envs=5,
               episodes=0 if args.check else len(TASKS)*50*len(args.seeds),
               model_revision="057017ccd0dcec438440ea9a2bf012511e9254a5",
               simulator="09bd5f5e762b949f5858ece31347ce62057b3a5e",
               xpolicylab="53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2")
    if args.regression:
        run.update(regression=args.regression, episodes=5)
    ok = False
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: STOP.set())
    try:
        if not args.check:
            run["gpus"] = inventory()
            run["lanes"] = plan(run["gpus"], args.sim_gpus or list(range(6)))
            if args.regression:
                run["lanes"] = [dict(run["lanes"][0], task=args.regression)]
        write_json(out / "plan.json", run)
        if args.check_cache or args.probe_cache:
            execute(args, root, (args.check_cache or args.probe_cache).resolve(), out, run)
        else:
            with tempfile.TemporaryDirectory(dir=scratch_parent(), prefix="pb-") as tmp:
                print("Task-local cache:", tmp, flush=True)
                execute(args, root, Path(tmp), out, run)
        require(not STOP.is_set(), "Interrupted")
        ok = True
    finally:
        write_json(out / "exit.json", dict(ended=now(), ok=ok, run_id=out.name))


if __name__ == "__main__":
    main()
