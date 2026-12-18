"""Apply the Memory fixes to a private verified scratch tree, never to the archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from check_objects import BAG, BAG_HASHES, check, sha256

PLANNER = "env/planner_manager/curobo_planner.py"
PLANNER_SHA = "3cd830c002901959409ef6f64d54106d8106b48471b266409abc2199f3cb33e1"
CLIENT_SHA = "ca6ba652b6f123506370f1907b1d88060d83f56c9e91ce6e6930f63d9f2b71a8"


def stage(root, cache):
    assets = cache / "Assets"
    target = assets / "Object/RoboDojo" / BAG
    if not target.exists():
        source = root / "sim/bag"
        for name, digest in BAG_HASHES.items():
            if sha256(source / name) != digest:
                raise ValueError(f"Bad source asset: {name}")
        target.mkdir(parents=True)
        for name in BAG_HASHES:
            shutil.copyfile(source / name, target / name)
    result = check(assets)
    if not result["ok"]:
        raise ValueError(result["issues"])
    planner = cache / "dojo" / PLANNER
    original = planner.read_bytes()
    previous = b"self.use_cuda_graph = True"
    replacement = (b"self.use_cuda_graph = False\n"
                   b'        print("[Memory] cuRobo use_cuda_graph=False", flush=True)')
    if original.count(replacement) == 1:
        original = original.replace(replacement, previous)
    if hashlib.sha256(original).hexdigest() != PLANNER_SHA or original.count(previous) != 1:
        raise ValueError("Expected the pinned RoboDojo cuRobo planner")
    updated = original.replace(previous, replacement)
    compile(updated, str(planner), "exec")
    if planner.read_bytes() != updated:
        planner.write_bytes(updated)
    client = cache / "dojo/src/eval_client/main.py"
    if sha256(client) != CLIENT_SHA:
        raise ValueError("Unexpected native client")
    result.update(planner_original=PLANNER_SHA, planner_patched=sha256(planner),
                  use_cuda_graph=False, native_client=CLIENT_SHA)
    return result


def probe_client(cache, out):
    """A separate five-episode test client. Only the conveyor starts at layout 45."""
    path = cache / "dojo/src/eval_client/main.py"
    if sha256(path) != CLIENT_SHA:
        raise ValueError("Unexpected native client")
    anchor = "    eval_time = env.success_nums + env.fail_nums"
    source = path.read_text()
    injection = """    if eval_num != 5 or resume_state is not None:
        raise ValueError("Regression probe requires five new episodes")
    if task_name == "match_and_pick_from_conveyor":
        manager = env.seed_manager
        if manager.seed_list[45:50] != list(range(45, 50)):
            raise ValueError("Unexpected conveyor layouts")
        manager.idx = 45
        manager.ed_idx = 50
    print("[Memory] regression probe, start", env.seed_manager.idx, flush=True)
"""
    if "\n" + anchor + "\n    if eval_time >= eval_num:" not in source:
        raise ValueError("Unexpected probe injection site")
    code = source.replace("\n" + anchor + "\n", "\n" + injection + anchor + "\n", 1)
    compile(code, str(out), "exec")
    out.write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.root, args.cache), indent=2))
