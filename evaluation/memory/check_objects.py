"""Audit Memory assets before launching Kit. Pass the unpacked Assets directory."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


LAYOUTS = {
    "cover_blocks": 55,
    "match_and_pick_from_conveyor": 55,
    "swap_T": 55,
    "press_by_number": 65,
    "imitate_sorting_sequence": 65,
    "swap_blocks": 55,
}
OBJECT_TYPES = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")
BAG = Path("Rigid/bag/00000")
BAG_HASHES = {
    "description.json": "1935f0d26804b112a45be6402ffd345d74bafac37ffabc0e012c694091406c1b",
    "metadata.json": "0daedddcbe8a6b60e037f5fc860dceff04de5feeca995dc8af2ff1902bb899ae",
    "object.usdz": "2f6382082a43a3d140c4d470664c98698d751d09088d595ba2c08089c7b279d7",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def references(path):
    layout = json.loads(path.read_bytes())
    if not isinstance(layout, dict) or not layout:
        raise ValueError(f"Not a scene layout: {path}")
    for kind in OBJECT_TYPES:
        for category, instances in layout.get(kind, {}).items():
            for instance in instances:
                index = instance.get("category_idx")
                if type(index) is not int or index < 0:
                    raise ValueError(f"Bad category_idx for {kind}/{category} in {path}")
                folder = "Clutter" if instance.get("type") == "cluttered" else kind
                tail = Path(category) / f"{index:05d}"
                # RoboDojo layout_manager.py:165-169 falls back to the original
                # object type for uncompressed .usd, even for clutter.
                yield Path(folder) / tail, Path(kind) / tail / "object.usd"


def check(assets):
    layouts = assets / "Eval_Layout/RoboDojo/arx_x5"
    objects = assets / "Object/RoboDojo"
    refs = defaultdict(list)
    issues = []
    checked = 0
    for seed in (0, 1, 2):
        for task, count in LAYOUTS.items():
            for index in range(count):
                scene = f"{seed}/{task}_{index}.json"
                for folder, fallback in references(layouts / scene):
                    refs[folder, fallback].append(scene)
                checked += 1

    hashes = {}
    for (folder, fallback), scenes in sorted(refs.items()):
        root = objects / folder
        try:
            metadata = json.loads((root / "metadata.json").read_bytes())
            if not isinstance(metadata, dict) or not metadata.get("geometry"):
                raise ValueError("metadata.json lacks geometry")
            model = root / "object.usdz"
            if not model.exists():
                model = objects / fallback
            if not model.is_file() or not model.stat().st_size:
                raise ValueError(f"Missing or empty model: {model}")
            if folder == BAG:
                json.loads((root / "description.json").read_bytes())
                for name, expected in BAG_HASHES.items():
                    hashes[name] = sha256(root / name)
                    if hashes[name] != expected:
                        raise ValueError(f"Unexpected SHA-256 for {name}")
        except (OSError, ValueError) as exc:
            issues.append(dict(directory=str(folder), first_layout=scenes[0],
                               references=len(scenes), error=str(exc)))
    target = "0/match_and_pick_from_conveyor_47.json"
    if target not in refs.get((BAG, BAG / "object.usd"), []):
        issues.append(dict(error=f"{target} does not reference {BAG}"))
    return dict(ok=not issues, layouts=checked, directories=len({k[0] for k in refs}),
                bag_sha256=hashes, issues=issues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    report = check(parser.parse_args().assets)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        print(json.dumps(report["issues"]), file=sys.stderr)
        raise SystemExit(1)
