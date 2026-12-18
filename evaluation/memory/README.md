# RoboDojo Memory on one eight-GPU node

This launcher targets a pre-staged, offline installation of the released `model.pt` and the native RoboDojo simulation client. It leaves the upstream policy, episode history and simulator scoring code unchanged. The generic upstream installation remains available in [the evaluation guide](../RoboDojo/README.md).

## Runtime layout

Place the checkout at `$PB_ROOT/code`, with a file named `revision` in `$PB_ROOT` containing the exact deployed Git commit. The runtime root and site-specific staging scripts are outside this public repository.

- `model/` contains the local [default checkpoint bundle](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo/tree/057017ccd0dcec438440ea9a2bf012511e9254a5), its provenance in `source.json`, and SHA-256 checksums in `bundle.sha256` sorted by digest. The ten runtime files exclude videos, logos, documentation and `model-1214.pt`.
- `policy_env/venv/bin/python` runs Python 3.10 with the policy and XPolicyLab dependencies. Source `policy_env.sh` to select the environment inside a policy process.
- `sim/prepare.sh CACHE` verifies and expands the site-provided RoboDojo 09bd5f5, XPolicyLab 53c5da5, Isaac Sim 5.1 and asset archives into an empty private cache. It supplies `CACHE/dojo` and writes `CACHE/layouts.json` for comparison with `sim/layouts.json`. Source `sim/sim_env.sh CACHE OUTPUT` to select the simulator interpreter and set DOJO, SIMENV, EXT and OUT in each client. The launcher checks the staging files against `sim/package.digest`.
- The job requires a writable run directory, Git, an executable scratch volume (65 GiB free minimum for this package, 100 GiB recommended), CUDA 12.8 compatible drivers and NVIDIA graphics support for Kit. Set `PB_SCRATCH` to prefer a specific folder. A fresh cache is created per invocation.

## Commands

Run a single foreground process. The default runs six tasks concurrently, with five parallel environments each and 50 native episodes per task for each seed. GPU indices 0–5 run the simulators. Indices 6 and 7 each host three model processes. Every server uses its own loopback port and policy seed 42. The layout seeds are 1, 0 and 2 in sequence.

```bash
bash "$PB_ROOT/code/evaluation/memory/launch.sh"
```

Use `--seeds 1` for just the first 300 episodes. Use `--check` separately to test the simulator CLI and send synthetic images and joint histories through the real policy over WebSocket on CPU. Checks have separate output folders and never contribute to scores.

A run uses a fresh directory under `$PB_ROOT/runs` and keeps its logs, per-task native JSON, videos, GPU assignments, policy contracts and exit status. Each seed gets a separate summary. Only a complete set of 900 verified episodes gets a `memory` entry in the final summary. The controller stops before the next seed on failure. To verify an existing run, pass the same seeds used at launch.

```bash
python evaluation/memory/score.py "$RUN_DIRECTORY" --seeds 1 0 2
python -m unittest discover -s evaluation/memory
```

## Simulation preflight and failure recovery

For the pinned simulator, stage the original Rigid/bag/00000 directory as
`$PB_ROOT/sim/bag` (metadata.json, description.json and object.usdz). The launcher
checks the three hashes, installs missing files in the private scratch tree and
audits object dependencies for all 1,050 candidate layouts. It also verifies the
original planner hash and disables CUDA graph capture in that copy of cuRobo
to avoid collisions with OptiX during warmup. The native scoring client,
camera configuration, policy and source archives stay unchanged. See
`object-audit.json` for the before and after hashes.

Use `--regression match_and_pick_from_conveyor` for a five-episode diagnostic
on seed 0 layouts 45–49, or `--regression imitate_sorting_sequence` for the
first five valid seed 0 episodes. Each uses devices 0 and 6 of an eight-GPU
host. A private tree already unpacked with sim/prepare.sh can be supplied
using `--probe-cache /absolute/path`. Never share a writable cache between jobs.
Diagnostics live under checks/ and never contribute to benchmark scores.

Each task writes its own audit.json. The exit receipt distinguishes process_ok
from result_ok. A zero exit without valid native results fails immediately.
In summaries, valid counts structurally valid rows, while accepted only counts
rows from fully verified tasks.

To bypass a problematic Vulkan device, use e.g. `--sim-gpus 1 2 3 4 5`.
Kit probes the first selected device and checks GPU UUIDs. Each simulator
slot handles its tasks sequentially. Policy slots remain 6 and 7. For a
regression, `--sim-gpus 1` uses only simulator 1 and policy 6.

## Gated two-host evaluation

Run the two seed-zero regressions first. With a shared setup root, create
a new output directory directly inside it. Its config.json has run_id (the
directory basename), code (the full clean checkout SHA), and probes.a and
probes.b, each with id, code, model_revision, host and pid of the corresponding
regression. Worker a checks sorting and worker b checks the conveyor. Both
check the same two probe results before starting. Use matching clean code
on both hosts. From the root, run the following with NODE set to a or b and
OUT set to the shared output directory.

```bash
TZ=Asia/Shanghai PB_SCRATCH=/dev/shm policy_env/venv/bin/python -Bu \
    code/evaluation/memory/dual.py "$OUT" "$NODE"
```

Worker a reserves five simulators and three policy GPUs to keep Vulkan off
GPU 0. Worker b uses six simulators and two policy GPUs. Each runs nine
distinct task/seed pairs. Successful tasks remain in their native directory.
Infrastructure or validation failures get up to two fresh attempts, with
the original evidence preserved in nodes/<node>/failed/. A low score never
triggers a retry. The coordinating worker a checks all 18 receipts and
recomputes each native result before writing the three seed summaries,
the joint summary and exit.json. Failed gate checks leave the formal run
unstarted. To avoid mixing output, use a new directory for a new run.
