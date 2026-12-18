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
