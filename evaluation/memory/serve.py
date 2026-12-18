"""Serve the released adapter on one loopback socket per Memory task."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from XPolicyLab.policy.PhysBrainVLA import model as adapter


async def serve(args):
    config = yaml.safe_load(Path(adapter.__file__).with_name("deploy.yml").read_text())
    config.update(bench_name="RoboDojo", env_cfg_type="arx_x5", action_type="joint",
                  model_path=str(args.bundle.resolve()), ckpt_name="pb-default",
                  task_name=args.task, seed=args.seed, host="127.0.0.1", port=0)
    if args.cpu_test:
        # The upstream XPolicy adapter hardcodes the predictor's default device.
        from functools import partial
        adapter.Predictor = partial(adapter.Predictor, device="cpu")
        torch.set_num_threads(4)
    elif torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a single visible BF16 GPU in each policy process")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = adapter.Model(config)
    head = model.predictor.model.action_model
    if (head.action_dim, head.action_horizon, head.num_inference_timesteps,
            model.predictor.contract["execute_steps"]) != (14, 32, 10, 16):
        raise ValueError("Unexpected action configuration")
    # Initialization must not change the noise stream.
    torch.manual_seed(42)
    service = PolicyServer(model, PolicyServerConfig(host=config["host"], port=0))
    await service.start()
    ready = dict(config, port=int(service.url.rsplit(":", 1)[1]), pid=os.getpid(),
                 policy_seed=42, device=str(next(model.predictor.model.parameters()).device),
                 visible=os.getenv("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                 contract=model.predictor.contract)
    tmp = Path("ready.tmp")
    tmp.write_text(json.dumps(ready, indent=2))
    tmp.replace("ready.json")
    print("Ready", args.task, service.url, ready["device"], flush=True)
    await service.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("task")
    parser.add_argument("seed", type=int)
    parser.add_argument("--cpu-test", action="store_true")
    asyncio.run(serve(parser.parse_args()))
