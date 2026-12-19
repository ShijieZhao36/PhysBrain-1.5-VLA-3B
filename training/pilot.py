"""Bounded DDP fit and input throughput probe. Does not produce a deployable policy."""
import argparse
from contextlib import nullcontext
import csv
import datetime as dt
import json
import os
from pathlib import Path
import random
import socket
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import Qwen3VLForConditionalGeneration
import yaml

from physbrain_vla.model import PhysBrainVLA
from training.dataset import RoboDojoDataset
from training.train import build_optimizer, collate


def controls():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('data', 'assets', 'base', 'windows', 'ids', 'output'):
        p.add_argument('--' + arg, required=True, type=Path)
    p.add_argument('--fit', type=int, default=80)
    p.add_argument('--micro', type=int, choices=(1, 2), default=2)
    p.add_argument('--warm', type=int, default=5)
    p.add_argument('--measure', type=int, default=15)
    p.add_argument('--repeats', type=int, nargs='+', default=[1, 8])
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--lr-action', type=float, default=1e-4)
    args = p.parse_args()
    if not (1 <= args.fit <= 200 and 0 < args.warm <= 20 and 1 <= args.measure <= 60
            and set(args.repeats) <= {1, 2, 4, 8} and len(args.repeats) <= 4):
        p.error('outside pilot limits')
    return args


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='milliseconds')


def worker_setup(worker):
    import pyarrow
    torch.set_num_threads(1)
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)


def stream_batches(dataset, batch, workers, rank, world):
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=42, shuffle=True)
    loader = DataLoader(dataset, sampler=sampler, batch_size=batch, num_workers=workers,
                        drop_last=True, worker_init_fn=worker_setup, collate_fn=collate)
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        yield from loader
        epoch += 1


def main():
    args = controls()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dev = torch.device('cuda', local)
    torch.set_num_threads(2)
    dist.init_process_group('nccl', timeout=dt.timedelta(minutes=8), device_id=dev)
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 16:
        raise RuntimeError('pilot requires 16 ranks')
    args.output.mkdir(parents=True, exist_ok=True)

    def log(event, **fields):
        if rank == 0:
            row = json.dumps(dict(time=now(), event=event, **fields), allow_nan=False, default=str)
            print(row, flush=True)
            with (args.output / 'events.jsonl').open('a') as f:
                f.write(row + '\n')

    def reduce(values, op=dist.ReduceOp.AVG):
        buf = torch.as_tensor(values, device=dev, dtype=torch.float64)
        dist.all_reduce(buf, op=op)
        return buf.tolist()

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    cfg = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    options = cfg['training']
    options['learning_rate']['action'] = args.lr_action
    rates = options['learning_rate']
    ids = json.loads(args.ids.read_text())
    if len(ids) != len(set(ids)) or list(args.assets.glob('*.pt')):
        raise ValueError('duplicate episode or policy weights in pilot assets')
    hosts = [None] * world
    dist.all_gather_object(hosts, [socket.gethostname(), local, torch.cuda.get_device_name(local)])
    if len(set((k, j) for k, j, _ in hosts)) != world:
        raise ValueError('GPU assignment')
    log('init', args=vars(args), hosts=hosts, world=world, torch=torch.__version__,
        code_sha=os.environ.get('PILOT_SHA'), episode_count=len(ids), lr=rates,
        sample_seed=42, precision='FP32 parameters / BF16 autocast', normalization='pilot train IDs')
    model = PhysBrainVLA(args.assets).float()
    backbone, loading = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.base), local_files_only=True, attn_implementation='sdpa', dtype=torch.float32,
        output_loading_info=True)
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if loading.get(key):
            raise RuntimeError(str(loading)[:900])
    model.qwen_vl_interface.model.load_state_dict(backbone.state_dict(), strict=True)
    del backbone
    model.gradient_checkpointing = True
    model.action_model.model.gradient_checkpointing = True
    model.to(dev)
    model.train()
    ddp = DDP(model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True,
              find_unused_parameters=True, bucket_cap_mb=64)
    optimizer = build_optimizer(model, options)
    for group in optimizer.param_groups:
        group['fused'] = True
        group['foreach'] = False
    params = list(model.parameters())
    log('loaded', strict=True, groups={g['name']: sum(p.numel() for p in g['params'])
                                        for g in optimizer.param_groups})
    torch.manual_seed(42 + rank)
    ds = RoboDojoDataset(args.data, args.assets, episode_indices=ids)
    offset = {row['episode_index']: ds.offsets[j] for j, row in enumerate(ds.episodes)}
    rows = list(csv.DictReader(args.windows.open()))
    if len(rows) != world * 2:
        raise ValueError('expected 32 fixed windows')
    fit = [ds[offset[int(r['episode_index'])] + int(r['frame_index'])] for r in rows[rank::world]]
    if any(not x['action_mask'].all() for x in fit):
        raise ValueError('fit window has padding')
    streaming = RoboDojoDataset(args.data, args.assets, episode_indices=ids,
                                augmentation=cfg['augmentation'], seed=42)
    if len(set(x['tasks'][0] for x in streaming.episodes)) != 35:
        raise ValueError('expected examples of all 35 tasks')

    @torch.no_grad()
    def evaluate(tag):
        model.eval()
        with torch.random.fork_rng(devices=[local]):
            torch.cuda.manual_seed(8213 + rank)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(fit, repeated_diffusion_steps=2)['action_loss']
            noise = torch.randn((len(fit), model.action_horizon, 14), device=dev)
            pred = model.predict_action(fit, noise)['normalized_actions']
        target = np.stack([x['action'] for x in fit])
        error = np.abs(pred - target)
        values = reduce([loss.item(), error[:, :16].mean(), error.mean()])
        metrics = dict(zip(['flow_mse', 'mae16', 'mae32'], values))
        if not np.isfinite(values).all():
            raise FloatingPointError('nonfinite fixed-window metric')
        log('fit_eval', label=tag, **metrics)
        model.train()
        return metrics

    def step(batches, repeat, lr_scale, inspect=False):
        for g in optimizer.param_groups:
            g['lr'] = rates[g['name']] * lr_scale
        optimizer.zero_grad(set_to_none=False)
        total = torch.zeros((), device=dev)
        for i, batch in enumerate(batches):
            with ddp.no_sync() if i + 1 < len(batches) else nullcontext():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = ddp(batch, repeated_diffusion_steps=repeat)['action_loss'] / len(batches)
                total += loss.detach()
                loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if inspect:
            checks = {}
            groups = {'vision': 'qwen_vl_interface.model.model.visual.',
                      'language': 'qwen_vl_interface.model.model.language_model.layers.',
                      'dit': 'action_model.model.transformer_blocks.',
                      'history': 'action_model.history_encoder.',
                      'action': 'action_model.action_decoder.'}
            for name, prefix in groups.items():
                norms = [p.grad.norm() for k, p in model.named_parameters()
                         if k.startswith(prefix) and p.grad is not None]
                checks[name] = torch.stack(norms).norm().item() if norms else 0.
            log('gradients', before_clip=grad.item(), after_clip=checks)
            if min(checks.values()) <= 0:
                raise RuntimeError(f'missing pilot gradients {checks}')
        optimizer.step()
        return reduce([total.item(), grad.item()])

    before = evaluate('initial')
    dist.barrier()
    torch.cuda.synchronize()
    fitted = []
    start = time.perf_counter()
    for n in range(1, args.fit + 1):
        batches = [fit[i:i+args.micro] for i in range(0, len(fit), args.micro)]
        loss, grad = step(batches, 1, min(1., n / 10), n == 1)
        fitted.append(loss)
        if n == 1 or n % 10 == 0 or n == args.fit:
            log('fit', step=n, recent_loss=statistics.mean(fitted[-10:]), grad=grad,
                elapsed=time.perf_counter()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    fit_seconds = time.perf_counter() - start
    after = evaluate('fit')
    log('fit_result', seconds=fit_seconds, steps=args.fit,
        global_batch=32, before=before, after=after,
        relative_drop={k: 1 - after[k]/before[k] for k in before})
    loader = stream_batches(streaming, args.micro, args.workers, rank, world)
    accum = 128 // (args.micro * world)
    results = []
    for repeat in args.repeats:
        times, waits, losses = [], [], []
        log('benchmark_start', repeat=repeat, accum=accum, global_batch=128)
        for n in range(1, args.warm + args.measure + 1):
            if n == args.warm + 1:
                dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            batches = [next(loader) for _ in range(accum)]
            wait = time.perf_counter() - start
            loss, grad = step(batches, repeat, 1.)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            elapsed, wait = reduce([elapsed, wait], dist.ReduceOp.MAX)
            if n > args.warm:
                times.append(elapsed)
                waits.append(wait)
                losses.append(loss)
            log('stream', step=n, repeat=repeat, timed=n > args.warm, seconds=elapsed,
                data_seconds=wait, loss=loss, grad=grad)
        peaks = reduce([torch.cuda.max_memory_allocated()/2**30,
                        torch.cuda.max_memory_reserved()/2**30], dist.ReduceOp.MAX)
        summary = dict(repeat=repeat, samples=128*len(times), global_batch=128,
                       steps=len(times), mean_s=statistics.mean(times), p50_s=statistics.median(times),
                       p90_s=float(np.percentile(times, 90)), chunks_per_s=128/statistics.mean(times),
                       data_wait_s=statistics.mean(waits), mean_loss=statistics.mean(losses),
                       peak_alloc_gib=peaks[0], peak_reserved_gib=peaks[1])
        results.append(summary)
        log('throughput', **summary)
    loader.close()
    dist.barrier()
    log('done', fit_before=before, fit_after=after, stream=results)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
