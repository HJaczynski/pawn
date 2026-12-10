"""Train Pawn on CUDA with sequential prefetch, CUDA graphs, and resumable state.

    uv run --extra cuda train.py --device cuda --name pawn1m_90m
    uv run --extra cuda train.py --resume checkpoints/pawn1m_90m.last.pt
"""

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

from pawn.data import FIELDS, load_split
from pawn.engine import Engine, puzzle_accuracy
from pawn.input import host_batch, prefetched_batches
from pawn.model import Config, Pawn, count_params, resolve_device, save
from pawn.packed import PackedDataset
from pawn.training import EXECUTION_MODES, Trainer, losses, make_optimizers

PAD = 65535


def batch(data, idx, device):
    tensors = host_batch({key: data[key][idx] for key in FIELDS}, pin=device.type == "cuda")
    return tuple(tensor.to(device, non_blocking=True) for tensor in tensors)


def lr_factor(step, steps, warmup, decay_frac):
    decay_start = min(steps, max(1, int(steps * (1 - decay_frac))))
    warmup = min(warmup, decay_start)
    if step < warmup:
        return (step + 1) / warmup
    if step >= decay_start:
        return (steps - step) / (steps - decay_start)
    return 1.0


class ShuffledIndices:
    def __init__(self, size, seed):
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.perm = np.arange(size, dtype=np.int32 if size <= np.iinfo(np.int32).max else np.int64)
        self.rng.shuffle(self.perm)
        self.pos = 0

    def seek(self, count):
        """Reconstruct order from the seed without serializing a huge permutation."""
        while count >= self.size:
            self.rng.shuffle(self.perm)
            count -= self.size
        self.pos = count

    def take(self, count):
        parts = []
        while count:
            if self.pos == self.size:
                self.rng.shuffle(self.perm)
                self.pos = 0
            n = min(count, self.size - self.pos)
            parts.append(self.perm[self.pos:self.pos + n].copy())
            self.pos += n
            count -= n
        return np.concatenate(parts)


def random_batches(data, batch_size, start, stop, seed):
    sampler = ShuffledIndices(len(data["value"]), seed)
    sampler.seek(start)
    while start < stop:
        count = min(batch_size, stop - start)
        indices = np.sort(sampler.take(count))
        yield {key: data[key][indices] for key in FIELDS}
        start += count


def open_training_data(directory):
    directory = Path(directory)
    if (directory / "packed.json").exists():
        data = PackedDataset(directory)
        return data, len(data), data.metadata["sha256"]
    paths = sorted(directory.glob("train_*.npz"))
    data = load_split(paths)
    identity = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    fingerprint = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return data, len(data["value"]), fingerprint


@torch.inference_mode()
def evaluate(model, data, batch_size, device):
    was_training = model.training
    model.eval()
    total = torch.zeros(3, device=device)
    size = len(data["value"])
    try:
        for i in range(0, size, batch_size):
            end = min(i + batch_size, size)
            total += torch.stack(losses(model, *batch(data, slice(i, end), device))) * (end - i)
        return (total / size).cpu().numpy()
    finally:
        model.train(was_training)


def save_training(path, model, optimizers, args, step, seen, best_val, signature, elapsed):
    state = {
        "version": 1, "model": model.state_dict(), "config": asdict(model.cfg),
        "optimizers": [opt.state_dict() for opt in optimizers], "args": vars(args).copy(),
        "step": step, "seen": seen, "best_val": best_val, "data_signature": signature,
        "elapsed_seconds": elapsed, "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
    }
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="pawn1m_90m")
    ap.add_argument("--data", default="data/evals_90m")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    ap.add_argument("--positions", type=int, default=90_000_000, help="total training samples seen")
    ap.add_argument("--batch", type=int, default=1024, help="effective batch per optimizer update")
    ap.add_argument("--micro-batch", type=int, default=1024)
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--execution", choices=("auto",) + EXECUTION_MODES, default="auto")
    ap.add_argument("--optimizer", choices=("batched", "standard"), default="batched")
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--block-size", type=int, default=262144)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--skip-puzzles", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--output", default="checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--mlp-mult", type=float, default=2.0, help="SwiGLU hidden width as a multiple of --dim")
    ap.add_argument("--value-dim", type=int, default=8, help="per-square channels feeding the value head")
    ap.add_argument("--gab-relative", action="store_true", help="225 offset templates instead of 64x64 square pairs")
    ap.add_argument("--unique-layers", type=int, default=0, help="share this many blocks across all layers (0: none)")
    ap.add_argument("--resume", help="a .last.pt training checkpoint")
    ap.add_argument("--stop-after", type=int, help="save and stop after this many additional updates")
    return ap


def main():
    ap = parser()
    args = ap.parse_args()
    resumed = None
    if args.resume:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resumed.get("version") != 1:
            ap.error("Unsupported training checkpoint version")
        explicit = {x.split("=")[0][2:].replace("-", "_") for x in sys.argv[1:] if x.startswith("--")}
        for key, value in resumed["args"].items():
            if key not in explicit and key not in ("resume", "stop_after"):
                setattr(args, key, value)
        protected = ("positions", "batch", "seed", "block_size", "optimizer", "warmup",
                     "decay_frac", "muon_lr", "adam_lr", "value_weight", "dim", "layers", "heads", "no_gab",
                     "mlp_mult", "value_dim", "gab_relative", "unique_layers")
        for key in protected:
            if getattr(args, key) != resumed["args"].get(key, ap.get_default(key)):
                ap.error(f"--{key.replace('_', '-')} must match the resumed training recipe")
    for key in ("positions", "batch", "micro_batch", "eval_batch", "eval_every", "save_every",
                "puzzles_every", "log_every", "prefetch", "threads", "block_size"):
        if getattr(args, key) <= 0:
            ap.error(f"--{key.replace('_', '-')} must be positive")
    if args.stop_after is not None and args.stop_after <= 0:
        ap.error("--stop-after must be positive")
    if args.warmup < 0 or not 0 <= args.decay_frac <= 1:
        ap.error("warmup must be nonnegative and decay-frac must be in [0, 1]")
    if Path(args.name).name != args.name:
        ap.error("--name must be a filename; use --output for the directory")
    args.data = str(Path(args.data).resolve())
    args.output = str(Path(args.output).resolve())
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    if device.type not in ("cuda", "cpu"):
        ap.error("training supports cpu or cuda")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.precision == "bf16" and not bf16:
        ap.error("bf16 requires CUDA BF16 support; use fp32")
    dtype = torch.bfloat16 if args.precision != "fp32" and bf16 else torch.float32
    torch.manual_seed(args.seed)
    try:
        cfg = Config(dim=args.dim, layers=args.layers, heads=args.heads, gab=not args.no_gab,
                     mlp_mult=args.mlp_mult, value_dim=args.value_dim, gab_relative=args.gab_relative,
                     unique_layers=args.unique_layers)
    except ValueError as error:
        ap.error(str(error))
    model = Pawn(cfg).to(device)
    model.compute_dtype = dtype
    optimizers = make_optimizers(model, args.muon_lr, args.adam_lr, batched=args.optimizer == "batched")
    train, n_train, signature = open_training_data(args.data)
    if resumed and resumed["data_signature"] != signature:
        ap.error("Dataset does not match the resume checkpoint")
    # Validation is only about 10 MB; keep it in RAM rather than rereading scattered fields.
    with np.load(Path(args.data) / "val.npz") as archive:
        val = {key: archive[key] for key in FIELDS}
    if not len(val["value"]):
        ap.error("Validation dataset is empty")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = str(output / args.name)
    if not resumed and (Path(checkpoint + ".last.pt").exists() or Path(checkpoint + ".safetensors").exists()):
        ap.error("Checkpoint already exists. Use --resume or a new --name.")
    seen = start_step = 0
    best_val = float("inf")
    prior_elapsed = 0.
    if resumed:
        model.load_state_dict(resumed["model"])
        for opt, state in zip(optimizers, resumed["optimizers"]):
            opt.load_state_dict(state)
        seen, start_step = resumed["seen"], resumed["step"]
        best_val, prior_elapsed = resumed["best_val"], resumed["elapsed_seconds"]
        torch.set_rng_state(resumed["rng_cpu"])
        if device.type == "cuda" and resumed["rng_cuda"]:
            torch.cuda.set_rng_state_all(resumed["rng_cuda"])
        print(f"Resumed step {start_step}, samples seen {seen:,}", flush=True)
    if seen >= args.positions:
        print("Training target is already complete.", flush=True)
        return
    steps = math.ceil(args.positions / args.batch)
    final_step = min(steps, start_step + args.stop_after) if args.stop_after else steps
    stop_seen = min(args.positions, final_step * args.batch)
    source = (train.batches(args.batch, seen, stop_seen, args.seed, args.block_size)
              if isinstance(train, PackedDataset)
              else random_batches(train, args.batch, seen, stop_seen, args.seed))
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{args.name}: {count_params(model):,} params {asdict(cfg)}", flush=True)
    print(f"device={device} ({hardware}), body={dtype}, heads/parameters=float32, "
          f"batch={args.batch}, micro-batch={args.micro_batch}", flush=True)
    print(f"train {n_train:,}, val {len(val['value']):,}, "
          f"loader={'packed sequential' if isinstance(train, PackedDataset) else 'random NPZ'}, "
          f"prefetch={args.prefetch}, optimizer={args.optimizer}", flush=True)
    do_puzzles = not args.skip_puzzles and Path(args.puzzles).is_file()
    if not args.skip_puzzles and not do_puzzles:
        print(f"Puzzle scoring skipped: {args.puzzles} does not exist.", flush=True)
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("Stop requested; saving after the current update.", flush=True)

    old_handler = signal.signal(signal.SIGINT, request_stop)
    model.train()
    trainer = Trainer(model, optimizers, args.micro_batch, args.value_weight, args.execution)
    running = torch.zeros(3, device=device)
    run_samples = 0
    started = t0 = time.monotonic()
    initial_seen = seen
    last_log_seen, last_log_time = seen, t0
    it = start_step
    try:
        with prefetched_batches(source, device, args.prefetch) as batches, open(checkpoint + ".log.jsonl", "a", encoding="utf-8") as log:
            for it, inputs in enumerate(batches, start=start_step + 1):
                size = len(inputs[0])
                first = trainer.runner is None
                if first:
                    print(f"Preparing execution mode: {args.execution}", flush=True)
                    trainer.prepare(inputs)
                    print(f"Execution mode: {trainer.mode}", flush=True)
                factor = lr_factor(it - 1, steps, args.warmup, args.decay_frac)
                for opt, base in zip(optimizers, (args.muon_lr, args.adam_lr)):
                    for group in opt.param_groups:
                        group["lr"] = base * factor
                total = trainer(inputs)
                seen += size
                if first:
                    # Exclude one-time graph capture/compilation from throughput.
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = last_log_time = time.monotonic()
                    initial_seen = last_log_seen = seen
                running += total * size
                run_samples += size
                ending = stop_requested or it == final_step
                should_eval = it % args.eval_every == 0 or ending
                if it % args.log_every == 0 or should_eval or it % args.save_every == 0:
                    trainer.check_finite()
                if it % args.log_every == 0 or should_eval:
                    train_metrics = (running / run_samples).cpu().tolist()
                    now = time.monotonic()
                    speed = (seen - last_log_seen) / max(now - last_log_time, 1e-9)
                    average = (seen - initial_seen) / max(now - t0, 1e-9)
                    rec = {"event": "train", "step": it, "seen": seen, "train": train_metrics,
                           "positions_per_second": speed, "average_positions_per_second": average,
                           "eta_minutes": (args.positions - seen) / max(average, 1) / 60}
                    print(f"step {it}/{steps} pol {train_metrics[0]:.3f} val {train_metrics[1]:.4f} "
                          f"acc {train_metrics[2]:.3f} {speed:.0f} pos/s eta {rec['eta_minutes']:.0f}m", flush=True)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    running.zero_()
                    run_samples = 0
                    last_log_seen, last_log_time = seen, now
                if should_eval:
                    pl, vl, acc = map(float, evaluate(model, val, args.eval_batch, device))
                    if not np.isfinite([pl, vl, acc]).all():
                        raise RuntimeError("Nonfinite validation metrics; checkpoint was not saved")
                    rec = {"step": it, "seen": seen, "val_pol": pl, "val_value": vl, "val_acc": acc,
                           "train": train_metrics, "device": str(device), "precision": str(dtype)}
                    if pl < best_val:
                        best_val = pl
                        save(model, checkpoint + "_best")
                    save(model, checkpoint)
                    print("EVAL", json.dumps(rec), flush=True)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                if it % args.save_every == 0 or should_eval:
                    save_training(checkpoint + ".last.pt", model, optimizers, args, it, seen, best_val,
                                  signature, prior_elapsed + time.monotonic() - started)
                if do_puzzles and not stop_requested and (it % args.puzzles_every == 0 or it == steps):
                    model.eval()
                    score, bands = puzzle_accuracy(Engine(model, batch=args.eval_batch), path=args.puzzles,
                                                   limit=None if it == steps else 1000)
                    model.train()
                    rec = {"step": it, "seen": seen, "puzzles": score, "puzzle_bands": bands}
                    print("PUZZLES", json.dumps(rec), flush=True)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                if ending:
                    break
    finally:
        signal.signal(signal.SIGINT, old_handler)
    status = "Complete" if seen == args.positions else "Stopped"
    print(f"{status}: {seen:,}/{args.positions:,} positions. Resume state: {checkpoint}.last.pt", flush=True)


if __name__ == "__main__":
    main()
