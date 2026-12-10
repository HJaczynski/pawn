"""Measure steady-state, end-to-end CUDA training without saving model checkpoints.

    uv run --extra cuda --extra compile benchmark.py --execution compile --micro-batch 1024
"""

import argparse
import json
from pathlib import Path
import time

import torch

from pawn.input import prefetched_batches
from pawn.model import Config, Pawn, resolve_device
from pawn.packed import PackedDataset
from pawn.training import EXECUTION_MODES, Trainer, make_optimizers
from train import open_training_data, random_batches


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/evals_90m")
    ap.add_argument("--execution", choices=("auto",) + EXECUTION_MODES, default="auto")
    ap.add_argument("--optimizer", choices=("batched", "standard"), default="batched")
    ap.add_argument("--micro-batch", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--output", default="results/speed.jsonl")
    args = ap.parse_args()
    if min(args.micro_batch, args.batch, args.steps) < 1 or args.warmup < 1:
        ap.error("batch sizes, steps, and warmup must be positive")
    torch.set_num_threads(2)
    device = resolve_device("cuda")
    torch.manual_seed(0)
    model = Pawn(Config()).to(device)
    model.compute_dtype = torch.bfloat16
    optimizers = make_optimizers(model, .02, .003, batched=args.optimizer == "batched")
    trainer = Trainer(model, optimizers, args.micro_batch, 0.5, args.execution)
    data, size, _ = open_training_data(args.data)
    stop = (args.steps + args.warmup) * args.batch
    source = (data.batches(args.batch, 0, stop) if isinstance(data, PackedDataset)
              else random_batches(data, args.batch, 0, stop, 0))
    started = time.monotonic()
    with prefetched_batches(source, device) as batches:
        for i, inputs in enumerate(batches):
            total = trainer(inputs)
            if i + 1 == args.warmup:
                torch.cuda.synchronize()
                trainer.check_finite()
                warmup_seconds = time.monotonic() - started
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
            if i + 1 == args.warmup + args.steps:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - started
                trainer.check_finite()
                measured_loss = total.cpu().tolist()
                break
    result = {"dataset": args.data, "dataset_positions": size, "execution": trainer.mode,
              "optimizer": args.optimizer, "micro_batch": args.micro_batch, "batch": args.batch,
              "steps": args.steps, "warmup_seconds": warmup_seconds, "seconds": elapsed,
              "positions_per_second": args.steps * args.batch / elapsed,
              "estimated_90m_training_hours": 90_000_000 * elapsed / (args.steps * args.batch) / 3600,
              "peak_GPU_MiB": torch.cuda.max_memory_allocated() / 2**20, "last_losses": measured_loss,
              "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "note": "Includes data loading, transfer, forward/backward, nonfinite flag and optimizer; "
                      "excludes validation/puzzles/checkpoints."}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
