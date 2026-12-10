"""Stream Lichess evaluations into training shards, with bounded memory and resume.

    uv run --extra cuda --extra data download_data.py --positions 180000000

Resume replays/decompresses the source up to the last saved shard, then continues.
Only prepared arrays are stored; the large raw database is never written to disk.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import time
import urllib.request

import numpy as np
import zstandard

from prep import chunks, init_worker, parse, puzzle_keys

SOURCE = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
PUZZLES = "https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
FIELDS = ("boards", "aux", "pol_idx", "pol_p", "value")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def source_stream(source):
    if source.startswith(("https://", "http://")):
        raw = urllib.request.urlopen(source, timeout=120)
        identity = {"url": source, "etag": raw.headers.get("ETag"),
                    "last_modified": raw.headers.get("Last-Modified")}
    else:
        raw = open(source, "rb")
        stat = Path(source).stat()
        identity = {"path": str(Path(source).resolve()), "size": stat.st_size, "mtime": stat.st_mtime}
    with raw:
        with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8") as stream:
                yield stream, identity


def bounded_results(pool, stream, workers):
    """Avoid Pool.imap reading and queuing an entire internet stream in RAM."""
    pending = deque()
    source = iter(chunks(stream, 20_000))
    for lines in itertools.islice(source, workers * 2):
        pending.append((len(lines), pool.submit(parse, lines)))
    while pending:
        count, result = pending.popleft()
        yield count, result.result()
        lines = next(source, None)
        if lines is not None:
            pending.append((len(lines), pool.submit(parse, lines)))


def prepare(args):
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    puzzles = Path(args.puzzles)
    if not puzzles.exists():
        puzzles.parent.mkdir(parents=True, exist_ok=True)
        temporary = puzzles.with_suffix(".csv.part")
        urllib.request.urlretrieve(PUZZLES, temporary)
        temporary.replace(puzzles)
    puzzle_hash = hashlib.sha256(puzzles.read_bytes()).hexdigest()
    keys = puzzle_keys(str(puzzles))
    print(f"Excluding {len(keys):,} puzzle positions; workers={args.workers}", flush=True)
    manifest_path = output / "download.json"
    state = {"target": args.positions, "train_positions": 0, "source_lines": 0,
             "validation_positions": 0, "shards": [], "puzzles_sha256": puzzle_hash, "complete": False}
    if manifest_path.exists():
        state = json.loads(manifest_path.read_text(encoding="utf-8"))
        if state["target"] != args.positions or state["puzzles_sha256"] != puzzle_hash:
            raise ValueError("The target or puzzles differ from the saved download. Use a new --out directory.")
        for shard in state["shards"]:
            if not (output / shard["name"]).exists():
                raise FileNotFoundError(output / shard["name"])
        if state["complete"]:
            print(f"Already complete: {state['train_positions']:,} training positions", flush=True)
            return
        if state["validation_positions"] and not (output / "val.npz").exists():
            raise FileNotFoundError(output / "val.npz")
    elif any(output.glob("*.npz")):
        raise FileExistsError("Output contains shards without download.json; use a new --out directory.")

    with source_stream(args.source) as (stream, identity):
        if "source" in state and state["source"] != identity:
            raise ValueError("Source database changed since the saved download; use a new --out directory.")
        state["source"] = identity
        write_json(manifest_path, state)
        if state["source_lines"]:
            print(f"Replaying {state['source_lines']:,} source lines to resume saved shards...", flush=True)
            skipped = sum(1 for _ in itertools.islice(stream, state["source_lines"]))
            if skipped != state["source_lines"]:
                raise RuntimeError("Source ended before the resume point")
        consumed = state["source_lines"]
        start = time.monotonic()
        initial = state["train_positions"]
        last_report = start
        parts, buffered = [], 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(keys,)) as pool:
            for count, result in bounded_results(pool, stream, args.workers):
                consumed += count
                parts.append(result)
                buffered += len(result[0])
                validation = not state["validation_positions"]
                remaining = args.positions - state["train_positions"]
                target = args.val if validation else min(args.shard, remaining)
                if buffered >= target:
                    # Preserve the original prep.py validation/shard boundaries; cap the final training shard.
                    keep = buffered if validation else min(buffered, remaining)
                    arrays = {key: np.concatenate(values)[:keep] for key, values in zip(FIELDS, zip(*parts))}
                    name = "val.npz" if validation else f"train_{len(state['shards']):03d}.npz"
                    temporary = output / (name + ".part")
                    with temporary.open("wb") as handle:
                        np.savez(handle, **arrays)
                    temporary.replace(output / name)
                    if validation:
                        state["validation_positions"] = keep
                    else:
                        state["train_positions"] += keep
                        state["shards"].append({"name": name, "positions": keep})
                    state["source_lines"] = consumed
                    state["complete"] = state["train_positions"] == args.positions
                    write_json(manifest_path, state)
                    parts, buffered = [], 0
                    del arrays
                    print(f"Saved {name}: {keep:,}; train={state['train_positions']:,}/{args.positions:,}", flush=True)
                    if state["complete"]:
                        break
                now = time.monotonic()
                if now - last_report >= 30:
                    done = state["train_positions"] - initial + (buffered if not validation else 0)
                    speed = done / max(now - start, 1)
                    progress = {"train_saved": state["train_positions"], "buffered": buffered,
                                "target": args.positions, "source_lines": consumed,
                                "positions_per_second": round(speed),
                                "eta_minutes": round((args.positions - initial - done) / max(speed, 1) / 60, 1)}
                    write_json(output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
                    last_report = now
        if not state["complete"]:
            raise RuntimeError("Source ended before the requested number of training positions was prepared")
    write_json(output / "progress.json", {"complete": True, "train_saved": state["train_positions"],
                                         "validation_positions": state["validation_positions"]})
    print(f"COMPLETE: {state['train_positions']:,} training positions, "
          f"{state['validation_positions']:,} validation positions, {len(state['shards'])} shards", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--out", default="data/evals")
    parser.add_argument("--puzzles", default="data/puzzles.csv")
    parser.add_argument("--positions", type=int, default=180_000_000)
    parser.add_argument("--shard", type=int, default=2_000_000)
    parser.add_argument("--val", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    if min(args.positions, args.shard, args.val, args.workers) <= 0:
        parser.error("positions, shard, val, and workers must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
