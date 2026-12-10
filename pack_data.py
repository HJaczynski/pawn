"""Sample and globally shuffle a compact training dataset with bounded RAM.

    uv run --extra cuda pack_data.py --positions 90000000

The originals and validation split are preserved. Random buckets followed by an
independent shuffle within each bucket produce a globally shuffled sample.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from pawn.data import FIELDS, map_shard
from pawn.packed import RECORD_DTYPE


def prepare(source, output, positions, seed=0, buckets=64, chunk_size=262144):
    source, output = Path(source), Path(output)
    paths = sorted(source.glob("train_*.npz"))
    if not paths or not (source / "val.npz").exists():
        raise FileNotFoundError("Source needs train_*.npz and val.npz")
    if min(positions, buckets, chunk_size) <= 0:
        raise ValueError("positions, buckets and chunk_size must be positive")
    identity = [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest_path = output / "packed.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (existing.get("complete") and existing["positions"] == positions and existing["seed"] == seed
                and existing["source_fingerprint"] == fingerprint):
            if (output / "train.bin").stat().st_size != positions * RECORD_DTYPE.itemsize:
                raise ValueError("Existing cache has the wrong size")
            print(f"Already prepared: {positions:,} positions in {output}", flush=True)
            return existing
        raise FileExistsError("Output already contains a different dataset; choose a new --out directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output is not empty; choose a new --out directory")
    sizes = []
    for path in paths:
        arrays = map_shard(path)
        sizes.append(len(arrays["value"]))
        del arrays
    total = sum(sizes)
    if positions > total:
        raise ValueError(f"Requested {positions:,} positions but source has {total:,}")
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < positions * RECORD_DTYPE.itemsize * 2 + 100_000_000:
        raise OSError("Insufficient space for output and temporary shuffle buckets")
    rng = np.random.default_rng(seed)
    temporary_paths = [output / f"bucket_{i:03}.tmp" for i in range(buckets)]
    remaining, needed = total, positions
    counts = []
    started = time.monotonic()
    with ExitStack() as stack:
        handles = [stack.enter_context(path.open("wb")) for path in temporary_paths]
        for path, size in zip(paths, sizes):
            arrays = map_shard(path)
            selected = 0
            for begin in range(0, size, chunk_size):
                n = min(chunk_size, size - begin)
                # Hypergeometric allocation gives an exact uniform sample without replacement.
                k = int(rng.hypergeometric(needed, remaining - needed, n))
                indices = np.sort(rng.choice(n, k, replace=False)) + begin
                records = np.empty(k, dtype=RECORD_DTYPE)
                for key in FIELDS:
                    records[key] = arrays[key][indices]
                ids = rng.integers(buckets, size=k)
                order = np.argsort(ids, kind="stable")
                sorted_records = records[order]
                counts_per_bucket = np.bincount(ids, minlength=buckets)
                offset = 0
                for handle, count in zip(handles, counts_per_bucket):
                    if count:
                        handle.write(sorted_records[offset:offset + count].tobytes())
                    offset += count
                remaining -= n
                needed -= k
                selected += k
            del arrays
            counts.append({"name": path.name, "available": size, "selected": selected})
            print(f"Sampled {path.name}: {selected:,}; total {positions - needed:,}/{positions:,}", flush=True)
    assert needed == 0
    digest = hashlib.sha256()
    written = 0
    with (output / "train.bin.part").open("wb") as handle:
        for i, path in enumerate(temporary_paths):
            records = np.fromfile(path, dtype=RECORD_DTYPE)
            rng.shuffle(records)
            payload = records.tobytes()
            handle.write(payload)
            digest.update(payload)
            written += len(records)
            del records, payload
            path.unlink()  # Only the specific temporary file created above.
            if (i + 1) % 8 == 0 or i + 1 == buckets:
                print(f"Shuffled {i + 1}/{buckets} buckets: {written:,} positions", flush=True)
    assert written == positions
    (output / "train.bin.part").replace(output / "train.bin")
    shutil.copyfile(source / "val.npz", output / "val.npz")
    manifest = {"version": 1, "complete": True, "positions": positions, "seed": seed,
                "record_bytes": RECORD_DTYPE.itemsize, "source_positions": total,
                "source_fingerprint": fingerprint, "source_shards": counts,
                "sha256": digest.hexdigest(), "seconds": round(time.monotonic() - started, 2)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"COMPLETE: {positions:,} shuffled positions in {output} ({manifest['seconds']:.1f}s)", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/evals")
    parser.add_argument("--out", default="data/evals_90m")
    parser.add_argument("--positions", type=int, default=90_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--buckets", type=int, default=64)
    args = parser.parse_args()
    prepare(args.source, args.out, args.positions, args.seed, args.buckets)


if __name__ == "__main__":
    main()
