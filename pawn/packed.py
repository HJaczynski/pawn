"""Compact, globally shuffled records with bounded, sequential training reads."""

import json
from pathlib import Path

import numpy as np

from pawn.data import FIELDS

RECORD_DTYPE = np.dtype([
    ("boards", "u1", (64,)), ("aux", "u1", (2,)),
    ("pol_idx", "<u2", (5,)), ("pol_p", "<f2", (5,)), ("value", "<f2"),
])


class PackedDataset:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "packed.json").read_text())
        if self.metadata.get("version") != 1 or not self.metadata.get("complete"):
            raise ValueError("Packed dataset is incomplete or has an unsupported format")
        self.size = self.metadata["positions"]
        path = self.directory / "train.bin"
        if path.stat().st_size != self.size * RECORD_DTYPE.itemsize:
            raise ValueError("Packed dataset size does not match its manifest")
        self.records = np.memmap(path, mode="r", dtype=RECORD_DTYPE, shape=(self.size,))

    def __len__(self):
        return self.size

    def batches(self, batch_size, start, stop, seed=0, block_size=262144):
        """Deterministic order, including exact resume within a shuffled block or epoch.

        On-disk records are already globally shuffled. Read a small contiguous block,
        shuffle it in RAM, and prefetch batches. Later epochs also shuffle block order.
        """
        if not (batch_size > 0 and block_size > 0 and 0 <= start <= stop):
            raise ValueError("Invalid batch, block, or sample range")
        cursor = start
        pieces, buffered = [], 0
        n_blocks = (self.size + block_size - 1) // block_size
        while cursor < stop:
            epoch, offset = divmod(cursor, self.size)
            order = np.arange(n_blocks)
            if epoch:
                np.random.default_rng(np.random.SeedSequence([seed, epoch])).shuffle(order)
            lengths = np.minimum(block_size, self.size - order * block_size)
            ends = np.cumsum(lengths)
            first = int(np.searchsorted(ends, offset, side="right"))
            skip = offset - (int(ends[first - 1]) if first else 0)
            for block_id in order[first:]:
                begin = int(block_id) * block_size
                block = np.array(self.records[begin:min(begin + block_size, self.size)])
                rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(block_id), 1]))
                rng.shuffle(block)
                while skip < len(block) and cursor < stop:
                    count = min(batch_size - buffered, len(block) - skip, stop - cursor)
                    pieces.append(block[skip:skip + count])
                    buffered += count
                    skip += count
                    cursor += count
                    if buffered == batch_size or cursor == stop:
                        records = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
                        yield {key: records[key] for key in FIELDS}
                        pieces, buffered = [], 0
                skip = 0
                if cursor == stop:
                    break
