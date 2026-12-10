"""Read uncompressed prep.py NPZ shards without loading the dataset into RAM."""

import struct
import zipfile

import numpy as np

FIELDS = ("boards", "aux", "pol_idx", "pol_p", "value")


def map_shard(path):
    arrays = {}
    with zipfile.ZipFile(path) as archive, open(path, "rb") as handle:
        for key in FIELDS:
            entry = archive.getinfo(key + ".npy")
            if entry.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path}: compressed NPZ is not supported; use np.savez as in prep.py")
            # Local ZIP headers can have different extra fields from the central directory.
            handle.seek(entry.header_offset + 26)
            name_size, extra_size = struct.unpack("<HH", handle.read(4))
            handle.seek(entry.header_offset + 30 + name_size + extra_size)
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                raise ValueError(f"{path}: unsupported NPY version {version}")
            if dtype.hasobject:
                raise ValueError(f"{path}: object arrays are not supported")
            if np.prod(shape) == 0:
                arrays[key] = np.empty(shape, dtype=dtype)
            else:
                arrays[key] = np.memmap(path, dtype=dtype, mode="r", offset=handle.tell(),
                                        shape=shape, order="F" if fortran else "C")
    if len({len(array) for array in arrays.values()}) != 1:
        raise ValueError(f"{path}: arrays have inconsistent position counts")
    return arrays


class ShardedArray:
    """The indexing needed by training, backed by memory-mapped shard members."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.ends = np.cumsum([len(array) for array in arrays])
        self.starts = np.concatenate(([0], self.ends[:-1]))
        self.shape = (int(self.ends[-1]),) + arrays[0].shape[1:]
        self.dtype = arrays[0].dtype
        if any(array.shape[1:] != self.shape[1:] or array.dtype != self.dtype for array in arrays):
            raise ValueError("Shards have inconsistent shapes or dtypes")

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, indices):
        scalar = np.isscalar(indices)
        if isinstance(indices, slice):
            indices = np.arange(*indices.indices(len(self)), dtype=np.int64)
        else:
            indices = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        if indices.ndim != 1 or ((indices < 0) | (indices >= len(self))).any():
            raise IndexError("Position indices must be one-dimensional and within the dataset")
        result = np.empty((len(indices),) + self.shape[1:], dtype=self.dtype)
        shard_ids = np.searchsorted(self.ends, indices, side="right")
        for shard in np.unique(shard_ids):
            mask = shard_ids == shard
            result[mask] = self.arrays[shard][indices[mask] - self.starts[shard]]
        return result[0] if scalar else result


def load_split(paths):
    if not paths:
        raise FileNotFoundError("No training shards found. Run download_data.py or prep.py first, or set --data.")
    shards = [map_shard(path) for path in paths]
    result = {key: ShardedArray([shard[key] for shard in shards]) for key in FIELDS}
    if not len(result["value"]):
        raise ValueError(f"Empty dataset: {paths}")
    return result
