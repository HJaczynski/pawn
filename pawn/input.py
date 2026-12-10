"""Bounded host prefetch and asynchronous CUDA transfer of complete logical batches."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import torch

from pawn.data import FIELDS


def host_batch(data, pin=False):
    result = []
    for key in FIELDS:
        dtype = np.int64 if key in ("boards", "aux", "pol_idx") else np.float32
        array = np.ascontiguousarray(data[key], dtype=dtype)
        if key == "pol_idx":
            array = array.copy()
            array[array == 65535] = 0
        tensor = torch.from_numpy(array)
        result.append(tensor.pin_memory() if pin else tensor)
    return tuple(result)


@contextmanager
def prefetched_batches(source, device, depth=3):
    """One host worker; at most depth batches queued and two batches on the GPU."""
    iterator = iter(source)

    def prepare_next():
        data = next(iterator, None)
        return None if data is None else host_batch(data, pin=device.type == "cuda")

    def host_iterator(executor):
        pending = deque(executor.submit(prepare_next) for _ in range(depth))
        while pending:
            result = pending.popleft().result()
            if result is None:
                break
            pending.append(executor.submit(prepare_next))
            yield result

    def device_iterator(host):
        if device.type != "cuda":
            yield from host
            return
        stream = torch.cuda.Stream(device=device)

        def transfer():
            inputs = next(host, None)
            if inputs is None:
                return None
            with torch.cuda.stream(stream):
                return tuple(tensor.to(device, non_blocking=True) for tensor in inputs)

        pending = transfer()
        while pending is not None:
            current_stream = torch.cuda.current_stream(device)
            current_stream.wait_stream(stream)
            current = pending
            for tensor in current:
                tensor.record_stream(current_stream)
            pending = transfer()
            yield current

    if depth < 1:
        raise ValueError("Prefetch depth must be positive")
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pawn-input") as executor:
        host = host_iterator(executor)
        device_batches = device_iterator(host)
        try:
            yield device_batches
        finally:
            device_batches.close()
            host.close()
