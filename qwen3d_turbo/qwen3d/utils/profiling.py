"""Opt-in profiling ranges. Never synchronize CUDA inside a component range.

QWEN3D_PROFILE=1 enables NVTX and PyTorch record_function ranges.
QWEN3D_PROFILE_DETAIL=1 additionally enables per-layer ranges.
QWEN3D_PROFILE_LOG=/path/ranges enables per-process JSONL allocator samples.
Host duration is enqueue/CPU time, NOT GPU execution time. Use the trace for that.
"""

import contextlib
import functools
import json
import os
import threading
import time

import torch


def enabled():
    return os.environ.get("QWEN3D_PROFILE", "0") == "1"


def memory_state():
    if not torch.cuda.is_initialized():
        return {}
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes_since_reset": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes_since_reset": torch.cuda.max_memory_reserved(),
    }


def write_event(event):
    path = os.environ.get("QWEN3D_PROFILE_LOG")
    if path:
        # Separate files avoid interleaved writes from dataloader workers.
        with open(f"{path}.{os.getpid()}.jsonl", "a") as stream:
            stream.write(json.dumps({"pid": os.getpid(), "tid": threading.get_ident(), **event}) + "\n")


@contextlib.contextmanager
def stage(name, detail=False):
    if not enabled() or (detail and os.environ.get("QWEN3D_PROFILE_DETAIL") != "1"):
        yield
        return
    name = "qwen3d/" + name
    log = bool(os.environ.get("QWEN3D_PROFILE_LOG"))
    start = time.perf_counter_ns()
    before = memory_state() if log else None
    nvtx = torch.cuda.is_initialized()
    if nvtx:
        torch.cuda.nvtx.range_push(name)
    status = "ok"
    try:
        with torch.profiler.record_function(name):
            yield
    except BaseException:
        status = "error"
        raise
    finally:
        if nvtx:
            torch.cuda.nvtx.range_pop()
        if log:
            write_event({
                "kind": "range", "name": name, "start_ns": start,
                "host_duration_ns": time.perf_counter_ns() - start,
                "status": status, "memory_before": before, "memory_after": memory_state(),
            })


def profiled(name=None, *, detail=False):
    def decorate(fn):
        label = name or fn.__qualname__

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            with stage(label, detail=detail):
                return fn(*args, **kwargs)

        return wrapped
    return decorate
