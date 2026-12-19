"""Measure mHC routing on synthetic BF16 activations and fixed FP32 weights."""

import argparse
import importlib.util
import json
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path)
parser.add_argument("candidate", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.upstream.resolve()))
baseline = importlib.import_module("deepinfer_mac.model.model")

path = args.candidate.resolve() / "deepinfer_mac/model/model.py"
loader = importlib.util.spec_from_file_location("deepinfer_mac.model.patched_hc", path)
candidate = importlib.util.module_from_spec(loader)
sys.modules[loader.name] = candidate
loader.loader.exec_module(candidate)
assert (
    mx.device_info()["device_name"] == "Apple M5 Pro" and mx.default_device() == mx.gpu
)
assert (
    Path(baseline.__file__).resolve()
    == args.upstream.resolve() / "deepinfer_mac/model/model.py"
)


def emit(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def as_numpy(arrays):
    mx.eval(*arrays)
    return [np.asarray(a).copy() for a in arrays]


def compare(got, want):
    diff = []
    for x, y in zip(got, want, strict=True):
        assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        bad = ~np.isclose(x, y, atol=1e-7, rtol=1e-6)
        rows = np.flatnonzero(bad.reshape(len(x), -1).any(axis=1))
        diff.append(
            [
                len(rows),
                int(rows[0]) if len(rows) else -1,
                float(np.abs(x - y).max()),
            ]
        )
    return diff


def inputs(n, d):
    x = mx.random.normal((n, 4, d), key=mx.random.key(21)).astype(mx.bfloat16)
    fn = mx.random.normal((24, d * 4), key=mx.random.key(7)) * 0.02
    scale = mx.array([0.2, 0.2, 0.3])
    base = mx.random.normal((24,), key=mx.random.key(1)) * 0.1
    eps = mx.array(1e-6)
    mx.eval(x, fn, scale, base, eps)
    return x, fn, scale, base, eps


def measure(n, d, stage, lengths=None):
    x, fn, scale, base, eps = inputs(n, d)
    block = SimpleNamespace(
        a=SimpleNamespace(norm_eps=1e-6),
        hc={"attn_fn": fn, "attn_scale": scale, "attn_base": base},
    )
    functions = [baseline.Block.hc_mixes, candidate.Block.hc_mixes]
    if lengths is None:
        if stage == "decode":
            functions[1] = partial(functions[1], decode=True)
            single = [baseline._hc_mixes_c(r[None], fn, scale, base, eps) for r in x]
            want = as_numpy(
                [mx.concatenate(parts) for parts in zip(*single, strict=True)]
            )
        else:
            want = as_numpy(baseline._hc_mixes_c(x, fn, scale, base, eps))
    else:
        # Use the same independent reference for A and B. Decode short
        # requests one token at a time. Run each longer request on its own.
        independent = []
        for part in mx.split(x, np.cumsum(lengths)[:-1].tolist(), axis=0):
            chunks = [row[None] for row in part] if len(part) <= 32 else [part]
            for chunk in chunks:
                out = baseline._hc_mixes_c(chunk, fn, scale, base, eps)
                independent.append(as_numpy(out))
        want = [np.concatenate(parts) for parts in zip(*independent, strict=True)]
        functions[1] = partial(functions[1], prompt_lengths=tuple(lengths))
    readings = {}
    for tag, operation in zip("AB", functions, strict=True):
        mx.synchronize()
        mx.reset_peak_memory()
        initial = mx.get_active_memory()
        values = operation(block, x, "attn")
        actual = as_numpy(values)
        readings[tag] = {
            "errors": compare(actual, want),
            "peak_delta": mx.get_peak_memory() - initial,
        }
        del values
    emit(kind=stage, n=n, d=d, lengths=lengths, **readings)
    timed_layout = lengths in ([5, 16, 60, 2, 90], [4096, 4096], [16] * 9, [33] * 32)
    if (
        d == 5120
        and stage != "control"
        and (
            timed_layout
            or (lengths is None and n in (1, 4, 16, 32, 64, 128, 512, 2048, 8195))
        )
    ):
        count = 32 if n <= 32 else (8 if n < 2000 else 2)
        for i in range(8):
            for k in [0, 1] if i % 2 == 0 else [1, 0]:
                mx.synchronize()
                begin = time.perf_counter_ns()
                for _ in range(count):
                    vals = functions[k](block, x, "attn")
                    mx.async_eval(*vals)
                mx.synchronize()
                elapsed = time.perf_counter_ns() - begin
                emit(
                    kind="timing",
                    lengths=lengths,
                    n=n,
                    d=d,
                    repeats=count,
                    arm="AB"[k],
                    pair=i + 1,
                    ns=elapsed,
                )
    mx.clear_cache()


for d in (64, 256, 1024, 5120):
    for n in (1, 2, 3, 4, 8, 12, 16, 24, 31, 32, 33, 64, 128, 512, 2048):
        measure(n, d, "decode")
    for n in (33, 64):
        measure(n, d, "control")
for n in (
    8192,
    8193,
    8195,
    8207,
    8208,
    8209,
    8224,
    8225,
    8256,
    9215,
    10239,
    10241,
    16387,
):
    measure(n, 64, "prefill")
for d in (128, 256, 512, 1024, 5120):
    measure(8195, d, "prefill")

for d in (64, 128, 256, 1024, 2048, 5120):
    for lengths in (
        [5, 6, 8, 11, 16, 23],
        [8, 24, 12],
        [32, 32],
        [1, 33],
        [5, 33],
        [32, 33],
        [5, 16, 60, 2, 90],
        [41, 50],
        [111, 113, 1],
        [129, 1, 4, 11],
        [16] * 9,
        [33] * 15,
        [33] * 32,
        [33, 68, 131, 129],
        [40, 404, 522, 856],
        [122, 333, 513],
        [33, 805, 1094, 1111],
        [64] * 17,
        [400, 4, 118, 628],
        [2001, 32, 1456, 921],
        [1000, 2000, 3800, 32, 1],
        [1024, 1024, 2048, 2048, 2049],
        [4096, 4096],
        [31, 200, 3100, 700, 5120, 4],
    ):
        measure(sum(lengths), d, "layout", lengths)

for d in (
    64,
    128,
    256,
    384,
    512,
    640,
    768,
    896,
    1024,
    1152,
    1280,
    1408,
    1536,
    1792,
    2048,
    2560,
    3072,
    4096,
    5120,
):
    for lengths in (
        [33, 33],
        [50, 50],
        [64, 64],
        [85, 45],
        [110, 160],
        [213, 312],
        [250] * 3,
        [512, 512],
        [512, 513],
        [900, 500],
        [1024, 1024],
        [1240, 804],
        [1512, 512],
        [1800, 248],
        [100] * 20,
        [33] * 62,
    ):
        measure(sum(lengths), d, "layout", lengths)
