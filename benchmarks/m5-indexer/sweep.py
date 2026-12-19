"""Sweep score-kernel dimensions only. This is separate from the dispatcher replay."""

import json
import os
from pathlib import Path
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "experiments").is_dir():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from deepinfer_mac.model import flash_indexer_mlx as ix  # noqa: E402


def mpp(q, w, keys):
    # Deliberately exercise the raw kernel below the dispatch threshold as well.
    return ix._m5_dense_kernel()(
        inputs=[q, w, keys],
        grid=(((len(keys) + 31) // 32) * 32, len(q), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(len(q), len(keys))],
        output_dtypes=[mx.bfloat16],
    )[0]


def measure(q, w, keys):
    mx.eval(q, w, keys)
    arms = (ix._dense_slc_scores, mpp)
    samples = ([], [])
    results = [None, None]
    for trial in range(-1, 10):
        for arm in ((1, 0) if trial % 2 else (0, 1)):
            start = time.perf_counter()
            out = arms[arm](q, w, keys)
            mx.eval(out)
            elapsed = (time.perf_counter() - start) * 1e6
            if trial >= 0:
                samples[arm].append(elapsed)
            results[arm] = out
    before, after = map(statistics.median, samples)
    ref, got = (x.view(mx.uint16) for x in results)
    errors = int(mx.sum(ref != got).item())
    print(json.dumps(dict(rows=len(q), keys=len(keys), stock_us=before, mpp_us=after,
                          ratio=before / after, errors=errors)), flush=True)
    assert not errors


def main():
    if not ix._on_m5_gpu():
        raise SystemExit("Sweep needs an M5 GPU")
    mx.set_cache_limit(512 << 20)
    os.environ["DEEPINFER_M5_DENSE"] = "0"
    path = ROOT / "paper/logs/night18/captures/m4-layer2-524288.npz"
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
    for rows in [1, 4, 8, 16, 32, 64, 128, 256]:
        for width in [1024, 4096, 8192, 16384, 32768, 65536, 131072]:
            measure(q[:rows], w[:rows], keys[:width])


if __name__ == "__main__":
    main()
