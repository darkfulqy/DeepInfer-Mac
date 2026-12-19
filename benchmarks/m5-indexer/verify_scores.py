"""Check complete BF16 score buffers before Top-K, with real and synthetic inputs."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "experiments").is_dir():
    ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from deepinfer_mac.model import flash_indexer_mlx as ix  # noqa: E402
from dosa_captured_ab import CAPTURES  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402


def check(q, weights, keys, **metadata):
    with patch.dict(os.environ, DEEPINFER_M5_DENSE="0"):
        expected = ix._dense_slc_scores(q, weights, keys)
        mx.eval(expected)
    profile = {}
    with patch.dict(os.environ, DEEPINFER_M5_DENSE="1"):
        actual = ix._dense_slc_scores(q, weights, keys, profile=profile)
        mx.eval(actual)
    assert profile.get("m5_dense_rows") == len(q)
    mismatches = int(mx.sum(expected.view(mx.uint16) != actual.view(mx.uint16)).item())
    print(json.dumps(dict(**metadata, score_words=actual.size, bit_mismatches=mismatches)))
    assert not mismatches


def random_bf16(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def main():
    if not ix._on_m5_gpu():
        raise SystemExit("Verification needs an M5 GPU")
    mx.set_cache_limit(512 << 20)
    with TemporaryDirectory() as tmp:
        unpack(DEFAULT, Path(tmp))
        for name in CAPTURES:
            with np.load(Path(tmp) / name, allow_pickle=False) as raw:
                q, weights, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
                stop = int(raw["visible"][-1])
            check(q, weights, keys[:stop], sample=name)

    mx.random.seed(3489)
    for tail in range(32):
        width = 16384 + tail
        rows = 16 + tail
        q, weights = random_bf16(rows, 32, 128), random_bf16(rows, 32)
        keys = random_bf16(width + 1, 128)[1:]
        check(q, weights, keys, tail=tail, rows=rows)


if __name__ == "__main__":
    main()
