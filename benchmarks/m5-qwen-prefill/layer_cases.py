import json
import sys
from pathlib import Path

import mlx.core as mx

candidate = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(candidate), str(candidate / "scripts")]
import qwen_slab_engine as q

# Compare the previous flattened geometry with the short-prompt path on this same device.
assert q._m5_short_prefill_limit() == 32


def make_attention(dim, head):
    nkv = dim // (2 * head) if dim > 256 else 2
    args = q.QwenArgs(
        "qwen3", 256, dim, dim, 1, dim // head, nkv, head, 1e-6, 1000000.0
    )
    d = {}
    for key, n in [("q", dim), ("k", nkv * head), ("v", nkv * head), ("o", dim)]:
        w = (mx.random.normal((n, dim)) * 0.03).astype(mx.bfloat16)
        params = mx.quantize(w, group_size=64, bits=4)
        for tag, data in zip(["weight", "scales", "biases"], params, strict=True):
            d["self_attn." + key + "_proj." + tag] = data
    for k in ["q", "k"]:
        d["self_attn." + k + "_norm.weight"] = mx.ones((head,), dtype=mx.bfloat16)
    mx.eval(*d.values())
    return q.QwenGQA(args, d)


mx.random.seed(479)
for dim, head in [
    (128, 32),
    (256, 64),
    (512, 64),
    (768, 64),
    (1024, 64),
    (1024, 128),
    (2048, 128),
    (4096, 128),
]:
    t = make_attention(dim, head)
    for l in [8, 15, 16, 17, 24, 25, 30, 31, 32, 33, 64]:
        rows = 4
        x = mx.random.normal((rows, l, dim)).astype(mx.bfloat16)
        mx.eval(x)
        ss = [t.prefill_seq(a) for a in x]
        expected = [mx.concatenate(parts, axis=0) for parts in zip(*ss)]
        mx.eval(*expected)
        masks = []
        for grouped in [0, 32]:
            q._m5_short_prefill_limit = lambda: grouped
            got = t.prefill_seq(x.reshape(-1, dim), rows)
            mx.eval(*got)
            masks.append([int((a != b).sum().item()) for a, b in zip(got, expected)])
        print(
            json.dumps(dict(dim=dim, head=head, tokens=l, ref=masks[0], new=masks[1])),
            flush=True,
        )
