"""Compare resident prefill in two checkouts on the same generated Qwen fixture."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("upstream", type=Path)
args.add_argument("candidate", type=Path)
paths = args.parse_args()
upstream = paths.upstream.resolve()
candidate = paths.candidate.resolve()
sys.path[:0] = [
    str(upstream / name) for name in ("", "scripts", "tests", "experiments")
]
import qwen_slab_engine as base
import test_cross_model_generality as test

spec = importlib.util.spec_from_file_location(
    "patched_slab", candidate / "scripts/qwen_slab_engine.py"
)
new = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = new
spec.loader.exec_module(new)
assert (
    Path(base.__file__).resolve()
    == (upstream / "scripts/qwen_slab_engine.py").resolve()
)
assert mx.device_info()["device_name"].startswith("Apple M5")
assert "DEEPINFER_M5_DENSE" not in __import__("os").environ


def evaluate(mod, model, prompts, resident, steps):
    mx.synchronize()
    tick = perf_counter_ns()
    generator = mod.slab_greedy_batch_steps(model, prompts, steps, resident=resident)
    t0 = next(generator)
    mx.eval(t0[1])
    mx.synchronize()
    first = perf_counter_ns()
    results = [t0, *generator]
    mx.eval(*[s[1] for s in results])
    mx.synchronize()
    done = perf_counter_ns()
    return (
        dict(
            first=round((first - tick) * 1e-6, 5), wall=round((done - tick) * 1e-6, 5)
        ),
        np.asarray([x[0] for x in results], np.int32),
        np.stack([np.asarray(x[1], np.float32) for x in results]),
    )


def delta(tokens, values, reference):
    _, ids, expected = reference
    assert ids.shape == tokens.shape and expected.shape == values.shape
    assert np.isfinite(values).all() and np.isfinite(expected).all()
    return dict(
        ids=int(np.count_nonzero(tokens != ids)),
        peak=float(np.max(np.abs(values - expected))),
        unequal=int(np.count_nonzero(np.abs(values - expected) > 1e-4)),
        total=tokens.size,
        tokens=tokens.tolist(),
        digest=hashlib.sha256(values.tobytes()).hexdigest(),
    )


with TemporaryDirectory() as temp:
    path = Path(temp)
    import io
    from contextlib import redirect_stdout

    with redirect_stdout(io.StringIO()):
        test.convert_checkpoint(
            test._make_synthetic_qwen_checkpoint(path, is_moe=True), path / "slab"
        )
    # The production diff is confined to scripts/qwen_slab_engine.py.
    # Both implementations read the same slab files and use the same shared dependencies.
    models = {
        key: mod.QwenSlabModel(path / "slab", cache_gb=0.01)
        for key, mod in zip("AB", [base, new])
    }
    modules = {"A": base, "B": new}
    try:
        for m in models.values():
            m.resident_slot_table()

        def case(sizes, seed):
            rng = np.random.default_rng(seed)
            return [rng.integers(3, 256, n).tolist() for n in sizes]

        def log(obj):
            print(json.dumps(obj, separators=(",", ":")), flush=True)

        tests = [
            [n] * r
            for r in [2, 4, 8, 12]
            for n in (
                4,
                8,
                12,
                15,
                16,
                17,
                20,
                24,
                28,
                30,
                31,
                32,
                33,
                40,
                48,
                63,
                64,
                65,
                90,
                128,
            )
        ]
        tests.extend(
            [
                [16] * 9 + [17],
                [30] * 10 + [33],
                [32] * 9 + [33],
                [32, 33] * 6,
                [31] * 9 + [32, 30],
                [33] * 9 + [47],
                [30] * 17,
                [16, 20, 16, 26, 20, 16, 26, 16, 16],
            ]
        )
        for seed in (42, 71):
            for i, sizes in enumerate(tests):
                prompts = case(sizes, seed)
                ref = evaluate(base, models["A"], prompts, False, 3)
                data = {}
                for k in "AB" if i % 2 == 0 else "BA":
                    _, ids, a = evaluate(modules[k], models[k], prompts, True, 3)
                    data[k] = delta(ids, a, ref)
                log(
                    dict(
                        kind="check",
                        seed=seed,
                        lengths=sizes,
                        A=data["A"],
                        B=data["B"],
                        expected=ref[1].tolist(),
                    )
                )
        # Each preloaded variant gets a warmup before alternating the measured runs.
        for sizes in ([30] * 8, [32] * 9 + [33], [33] * 3, [64] * 4, [4] * 17):
            prompts = case(sizes, 42)
            ref = evaluate(base, models["A"], prompts, False, 8)
            for k in "AB":
                evaluate(modules[k], models[k], prompts, True, 8)
            for i in range(12):
                order = "AB" if i % 2 == 0 else "BA"
                for k in order:
                    times, ids, a = evaluate(modules[k], models[k], prompts, True, 8)
                    log(
                        dict(
                            kind="timing",
                            pair=i + 1,
                            order=order,
                            version=k,
                            lengths=sizes,
                            **times,
                            **delta(ids, a, ref),
                        )
                    )
    finally:
        for m in models.values():
            m.close()
