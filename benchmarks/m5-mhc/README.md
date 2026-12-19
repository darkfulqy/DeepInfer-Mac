# mHC batch and tile parity on Apple M5 Pro

[Upstream b0653c3](https://github.com/haoruilee/DeepInfer-Mac/tree/b0653c3b161e29311e22c81afa910d25062961f4) · [Candidate e63d440](https://github.com/darkfulqy/DeepInfer-Mac/commit/e63d4407ec57af10961010992c3f4f6e6389a902) · [Issue 12](https://github.com/haoruilee/DeepInfer-Mac/issues/12)

This checks the three outputs of `Block.hc_mixes` on fixed synthetic BF16 inputs and FP32 weights. The 24-output projection is followed by normalization and Sinkhorn iterations. The hidden width varies between 64 and 5,120. All measurements use the GPU on one M5 Pro with 48 GiB of unified memory, macOS 26.5, Python 3.12.13, NumPy 2.5.5 and MLX 0.33.0.

## Numerical results

Both processes ran the same 534 cases. The counts below are per run. A case fails if any element of any output is outside `rtol=1e-6`, `atol=1e-7`.

| Case | Reference | Cases | A outside tolerance | B outside tolerance |
|---|---|---:|---:|---:|
| Decode | One baseline call per token | 60 | 36 | 0 |
| Single prompt, 33 or 64 rows | One baseline projection | 8 | 0 | 0 |
| Long prefill, including partial tiles | One untiled baseline call | 18 | 9 | 0 |
| Combined prompts | Independent inputs as described below | 448 | 95 | 0 |

A uses upstream projection shapes. B uses the candidate. The largest absolute difference from the reference was 0.000332833 for A, rounded up, and 0 for B in each run. In the combined cases the same reference is used for both arms. Each prompt of up to 32 tokens is evaluated one row at a time with upstream `_hc_mixes_c`. Each longer prompt is evaluated on its own in a single call. This defines a common reduction order. The 95 cases measure disagreement with that reference. They do not count changes to generated text.

## Cost

Medians below are in milliseconds per call at hidden width 5,120. Each shape has an untimed correctness pass, followed by eight alternating A/B pairs. Each timed sample queues 32 calls for up to 32 rows, eight calls for 33 to 1,999 rows or two calls for at least 2,000 rows. The measurement includes Python dispatch and final synchronization. It excludes input creation, reference computation, checkpoint I/O and other model layers.

| Input | Run 1 A | Run 1 B | Run 2 A | Run 2 B |
|---|---:|---:|---:|---:|
| 1 decode row | 0.175 | 0.179 | 0.171 | 0.170 |
| 32 decode rows | 0.181 | 0.182 | 0.187 | 0.196 |
| 128 decode rows | 0.290 | 0.438 | 0.287 | 0.438 |
| 2,048 decode rows | 3.707 | 6.185 | 3.733 | 6.224 |
| 5, 16, 60, 2 and 90 token prompts | 0.345 | 0.431 | 0.340 | 0.436 |
| Two 4,096 token prompts | 16.036 | 15.941 | 15.980 | 16.000 |
| 8,195 token prefill | 16.468 | 17.102 | 16.396 | 17.047 |

The additional cost is largest in wide decode batches. A 2,048-row decode call took about 67% longer with the per-token reduction. For the 8,195-row prefill, the measured MLX peak above active allocations was 344,596,496 bytes for A and 343,580,712 bytes for B in both runs. These are per-operation allocator deltas. No end-to-end performance or real-checkpoint accuracy claim is implied.

## Reproduce

Use a fresh Apple Silicon Python environment with the upstream test dependencies from [CONTRIBUTING.md](https://github.com/haoruilee/DeepInfer-Mac/blob/b0653c3b161e29311e22c81afa910d25062961f4/CONTRIBUTING.md) and the versions above. The component script does not need model weights. It loads the upstream module first and the candidate module under a separate name, with the same dependencies. Run from this directory with the two checkouts in separate folders.

```sh
python3 compare.py /path/to/upstream /path/to/candidate > run-1.jsonl
python3 compare.py /path/to/upstream /path/to/candidate > run-2.jsonl
python3 -B check.py
```

To check the supplied logs without MLX, run only `python3 -B check.py`. Each file has 534 comparisons and 208 timing samples. For each of the three outputs, `errors` records the number of rows outside tolerance, the first such row or −1 if none, and the maximum absolute difference. `peak_delta` is in bytes. A timing record stores elapsed nanoseconds for all `repeats` calls.
