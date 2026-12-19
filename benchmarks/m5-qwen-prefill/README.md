# Short-prompt parity in Qwen resident prefill on Apple M5 Pro

[Upstream b0653c3](https://github.com/haoruilee/DeepInfer-Mac/tree/b0653c3b161e29311e22c81afa910d25062961f4) · [Candidate 2544246](https://github.com/darkfulqy/DeepInfer-Mac/tree/254424698ac0b515d0c5cf93810403b0c5e29da2) · [Issue 12](https://github.com/haoruilee/DeepInfer-Mac/issues/12)

The baseline uses resident experts and flattens grouped prompt projections. The candidate retains the token dimension for narrow Q4 projections and issues one projection per prompt for wider ones. The reference is the upstream streamed path. This is a correctness test on synthetic data. It measures neither a full-size checkpoint nor a deployed server.

## Results

Apple M5 Pro, 48 GiB, macOS 26.5, Python 3.12.13, MLX 0.33.0. The two runs are separate processes on the same host with the same seeds. They are repeats of the same 176 cases.

| Comparison to streamed | Upstream resident | Candidate resident |
|---|---:|---:|
| Cases with any absolute logit difference above 1e-4 | 76 / 176 | 0 / 176 |
| Differing greedy token positions across three steps | 59 / 3,660 | 0 / 3,660 |
| Maximum absolute logit difference | 0.634765625 | 0 |

The fixture is the seven-layer synthetic MoE from `tests/test_cross_model_generality.py`, with a 0.01 GiB cache setting and default resident prefill budget. Each of two seeds covers 80 equal-length combinations and eight additional batch layouts. The timing section uses eight generated steps, one warm-up per implementation and 12 alternating pairs on each of five layouts. First-token time includes prefill and synchronization. All eight steps include first-token time. Both variants have resident slots ready before timing.

| Eight prompts of 30 tokens | Upstream median ms | Candidate median ms |
|---|---:|---:|
| First token, run 1 | 1.226 | 1.368 |
| First token, run 2 | 1.255 | 1.371 |
| Eight steps, run 1 | 5.877 | 6.098 |
| Eight steps, run 2 | 6.109 | 6.113 |

The corrected output costs extra prefill time here. Large projections can require extra launches per prompt. No speedup is claimed.

## Reproduce

Use two checkouts with the above revisions, a Python environment with the project's test dependencies and a local M5 GPU. From the directory containing these scripts, use the following commands.

```sh
python check.py
python measure.py /path/to/upstream /path/to/candidate > fresh.jsonl
python layer_cases.py /path/to/candidate > fresh-attention.jsonl
```

[Run 1](run-1.jsonl) · [Run 2](run-2.jsonl) · [Layer cases](attention.jsonl)

The saved raw files contain the generated IDs and reference IDs, logit digests, counts of differences above tolerance and maximum absolute errors. `check.py` uses only the standard library to recount ID mismatches, check recorded errors and recompute timings. Re-run `measure.py` to regenerate logits and compare them in memory. The harness loads each engine from its own source file and uses the unchanged test fixture and shared dependencies from the upstream checkout.

The additional layer check holds the device and weights fixed. It toggles only the short-prompt policy in the candidate, then compares grouped output, K and V tensors to separate calls. For widths 128 through 4096 and lengths up to 32, 70 of 72 cases differed with the policy off and zero differed with it on. The 16 longer-prompt controls used the same path with either setting. Differences from individual projection calls can remain in those long-prompt controls.

The cutoff follows the [MLX 0.33.0 batch limit](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/quantized.cpp#L89-L113), its [wide QMV selection](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/quantized.cpp#L646-L682) and its [per-matrix row dispatch](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/quantized.cpp#L2518-L2542). The new attention tests and the existing resident-versus-streamed regression also passed individually with MLX 0.32.5 and 0.30.6 on this device.
