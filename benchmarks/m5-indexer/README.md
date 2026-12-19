# M5 Pro dense indexer replay

[Source under test](https://github.com/darkfulqy/DeepInfer-Mac/commit/e3845375158c68896cd90b06fe45da62bddd5b13) · [Upstream request](https://github.com/haoruilee/DeepInfer-Mac/issues/12)

This branch adds measurement files only. The submitted change lives on `perf/m5-fused-index-scores`. These are on-device replays of the project's published layer-2 captures. No live checkpoint or SSD streaming is involved.

## Setup

Apple M5 Pro, 20 GPU cores, 48 GiB unified memory, AC power. macOS 26.5, Python 3.12.13, MLX and mlx-metal 0.33.0, NumPy 2.5.5. The full model does not run here. MLX cache limit is 512 MiB. Run from the root of this branch after installing the project.

```sh
python experiments/dosa_captured_ab.py --compare-m5 --reps 12 > trial-a.jsonl
python experiments/dosa_captured_ab.py --compare-m5 --reps 12 > trial-b.jsonl
python benchmarks/m5-indexer/verify_scores.py
python benchmarks/m5-indexer/sweep.py
```

Each replay warms up each arm once, then alternates the order of tiled reference, default dispatch and opt-in M5 dispatch. Timings start just before the indexer call and end after evaluating the selected IDs. The output records all timed trials. The two sets of medians are independent process runs. Peak is the largest MLX allocation reading across timed trials, including resident inputs and reference arrays. It is not system RAM usage.

| Capture prefix | Rows | Run 1 stock / M5, ms | Run 2 stock / M5, ms | Peak stock / M5, MiB |
|---|---:|---:|---:|---:|
| 32,768 | 256 | 3.23 / 1.49 | 3.30 / 1.48 | 282.2 / 16.1 |
| 262,144 | 256 | 51.31 / 12.04 | 50.83 / 12.04 | 2,214.2 / 100.1 |
| 393,216 | 256 | 80.06 / 18.07 | 80.26 / 17.76 | 3,213.6 / 148.1 |
| 393,216 coherent subset | 16 | 6.14 / 2.10 | 6.09 / 2.13 | 252.4 / 54.3 |
| 524,288 | 256 | 111.75 / 23.89 | 110.52 / 24.07 | 4,253.6 / 196.1 |

## Audit

- [Run 1](run1.jsonl) and [run 2](run2.jsonl) contain all 360 timed trials. All Top-512 IDs matched both the dense reference and each capture. The M5 arm recorded `m5_dense_rows` equal to the number of queries on every timed call. Each control recorded zero such rows.
- [Full score comparisons](scores.jsonl) cover 158,467,408 BF16 values from the five captures plus 16,533,424 synthetic scores over every possible tail length modulo 32. All 175,000,832 values matched bit for bit.
- The [shape sweep](sweep.jsonl) compares the raw MPP kernel including shapes outside the opt-in dispatcher with the stock scoring function. There are 8 row counts and 7 widths, with 10 timed observations per arm after warmup. All 56 comparisons matched. The selected range deliberately leaves one-row decode and small anchor batches alone.
- The default path remains unchanged unless the option is set on an M5 GPU and the shape is eligible. The measurements describe this specific hardware and software combination. Recheck ID and score parity after changing MLX or the OS.

The account owner authorized OpenAI Codex to implement and run these measurements. Claude Code reviewed the source diff. The figures are local measurements and do not imply a funding decision or an end-to-end token rate.
