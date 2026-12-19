"""Audit the JSONL counts and recompute medians. Only the standard library is needed."""

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def shape(row):
    return row["d"], row["n"], tuple(row["lengths"] or ())


def audit(filename):
    rows = [json.loads(line) for line in filename.read_text().splitlines()]
    data = [row for row in rows if row["kind"] != "timing"]
    totals = Counter(v["kind"] for v in data)
    assert totals == {"decode": 60, "control": 8, "layout": 448, "prefill": 18}
    keys = {(v["kind"], *shape(v)) for v in data}
    assert len(keys) == len(data)
    bad = {arm: Counter() for arm in "AB"}
    for row in data:
        if row["lengths"]:
            assert sum(row["lengths"]) == row["n"]
        for arm in "AB":
            errors = row[arm]["errors"]
            assert len(errors) == 3
            assert row[arm]["peak_delta"] >= 0
            for count, first, maximum in errors:
                assert math.isfinite(maximum) and maximum >= 0
                assert 0 <= count <= row["n"]
                assert (0 <= first < row["n"]) if count else first == -1
            if any(e[0] for e in errors):
                bad[arm][row["kind"]] += 1
    print(filename.name)
    for stage, count in totals.items():
        print(
            f"  {stage}: A={bad['A'][stage]}, B={bad['B'][stage]} outside tolerance in {count} cases"
        )
    print(
        "  maximum absolute difference",
        {arm: max(e[2] for row in data for e in row[arm]["errors"]) for arm in "AB"},
    )
    timings = defaultdict(list)
    for row in rows:
        if row["kind"] == "timing":
            assert row["ns"] > 0 and row["repeats"] > 0 and row["d"] == 5120
            timings[shape(row)].append(row)
    assert len(timings) == 13
    print("  width 5120, median microseconds per mHC call")
    for (_, n, lengths), observations in sorted(timings.items()):
        assert len(observations) == 16
        for i in range(8):
            pair = observations[2 * i : 2 * i + 2]
            assert all(x["pair"] == i + 1 for x in pair)
            assert "".join(x["arm"] for x in pair) == ("AB" if i % 2 == 0 else "BA")
        medians = [
            statistics.median(
                x["ns"] / x["repeats"] / 1000 for x in observations if x["arm"] == arm
            )
            for arm in "AB"
        ]
        print(f"  {n:5} A={medians[0]:9.2f} B={medians[1]:9.2f} {lengths or ''}")
    wide = next(
        x for x in data if x["kind"] == "prefill" and x["d"] == 5120 and x["n"] == 8195
    )
    print("  8195 rows, peak MLX delta in bytes", [wide[i]["peak_delta"] for i in "AB"])
    return keys


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    first = audit(folder / "run-1.jsonl")
    second = audit(folder / "run-2.jsonl")
    assert first == second
