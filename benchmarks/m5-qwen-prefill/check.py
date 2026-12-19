"""Check logged decisions and recompute the medians. Uses only Python's standard library."""

import json
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in (root / path).read_text().splitlines()]


def check(value, label):
    if not value:
        raise ValueError(label)


cases = rows("attention.jsonl")
check(len(cases) == 88, "wrong number of attention cases")
for r in cases:
    if r["tokens"] <= 32:
        check(r["new"] == [0, 0, 0], r)
    else:
        check(r["ref"] == r["new"], r)
print("Short output/K/V contrasts:", sum(x["tokens"] <= 32 for x in cases))
print("Unchanged long-prompt controls:", sum(x["tokens"] > 32 for x in cases))
for run in ("run-1.jsonl", "run-2.jsonl"):
    raw = rows(run)
    data = [x for x in raw if x["kind"] == "check"]
    bench = [x for x in raw if x["kind"] == "timing"]
    check(len(data) == 176 and len(bench) == 120 and len(raw) == 296, "record count")
    check(
        len({(x["seed"], tuple(x["lengths"])) for x in data}) == len(data),
        "duplicate correctness case",
    )
    print(run)
    for key in "AB":
        failed = ids = positions = 0
        for item in data:
            entry = item[key]
            got, expected = entry["tokens"], item["expected"]
            check(
                len(got) == len(expected) == 3
                and all(len(x) == len(item["lengths"]) for x in got + expected),
                "shape",
            )
            mismatch = sum(
                a != b
                for left, right in zip(got, expected)
                for a, b in zip(left, right)
            )
            check(mismatch == entry["ids"], "ID count")
            check(entry["total"] == len(got) * len(item["lengths"]), "position count")
            check(math.isfinite(entry["peak"]) and entry["peak"] >= 0, "peak error")
            check((entry["peak"] > 1e-4) == (entry["unequal"] > 0), "tolerance")
            ids += mismatch
            positions += entry["total"]
            failed += entry["peak"] > 1e-4
        print(
            key,
            "over tolerance",
            failed,
            "of",
            len(data),
            "different IDs",
            ids,
            "of",
            positions,
        )
        if key == "B":
            check(
                not ids and not failed and all(x[key]["peak"] == 0 for x in data),
                "candidate mismatch",
            )
    groups = sorted({tuple(x["lengths"]) for x in bench})
    check(len(groups) == 5, "timing groups")
    for sizes in groups:
        group = [x for x in bench if tuple(x["lengths"]) == sizes]
        order = [(i, arm) for i in range(1, 13) for arm in ("AB" if i % 2 else "BA")]
        check([(x["pair"], x["version"]) for x in group] == order, "timing order")
        check(
            all(
                x["wall"] >= x["first"] > 0
                and (x["version"] == "A" or (not x["ids"] and x["peak"] == 0))
                for x in group
            ),
            "timing output",
        )
        print(
            "lengths",
            sizes,
            "median ms (first, eight steps)",
            {
                k: tuple(
                    round(
                        statistics.median(x[field] for x in group if x["version"] == k),
                        4,
                    )
                    for field in ("first", "wall")
                )
                for k in "AB"
            },
        )
