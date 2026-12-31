"""Evaluate frozen score mappings without refitting. One row per original per condition."""

import csv
import time
from collections import Counter

import numpy as np

from jpeg_params import JPEG_PLATT
from reliability import UNCLEAR, calibrated, prediction_set
from reliability_params import PLATT


def report(rows, name, params):
    start = time.perf_counter_ns()
    scores = [float(r["score"]) for r in rows]
    if params:
        scores = [calibrated(p, params) for p in scores]
        sets = [prediction_set(p, params["q"]) for p in scores]
    overhead = (time.perf_counter_ns() - start) / 1000 / len(rows)
    labels = np.array([int(r["label"]) for r in rows])
    p = np.array(scores)
    bins = np.minimum(9, (p * 10).astype(int))
    ece = sum(abs((p - labels)[bins == i].sum()) for i in range(10)) / len(p)
    coverage = singleton = "-"
    if params:
        coverage = round(
            np.mean([("AI" if y else "Human") in s for y, s in zip(labels, sets)]), 4
        )
        singleton = round(np.mean([len(s) == 1 for s in sets]), 4)
    print(
        name,
        round(np.mean((p - labels) ** 2), 4),
        round(ece, 4),
        coverage,
        singleton,
        round(np.mean((p >= 0.5) == labels), 4),
        round(overhead, 2),
    )


def summarize(name, rows):
    if len(rows) != len({r["hash"] for r in rows}):
        raise ValueError("Repeated test input")
    calls = [
        (r["verdict"] == "AI signal detected", int(r["label"]))
        for r in rows
        if r["verdict"] != UNCLEAR
    ]
    negatives = sum(r["label"] == "0" for r in rows)
    fp = sum(a and not b for a, b in calls)
    print(
        name,
        len(rows),
        "FPR",
        round(fp / negatives, 4) if negatives else "-",
        "call rate",
        round(len(calls) / len(rows), 4),
        "selective accuracy",
        round(sum(a == b for a, b in calls) / len(calls), 4) if calls else "-",
        "ms p50/p95",
        np.round(np.percentile([float(r["ms"]) for r in rows], [50, 95]), 1),
    )
    report(rows, "Raw", None)
    report(rows, "Portrait", PLATT)
    if rows[0]["quality"] != "0":
        report(rows, "JPEG", JPEG_PLATT)
        if negatives and negatives < len(rows):
            diffs = []
            for row in rows:
                raw = float(row["score"])
                y = int(row["label"])
                diffs.append(
                    (calibrated(raw, JPEG_PLATT) - y) ** 2
                    - (calibrated(raw, PLATT) - y) ** 2
                )
            rng = np.random.default_rng(4082)
            boot = rng.choice(diffs, size=(5000, len(rows))).mean(axis=1)
            print(
                "JPEG minus portrait Brier, paired bootstrap 95% interval",
                np.round(np.percentile(boot, [2.5, 97.5]), 4),
            )


def run():
    with open("benchmarks/selfies.csv") as f:
        rows = list(csv.DictReader(f))
    with open("benchmarks/matched_faces.csv") as f:
        resized = list(csv.DictReader(f))
    with open("benchmarks/reliability.csv") as f:
        previous = {r["hash"] for r in csv.DictReader(f)}
    test = [r for r in rows if r["split"] == "test"]
    assert not previous.intersection(r["hash"] for r in test)
    assert len(test) == 600 and len(resized) == 200
    print(
        "Mapping Brier ECE set_inclusion singleton_rate binary_accuracy postprocess_us"
    )
    for quality in ["0", "55", "35"]:
        native = [r for r in test if r["quality"] == quality]
        assert Counter(r["source"] for r in native) == {
            "selfie": 100,
            "SDXL": 50,
            "FLUX1_dev": 25,
            "FLUX1_pro": 25,
        }
        summarize("native " + quality, native)
        if quality == "0":
            continue
        paired = [r for r in native if r["label"] == "0"] + [
            r for r in resized if r["quality"] == quality
        ]
        assert {(r["hash"], r["source"]) for r in paired} == {
            (r["hash"], r["source"]) for r in native
        }
        summarize("matched " + quality, paired)
        for source in sorted({r["source"] for r in paired}):
            summarize(
                source + " " + quality, [r for r in paired if r["source"] == source]
            )


if __name__ == "__main__":
    run()
