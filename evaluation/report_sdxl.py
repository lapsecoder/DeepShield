"""Frozen JPEG35 experiment. The center view is already available from the detail pass."""

import csv
import statistics

from evaluation.evaluate_reliability import evaluate
from reliability import UNCLEAR
from scorer import verdict


def candidate(detail):
    # Multiply the center score odds by four, moving its decision boundary to 0.20.
    return 4 * detail / (1 + 3 * detail)


def summarize(rows, alternative):
    paired = []
    for r in rows:
        p = float(r["raw"])
        call = r["call"]
        if alternative:
            p = candidate(float(r["detail"]))
            if call != UNCLEAR:
                call = verdict(p)
        paired.append({"score": p, "verdict": call, "label": r["label"]})
    metrics = evaluate(paired, "Original", None)
    tp = sum(r["score"] >= 0.5 and r["label"] == "1" for r in paired)
    fp = sum(r["score"] >= 0.5 and r["label"] == "0" for r in paired)
    print(
        "candidate" if alternative else "baseline",
        "TP",
        tp,
        "FP",
        fp,
        "binary correct",
        tp + sum(r["label"] == "0" for r in paired) - fp,
    )
    print(
        "Brier ECE appFPR call_rate selective_accuracy correct wrong",
        *[round(float(v), 4) for v in metrics[:7]],
    )


if __name__ == "__main__":
    seen = set()
    for name, n in [("dev", 57), ("fresh", 200)]:
        with open("benchmarks/sdxl-" + name + ".csv") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == n
        for r in rows:
            assert r["hash"] not in seen and r["pixels"] not in seen
            seen.update([r["hash"], r["pixels"]])
        print(
            name,
            n,
            "baseline median ms",
            round(statistics.median(float(r["ms"]) for r in rows), 1),
        )
        for alternative in [False, True]:
            summarize(rows, alternative)
