"""Fit without access to test labels, then replay frozen policies on paired scores."""

import csv
import math
import statistics
import time
from collections import defaultdict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from reliability import UNCLEAR, annotate, calibrated, decision, prediction_set
from reliability_params import PLATT
from scorer import verdict


def quantile(losses, alpha=0.1):
    k = math.ceil((len(losses) + 1) * (1 - alpha))
    return sorted(losses)[k - 1] if k <= len(losses) else 1.0


def fit(train, calibration):
    x = np.array([float(r["score"]) for r in train])
    y = np.array([int(r["label"]) for r in train])
    logistic = LogisticRegression(C=1.0, tol=1e-10).fit(x[:, None], y)
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    configs = {
        "Platt": {
            "slope": float(logistic.coef_[0, 0]),
            "offset": float(logistic.intercept_[0]),
        },
        "Isotonic": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
    }
    for params in configs.values():
        losses = [
            abs(int(r["label"]) - calibrated(float(r["score"]), params))
            for r in calibration
        ]
        params["q"] = quantile(losses)
    return configs


def evaluate(rows, method, params):
    scores, outcomes, covered, overhead = [], [], [], []
    for r in rows:
        raw, label = float(r["score"]), int(r["label"])
        call = r["verdict"]
        start = time.perf_counter_ns()
        score = calibrated(raw, params) if params else raw
        if method.endswith("+set"):
            labels = prediction_set(score, params["q"])
            covered.append(("AI" if label else "Human") in labels)
            if decision(score, labels) != call:
                call = UNCLEAR
        elif params and verdict(score) != call:
            call = UNCLEAR
        overhead.append((time.perf_counter_ns() - start) / 1000)
        scores.append((score, label))
        outcomes.append(None if call == UNCLEAR else int(call == "AI signal detected"))
    y = np.array([y for _, y in scores])
    p = np.array([p for p, _ in scores])
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p - y)[bins == i].sum()) for i in range(10)) / len(y)
    called = [(a, b) for a, b in zip(outcomes, y) if a is not None]
    correct = sum(a == b for a, b in called)
    fp = sum(a == 1 and b == 0 for a, b in called)
    return [
        np.mean((p - y) ** 2),
        ece,
        fp / sum(y == 0) if sum(y == 0) else None,
        len(called) / len(y),
        correct / len(called) if called else None,
        correct,
        len(called) - correct,
        np.mean(covered) if covered else None,
        statistics.median(overhead),
    ]


def partition(rows):
    groups = defaultdict(list)
    owners = {}
    seen = set()
    for r in rows:
        key = r["hash"]
        if owners.setdefault(key, r["split"]) != r["split"] or (key, r["view"]) in seen:
            raise ValueError("Repeated original across splits or duplicate view")
        seen.add((key, r["view"]))
        if r["split"] in ("fit", "cal") and r["view"] != "original":
            raise ValueError("Only one observation per calibration source")
        groups[r["split"] if r["view"] == "original" else r["view"]].append(r)
    return groups


def run():
    with open("benchmarks/reliability.csv") as f:
        groups = partition(csv.DictReader(f))
    assert [len(groups[g]) for g in ["fit", "cal", "test", "jpeg55", "art"]] == [
        200,
        100,
        100,
        100,
        60,
    ]
    assert {r["hash"] for r in groups["test"]} == {r["hash"] for r in groups["jpeg55"]}
    configs = fit(groups["fit"], groups["cal"])
    for key, value in configs["Platt"].items():
        if not math.isclose(value, PLATT[key], abs_tol=1e-6):
            raise ValueError(f"Archived Platt parameter differs: {key}")
    methods = {
        "Original": None,
        **configs,
        **{k + "+set": v for k, v in configs.items()},
    }
    print("Platt", configs["Platt"], "Isotonic q", configs["Isotonic"]["q"])
    print("Brier ECE FPR call_rate selective_acc correct wrong set_coverage extra_us")
    for name in ["test", "jpeg55", "art", "mixed", "portraits"]:
        if name in groups:
            rows = groups[name]
        else:
            with open("benchmarks/" + name + ".csv") as f:
                rows = []
                for r in csv.DictReader(f):
                    p = float(r["candidate"])
                    call = (
                        verdict(p)
                        if (float(r["current"]) >= 0.5) == (p >= 0.5)
                        else UNCLEAR
                    )
                    rows.append({"score": p, "label": r["ai"], "verdict": call})
        print(name, len(rows), "human", sum(int(r["label"]) == 0 for r in rows))
        if "ms" in rows[0]:
            print("ms p50/p95", np.percentile([float(r["ms"]) for r in rows], [50, 95]))
        if "detectra" in rows[0]:
            durations = []
            for row in rows:
                data = {
                    "ai": float(row["score"]),
                    "verdict": row["verdict"],
                    "models": {
                        "Detectra": float(row["detectra"]),
                        "Guard Small": float(row["guard"]),
                    },
                }
                start = time.perf_counter_ns()
                annotate(data, portrait=True)
                durations.append((time.perf_counter_ns() - start) / 1000)
            print("diagnostics us p50/p95", np.percentile(durations, [50, 95]))
            print(
                "opposite sides",
                sum(
                    (float(r["detectra"]) >= 0.5) != (float(r["guard"]) >= 0.5)
                    for r in rows
                ),
            )
        for method, params in methods.items():
            print(
                method,
                *[
                    "-" if v is None else f"{v:.4f}"
                    for v in evaluate(rows, method, params)
                ],
            )

    sources = defaultdict(list)
    with open("benchmarks/generators.csv") as f:
        for r in csv.DictReader(f):
            sources[r["source"]].append(r)
    print("Historical generator regression, original and Platt+set")
    for source, rows in sorted(sources.items()):
        print(source, len(rows))
        for method in ["Original", "Platt+set"]:
            print(
                method,
                *[
                    "-" if v is None else f"{v:.4f}"
                    for v in evaluate(rows, method, methods[method])
                ],
            )


if __name__ == "__main__":
    run()
