"""Recompute compressed portrait calibration using development originals only."""

import csv
import math

from evaluation.evaluate_reliability import fit
from jpeg_params import JPEG_PLATT


def fit_jpeg(rows, reference):
    groups = {"fit": [], "cal": []}
    expected = {
        r["hash"]: (r["split"], r["label"]) for r in reference if r["split"] in groups
    }
    used = set()
    for r in rows:
        key = r["hash"]
        if r["split"] == "test":
            if key in expected:
                raise ValueError("Test image overlaps development")
            continue
        if (
            key in used
            or expected.get(key) != (r["split"], r["label"])
            or r["quality"] != "55"
        ):
            raise ValueError("Invalid JPEG development partition")
        used.add(key)
        groups[r["split"]].append(r)
    if used != set(expected) or len(used) != 300:
        raise ValueError("Incomplete development sample")
    params = fit(groups["fit"], groups["cal"])["Platt"]
    if params["slope"] <= 0:
        raise ValueError("JPEG calibration reversed score ordering")
    return params


if __name__ == "__main__":
    with (
        open("benchmarks/selfies.csv") as f,
        open("benchmarks/reliability.csv") as original,
    ):
        params = fit_jpeg(csv.DictReader(f), csv.DictReader(original))
    for key, value in params.items():
        if not math.isclose(value, JPEG_PLATT[key], abs_tol=1e-6):
            raise ValueError(f"Archived JPEG parameter differs: {key}")
    print("JPEG calibration reproduced", params)
