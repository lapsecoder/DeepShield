"""Alternate sequential and parallel scans on identical files from a local directory."""

import argparse
import io
from itertools import islice
import statistics
import time
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import scorer
from app import analyze


def cases(folder):
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        yield path.read_bytes()
        with Image.open(path) as src:
            buf = io.BytesIO()
            scorer.rgb(src).resize((256, 256)).save(buf, "JPEG", quality=35)
            yield buf.getvalue()


def run(folder, limit):
    if not scorer.worker:
        raise RuntimeError("Run on a local CPU with at least eight logical processors.")
    inputs = list(islice(cases(folder), 2 * limit))
    if not inputs:
        raise ValueError("Provide a folder containing supported images.")
    analyze(inputs[0])
    durations = {"sequential": [], "parallel": []}
    for i, raw in enumerate(inputs):
        outputs = []
        modes = [("sequential", None), ("parallel", scorer.worker)]
        if (i // 2) % 2:
            modes.reverse()
        for name, executor in modes:
            with patch.object(scorer, "worker", executor):
                start = time.perf_counter()
                result = analyze(raw, portrait=True)
                durations[name].append(1000 * (time.perf_counter() - start))
                result.pop("ms")
                outputs.append(result)
        if outputs[0] != outputs[1]:
            raise RuntimeError(f"Different results on input {i}")
    print(len(inputs), "paired scans matched")
    for name, values in durations.items():
        print(name, "median ms", round(statistics.median(values), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    run(args.folder, args.limit)
