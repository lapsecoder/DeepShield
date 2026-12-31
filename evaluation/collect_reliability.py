"""Collect paired CPU scores from the pinned face and art caches."""

import csv
import hashlib
import io
import time
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from routing import assess, use_detail
from scorer import rgb


def samples(folder, excluded, count):
    pool = {}
    for shard in sorted(Path("work", folder).glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                raw = row["image"]["bytes"]
                key = hashlib.sha256(raw).hexdigest()
                if key in excluded:
                    continue
                label = row["label"]
                if folder == "art-specialist":
                    label = 1 - label
                pool[key] = (raw, label)
    assert len(pool) >= count
    for key in sorted(pool)[:count]:
        yield key, *pool[key]


def collect():
    excluded = set()
    for path in [
        "work/face-check/scores.csv",
        "benchmarks/portraits.csv",
        "benchmarks/mixed.csv",
        "benchmarks/artwork-v4.csv",
    ]:
        with open(path) as stream:
            for row in csv.DictReader(stream):
                excluded.add(row.get("hash") or row["sha256"])
    pixels = set()
    with open("benchmarks/reliability.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "hash",
                "split",
                "view",
                "label",
                "score",
                "verdict",
                "detectra",
                "guard",
                "ms",
            ]
        )
        for folder, count in [("face-check", 400), ("art-specialist", 60)]:
            for i, (key, raw, label) in enumerate(samples(folder, excluded, count)):
                excluded.add(key)
                with Image.open(io.BytesIO(raw)) as original:
                    digest = hashlib.sha256(rgb(original).tobytes()).digest()
                if digest in pixels:
                    raise ValueError(
                        "Decoded duplicate. Review the split before fitting."
                    )
                pixels.add(digest)
                split = "fit" if i < 200 else "cal" if i < 300 else "test"
                if folder == "art-specialist":
                    split = "art"
                for view in ["original", "jpeg55"] if split == "test" else ["original"]:
                    if view == "jpeg55":
                        buf = io.BytesIO()
                        rgb(Image.open(io.BytesIO(raw))).save(buf, "JPEG", quality=55)
                        raw = buf.getvalue()
                    start = time.perf_counter()
                    with Image.open(io.BytesIO(raw)) as src:
                        result = assess(rgb(src), use_detail(src))
                    elapsed = 1000 * (time.perf_counter() - start)
                    writer.writerow(
                        [
                            key,
                            split,
                            view,
                            label,
                            result["ai"],
                            result["verdict"],
                            *result["models"].values(),
                            round(elapsed, 3),
                        ]
                    )
                    out.flush()


if __name__ == "__main__":
    collect()
