"""Local JPEG evaluation. No inference outputs are used to select images."""

import csv
import hashlib
import io
import time
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from routing import assess, use_detail
from scorer import rgb

CACHE = Path("work/selfie-check")


def inputs():
    with open("benchmarks/reliability.csv") as f:
        known = {r["hash"]: r for r in csv.DictReader(f)}
    for shard in sorted(Path("work/face-check").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16):
            for item in batch.to_pylist():
                data = item["image"]["bytes"]
                row = known.get(hashlib.sha256(data).hexdigest())
                if row and row["split"] in ("fit", "cal"):
                    yield row["split"], "old", item["label"], data
    for item in pq.read_table(
        CACHE / "selfies.parquet", columns=["imageA"]
    ).to_pylist():
        yield "test", "selfie", 0, item["imageA"]["bytes"]
    with zipfile.ZipFile(CACHE / "faces.zip") as archive:
        for source, n in [("FLUX1_dev", 25), ("FLUX1_pro", 25), ("SDXL", 50)]:
            files = sorted(
                name
                for name in archive.namelist()
                if name.startswith(source + "_image")
            )
            for name in files[:n]:
                yield "test", source, 1, archive.read(name)


def collect():
    pixels = set()
    with open("benchmarks/selfies.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "hash",
                "split",
                "source",
                "label",
                "quality",
                "score",
                "verdict",
                "detectra",
                "guard",
                "ms",
            ]
        )
        for split, source, label, data in inputs():
            key = hashlib.sha256(data).hexdigest()
            original = rgb(Image.open(io.BytesIO(data)))
            digest = hashlib.sha256(original.tobytes()).digest()
            if digest in pixels:
                raise ValueError("Duplicate image " + key)
            pixels.add(digest)
            for quality in [0, 55, 35] if split == "test" else [55]:
                buf = io.BytesIO(data)
                if quality:
                    buf = io.BytesIO()
                    original.save(buf, "JPEG", quality=quality, subsampling=2)
                start = time.perf_counter()
                with Image.open(buf) as src:
                    result = assess(rgb(src), use_detail(src))
                ms = 1000 * (time.perf_counter() - start)
                writer.writerow(
                    [
                        key,
                        split,
                        source,
                        label,
                        quality,
                        result["ai"],
                        result["verdict"],
                        *result["models"].values(),
                        round(ms, 3),
                    ]
                )
                out.flush()


if __name__ == "__main__":
    collect()
