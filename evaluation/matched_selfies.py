"""Score AI faces at selfie resolution. Reuse unchanged selfie rows."""

import csv
import io
import time
from hashlib import sha256

from PIL import Image

from evaluation.collect_selfies import inputs
from routing import assess, use_detail
from scorer import rgb


def run():
    with open("benchmarks/matched_faces.csv", "w", newline="") as f:
        writer = csv.writer(f)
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
            if split != "test" or label != 1:
                continue
            image = rgb(Image.open(io.BytesIO(data))).resize(
                (256, 256), Image.Resampling.LANCZOS
            )
            for q in (55, 35):
                buf = io.BytesIO()
                image.save(buf, "JPEG", quality=q, subsampling=2)
                start = time.perf_counter()
                with Image.open(buf) as src:
                    pred = assess(rgb(src), use_detail(src))
                writer.writerow(
                    [
                        sha256(data).hexdigest(),
                        split,
                        source,
                        label,
                        q,
                        pred["ai"],
                        pred["verdict"],
                        *pred["models"].values(),
                        round(1000 * (time.perf_counter() - start), 3),
                    ]
                )
                f.flush()


if __name__ == "__main__":
    run()
