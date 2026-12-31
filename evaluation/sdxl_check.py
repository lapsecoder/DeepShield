import csv
import hashlib
import io
import random
import tarfile
import time
import zipfile

from PIL import Image, ImageOps

from evaluation.collect_selfies import CACHE, inputs
from forensic import detectra_margin, detectra_tensor, sigmoid
from routing import assess, use_detail
from scorer import rgb


def development():
    with zipfile.ZipFile(CACHE / "faces.zip") as z:
        for name in sorted(n for n in z.namelist() if n.startswith("SDXL_image"))[50:]:
            yield 1, z.read(name)
    count = 0
    for split, source, label, data in inputs():
        if split == "fit" and label == 0:
            yield 0, data
            count += 1
            if count == 38:
                break


def fresh():
    files = sorted((CACHE / "sdxl").glob("*.png"))
    assert len(files) == 100
    with tarfile.open(CACHE / "real.tar") as archive:
        names = sorted(
            n
            for n in archive.getnames()
            if n.startswith("selfies/test/images/") and n.endswith(".jpg")
        )
        for name, path in zip(random.Random(823).sample(names, 100), files):
            yield 0, archive.extractfile(name).read()
            yield 1, path.read_bytes()


def score(samples, output):
    seen = set()
    for source in ["benchmarks/selfies.csv", "benchmarks/reliability.csv"]:
        with open(source) as f:
            seen.update(r["hash"] for r in csv.DictReader(f) if r["split"] != "fit")
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "hash",
                "pixels",
                "label",
                "raw",
                "call",
                "full",
                "detail",
                "guard",
                "flip",
                "ms",
                "extra_ms",
            ]
        )
        for label, data in samples:
            key = hashlib.sha256(data).hexdigest()
            image = ImageOps.fit(
                rgb(Image.open(io.BytesIO(data))),
                (256, 256),
                method=Image.Resampling.LANCZOS,
            )
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=35, subsampling=2)
            digest = hashlib.sha256(buf.getvalue()).hexdigest()
            assert key not in seen and digest not in seen
            seen.update([digest, key])
            start = time.perf_counter()
            with Image.open(buf) as src:
                im = rgb(src)
                result = assess(im, use_detail(src))
            mid = time.perf_counter()
            flip = float(sigmoid(detectra_margin(detectra_tensor(ImageOps.mirror(im)))))
            end = time.perf_counter()
            writer.writerow(
                [
                    key,
                    digest,
                    label,
                    result["ai"],
                    result["verdict"],
                    result["full"],
                    result["detail"],
                    result["models"]["Guard Small"],
                    flip,
                    1000 * (mid - start),
                    1000 * (end - mid),
                ]
            )
            stream.flush()


if __name__ == "__main__":
    score(development(), "benchmarks/sdxl-dev.csv")
    score(fresh(), "benchmarks/sdxl-fresh.csv")
