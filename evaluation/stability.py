"""Replay a fixed equal-weight JPEG candidate on historical inputs."""

import csv
import hashlib
import io
import time
from pathlib import Path
from statistics import mean

from PIL import Image

from routing import assess, compare_jpeg, use_detail
from scorer import rgb, verdict

OUT = Path("benchmarks/stability.csv")


def samples():
    from evaluation.collect_selfies import inputs

    counts = {"selfie": 24, "FLUX1_dev": 12, "FLUX1_pro": 12}
    for split, source, label, data in inputs():
        if split == "test" and counts.get(source, 0):
            counts[source] -= 1
            yield source, label, data
    assert not any(counts.values())
    with OUT.open() as f:
        art = [
            (r["hash"], int(r["label"]))
            for r in csv.DictReader(f)
            if r["source"] == "art"
        ]
    for key, label in art:
        data = (Path("work/art-eval") / key).read_bytes()
        assert hashlib.sha256(data).hexdigest() == key
        yield "art", label, data


def collect():
    rows = []
    seen = set()
    for source, label, data in samples():
        image = rgb(Image.open(io.BytesIO(data)))
        digest = hashlib.sha256(image.tobytes()).digest()
        assert digest not in seen
        seen.add(digest)
        if source != "art":
            image.thumbnail((256, 256))
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=35, subsampling=2)
            data_in = buf.getvalue()
        else:
            data_in = data
        with Image.open(io.BytesIO(data_in)) as src:
            im = rgb(src)
            detail = use_detail(src)
        assert not (detail and max(im.size) <= 128)
        pred = assess(im, detail)
        start = time.perf_counter()
        check = pred["check"] if "check" in pred else compare_jpeg(im)
        rows.append(
            {
                "hash": hashlib.sha256(data).hexdigest(),
                "source": source,
                "label": label,
                "score": pred["ai"],
                "call": pred["verdict"],
                "first": pred.get("original", pred["ai"]),
                "jpeg": check,
                "extra_ms": round(1000 * (time.perf_counter() - start), 2),
            }
        )
    assert len(rows) == 96
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    for group in ("art", "compressed", "selfie", "FLUX1_dev", "FLUX1_pro"):
        subset = [
            r
            for r in rows
            if (r["source"] != "art" if group == "compressed" else r["source"] == group)
        ]
        print(
            group,
            len(subset),
            "mean extra ms",
            round(mean(float(r["extra_ms"]) for r in subset)),
        )
        for blend in (False, True):
            hits = wrong = called = flips = 0
            for r in subset:
                first, jpeg = float(r["first"]), float(r["jpeg"])
                score = (first + jpeg) / 2 if blend else float(r["score"])
                call = verdict(score) if blend else r["call"]
                correct = (score >= 0.5) == bool(int(r["label"]))
                hits += correct
                flips += (first >= 0.5) != (jpeg >= 0.5)
                if call != "Inconclusive":
                    called += 1
                    wrong += not correct
            print(
                "blend" if blend else "base",
                hits,
                "correct at .5,",
                called,
                "called,",
                wrong,
                "wrong calls,",
                flips,
                "direction changes",
            )


if __name__ == "__main__":
    import sys

    if "--collect" in sys.argv:
        collect()
    report()
