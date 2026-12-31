import concurrent.futures
import json
import random
from pathlib import Path

import requests

root = Path("work/selfie-check")
folder = root / "sdxl"


def fetch(name):
    url = (
        "https://huggingface.co/datasets/8clabs/sdxl-faces/resolve/a35b499cd9b49ce30ccf3f6bb5af6dca30515c12/imgs/"
        + name
    )
    if Path(name).name != name or not name.endswith(".png"):
        raise ValueError("Invalid face filename")
    path = folder / name
    if path.exists():
        return
    for attempt in range(3):
        response = requests.get(url, timeout=45)
        if response.ok:
            path.write_bytes(response.content)
            return
    response.raise_for_status()


def run():
    folder.mkdir(parents=True, exist_ok=True)
    sources = {}
    for item in json.loads((root / "labels.json").read_bytes()):
        if item["age"] == "adult":
            sources.setdefault(item["source_image"], item["face_image"])
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, random.Random(823).sample(sorted(sources.values()), 100)))


if __name__ == "__main__":
    run()
