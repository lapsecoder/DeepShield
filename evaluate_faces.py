import argparse
import csv
import hashlib
import io
import random
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image
from routing import compare_jpeg, predict, use_detail
from scorer import rgb

def main(confirm=False):
    base = 'https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces/resolve/2abaf3c034ac29accfb36a6062a54a14823ee893/data/'
    folder = Path('work/face-check')
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(19364 if confirm else 7281)
    groups = [[], []]
    seen = set()
    if confirm:
        with (folder/"scores.csv").open() as first:
            seen.update(r["hash"] for r in csv.DictReader(first))
    for i in range(2):
        name = f'test-{i:05d}-of-00002.parquet'
        path = folder / name
        if not path.exists():
            with requests.get(base+name, stream=True, timeout=90) as response:
                response.raise_for_status()
                with path.with_suffix('.part').open('wb') as out:
                    for chunk in response.iter_content(1024*1024):
                        out.write(chunk)
            path.with_suffix('.part').replace(path)
        counts = [0,0]
        sample = [[],[]]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                data = row['image']['bytes']
                label = row['label']
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen: continue
                seen.add(digest)
                counts[label] += 1
                slot = rng.randrange(counts[label])
                if len(sample[label]) < 100:
                    sample[label].append((digest,data))
                elif slot < 100:
                    sample[label][slot] = (digest,data)
        for label in range(2):
            groups[label].extend(sample[label])
    with (folder/('confirmation.csv' if confirm else 'scores.csv')).open('w',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['hash','ai','current','jpeg','candidate','enhanced'])
        for label,group in enumerate(groups):
            for digest,data in rng.sample(group,100):
                with Image.open(io.BytesIO(data)) as src:
                    im=rgb(src)
                    enhanced=use_detail(src)
                    current=predict(im,enhanced)['ai']
                    second=compare_jpeg(im) if .35<current<.65 else current
                    candidate=.25*current+.75*second
                    writer.writerow([digest,label,current,second,candidate,enhanced])
                    out.flush()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true")
    main(parser.parse_args().confirm)
