"""Small, split-preserving SKU-110K pilot. Supply first shards of finedet/sku110k."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from ultralytics import YOLO


def prepare(source, root):
    seen = set()
    stats = {}
    for split, count in [('train', 100), ('validation', 25), ('test', 100)]:
        images, labels = [root / d / split for d in ('images', 'labels')]
        for d in (images, labels):
            d.mkdir(parents=True, exist_ok=False)
        rows = pq.ParquetFile(source / (split + '.parquet')).read_row_group(0).slice(0, count)
        assert len(rows) == count
        n = 0
        for i, row in enumerate(rows.to_pylist()):
            data = row['image']['bytes']
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                raise ValueError('duplicate image')
            seen.add(digest)
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            assert (w, h) == (row['width'], row['height'])
            boxes = []
            for x, y, bw, bh in row['objects']['bbox']:
                if bw > 0 and bh > 0:
                    boxes.append(f"0 {(x+bw/2)/w} {(y+bh/2)/h} {bw/w} {bh/h}")
            n += len(boxes)
            (labels / f'{i}.txt').write_text('\n'.join(boxes))
            (images / f'{i}.jpg').write_bytes(data)
        stats[split] = dict(images=count, boxes=n)
    (root / 'counts.json').write_text(json.dumps(stats, indent=2))
    (root / 'products.yaml').write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/validation\ntest: images/test\nnames: [product]\n")
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--weights', default='yolov8n.pt')
    args = parser.parse_args()
    prepare(args.source, args.root)
    config = str(args.root.resolve() / 'products.yaml')
    model = YOLO(args.weights)
    model.train(data=config, epochs=5, imgsz=416, device='cpu', batch=4, workers=0,
                project=str(args.root.resolve()), name='shelf', freeze=10, seed=42,
                mosaic=0, plots=False, optimizer='AdamW', lr0=0.002, warmup_epochs=1)
    best = YOLO(str(model.trainer.best))
    result = best.val(data=config, split='test', imgsz=416, batch=4, workers=0,
                      device='cpu', plots=False, project=str(args.root.resolve()), name='heldout')
    (args.root / 'test.json').write_text(json.dumps(result.results_dict, indent=2, default=float))
