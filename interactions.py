"""Build and verify paired, source-labelled RetailAction data for offline research."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / 'benchmarks' / 'interactions'
BASE = 'https://huggingface.co/datasets/Voxel51/RetailAction/resolve/822f3e3af86e709da7aa93529d0c440a12cf81f2/'
DIGEST = '28ca7aadba0c598d12c516c2bf18aac45c35b678bcfd51d0ada3f9ab7d07294a'
LABELS = {'take': 'pickup', 'put': 'put_back', 'touch': 'touch'}


def pairs(samples):
    groups = defaultdict(dict)
    group_ids, paths = {}, set()
    for sample in samples:
        split, sid = sample['split'], sample['sample_id']
        rank = sample['group']['name']
        gid = sample['group']['_id']['$oid']
        key = (split, sid)
        path = sample['filepath']
        if split not in ('train', 'validation', 'test') or rank not in ('rank0', 'rank1'):
            raise ValueError('invalid partition or view')
        if group_ids.setdefault(gid, key) != key or rank in groups[key] or path in paths:
            raise ValueError('repeated group, view or path')
        paths.add(path)
        groups[key][rank] = sample
    for (split, sid), views in sorted(groups.items()):
        if set(views) != {'rank0', 'rank1'} or views['rank0']['group']['_id'] != views['rank1']['group']['_id']:
            raise ValueError('incomplete or mismatched camera pair')
        record = dict(id=f'{split}_{sid}', split=split, views={}, over_32=False)
        for rank in ('rank0', 'rank1'):
            sample = views[rank]
            events = []
            for action, point in zip(sample['actions']['detections'],
                                     sample['interaction_points']['detections'], strict=True):
                a, b = action['support']
                x, y = point['interaction_x'], point['interaction_y']
                if action['label'] != point['label'] or not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError('invalid point or label')
                if type(a) is not int or type(b) is not int or not 1 <= a <= b:
                    raise ValueError('invalid frame range')
                record['over_32'] |= b > 32
                events.append(dict(label=LABELS[action['label']], start=a-1, stop=b, x=x, y=y))
            labels = [e['label'] for e in events]
            if record.setdefault('labels', labels) != labels:
                raise ValueError('different actions across views')
            record['views'][rank] = dict(path=sample['filepath'], events=events)
        yield record


def choose(records):
    multi = defaultdict(list)
    pools = defaultdict(list)
    for record in records:
        if record['split'] == 'test' or record['over_32']:
            continue
        if len(record['labels']) > 1:
            if 'touch' in record['labels']:
                multi[record['split']].append(record)
            continue
        label = record['labels'][0] if record['labels'] else 'empty'
        pools[record['split'], label].append(record)
    rng = random.Random(42)
    order = ["empty", "put_back", "pickup", "touch"]
    for (split, label), pool in sorted(pools.items(), key=lambda p: (p[0][0], order.index(p[0][1]))):
        rng.shuffle(pool)
        for r in pool[:16 if split == 'train' else 6]:
            yield dict(r, target=label)


    for split, rows in sorted(multi.items()):
        rng.shuffle(rows)
        for r in rows[:8]:
            yield dict(r, target="multi")


def validate_video(path, events):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n, h = 0, hashlib.sha256()
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            h.update(image.tobytes())
            n += 1
        if not n or n != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or any(e['stop'] > n for e in events):
            raise ValueError(f'bad decoded frame count or support in {path.name}: {n}')
    finally:
        cap.release()
    return n, h.hexdigest()


def verify(rows, directory, download=False):
    seen, files = set(), set()
    for row in rows:
        if row['split'] not in ('train', 'validation') or row['over_32']:
            raise ValueError('excluded record')
        for rank, view in row['views'].items():
            name = row['id'] + '_' + rank + '.mp4'
            if Path(name).name != name or name in files:
                raise ValueError('bad local name')
            files.add(name)
            p = directory / name
            if download and not p.exists():
                with urlopen(BASE + view['path'], timeout=60) as response:
                    data = response.read()
                if 'sha256' in view and hashlib.sha256(data).hexdigest() != view['sha256']:
                    raise ValueError('unexpected video hash')
                p.write_bytes(data)
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if view.setdefault('sha256', digest) != digest:
                raise ValueError('video checksum mismatch')
            n, pixels = validate_video(p, view['events'])
            if view.setdefault('frames', n) != n or pixels in seen:
                raise ValueError('frame mismatch or duplicate decoded clip')
            seen.add(pixels)
            view['file'] = name
    return len(files)


def load(path):
    with open(path) as src:
        return [json.loads(line) for line in src]


def build(src):
    data = src.read_bytes() if src else urlopen(BASE + 'samples.json', timeout=120).read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('metadata digest mismatch')
    records = list(pairs(json.loads(data)['samples']))
    for split in ('train', 'validation', 'test'):
        rows = [r for r in records if r['split'] == split]
        print(split, len(rows), Counter(a for r in rows for a in r['labels']),
              'empty', sum(not r['labels'] for r in rows), 'flagged', sum(r['over_32'] for r in rows))
        payload = ''.join(json.dumps(r, separators=(',', ':'))+'\n' for r in rows).encode()
        (ROOT / (split+'.jsonl.gz')).write_bytes(gzip.compress(payload, mtime=0))
    return list(choose(records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--metadata', type=Path)
    args = parser.parse_args()
    manifest = ROOT / 'starter.jsonl'
    rows = build(args.metadata) if args.rebuild else load(manifest)
    if args.download:
        args.videos.mkdir(parents=True, exist_ok=True)
    print('Decoded views', verify(rows, args.videos, args.download))
    print(Counter((r['split'], r['target']) for r in rows))
    if args.rebuild:
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
