"""Check published file hashes across all RetailAction partitions without fetching videos."""
from collections import defaultdict, Counter
import gzip
import json
from urllib.request import urlopen
import re

from interactions import ROOT, BASE, load


def published():
    url = BASE.replace('/datasets/', '/api/datasets/').replace('/resolve/', '/tree/') + 'data?recursive=true&limit=1000'
    while url:
        if not url.startswith('https://huggingface.co/api/datasets/Voxel51/RetailAction/tree/'):
            raise ValueError('unexpected pagination link')
        with urlopen(url, timeout=60) as response:
            data = json.load(response)
            match = re.search(r'<([^>]+)>; rel="next"', response.headers.get('Link',''))
        for entry in data:
            if entry['type'] == 'file':
                yield entry['path'], entry['lfs']['oid']
        url = match.group(1) if match else None


def main():
    media = dict(published())
    groups = defaultdict(list)
    for split in ('train', 'validation', 'test'):
        with gzip.open(ROOT/(split+'.jsonl.gz')) as src:
            for r in map(json.loads, src):
                for v in r['views'].values():
                    groups[media[v['path']]].append(r['id'])
    for r in load(ROOT/'starter.jsonl'):
        for v in r['views'].values():
            if v['sha256'] != media[v['path']]:
                raise ValueError('local clip differs from publisher')
    repeated = [ids for ids in groups.values() if len(ids) > 1]
    cross = [ids for ids in repeated if len({i.split('_')[0] for i in ids}) > 1]
    print(json.dumps(dict(files=len(media), unique_hashes=len(groups), repeated=len(repeated),
                          cross_partition=cross, starter_hashes_verified=True), indent=2))


if __name__ == '__main__':
    main()
