"""RetailAction paired-view conversion (interactions.py).

The conversion/validation tests run anywhere. The two dataset-integrity
tests need the RetailAction index files (starter.jsonl, *.jsonl.gz),
which are third-party data under the Standard.AI licence and are
deliberately not in this repository (see benchmarks/interactions/
README.md) -- those tests skip when the files are absent instead of
failing a fresh clone, and run in full where the data is present.
"""
from copy import deepcopy
from collections import Counter
import gzip
import json

from interactions import ROOT, pairs, load


def _dataset_present(*names):
    """True if the excluded dataset files exist; skip the test if not.

    Under pytest this is a real skip. Under tests/run_tests.py (no
    pytest required) the test returns early -- it still counts in the
    runner total, so the pure tests above are the ones a fresh clone
    actually exercises.
    """
    missing = [name for name in names if not (ROOT / name).exists()]
    if not missing:
        return True
    try:
        import pytest
    except ImportError:
        return False
    pytest.skip(f"RetailAction data not in repo: {', '.join(missing)}")


def source(rank):
    return dict(split='train', sample_id='000000', group={'_id': {'$oid': 'g'}, 'name': rank},
                filepath=rank + '.mp4', actions={'detections': [dict(label='put', support=[1, 4])]},
                interaction_points={'detections': [dict(label='put', interaction_x=.1, interaction_y=.9)]})


def test_frame_conversion_and_view_specific_support():
    a, b = source('rank0'), source('rank1')
    b['actions']['detections'][0]['support'] = [2, 5]
    row, = pairs([b, a])
    assert row['views']['rank0']['events'][0] == dict(label='put_back', start=0, stop=4, x=.1, y=.9)
    assert row['views']['rank1']['events'][0]['start'] == 1


def test_invalid_pairs_and_point_alignment():
    a, b = source('rank0'), source('rank1')
    cross = dict(b, split='validation')
    bad = deepcopy(b)
    bad['interaction_points']['detections'][0]['label'] = 'touch'
    other = deepcopy(b)
    other['interaction_points']['detections'][0]['interaction_y'] = float('nan')
    for rows in ([a], [a, a], [a, cross], [a, bad], [a, other]):
        try:
            list(pairs(rows))
        except ValueError:
            continue
        raise AssertionError("corrupt pair passed")


def test_starter_partition_and_label_alignment():
    if not _dataset_present('starter.jsonl'):
        return
    rows = load(ROOT / 'starter.jsonl')
    assert Counter(r['split'] for r in rows) == {'train': 72, 'validation': 21}
    assert len({r['id'] for r in rows}) == 93
    assert len({v['sha256'] for r in rows for v in r['views'].values()}) == 186
    for row in rows:
        assert set(row['views']) == {'rank0', 'rank1'}
        for view in row['views'].values():
            assert [e['label'] for e in view['events']] == row['labels']
            assert all(0 <= e['start'] < e['stop'] <= view['frames'] for e in view['events'])


def test_complete_source_partition_integrity():
    if not _dataset_present('train.jsonl.gz', 'validation.jsonl.gz', 'test.jsonl.gz'):
        return
    paths = set()
    ids = set()
    for split, expected in [('train', 17222), ('validation', 1277), ('test', 2501)]:
        with gzip.open(ROOT / (split + '.jsonl.gz')) as src:
            rows = list(map(json.loads, src))
        assert len(rows) == expected
        for row in rows:
            assert row['split'] == split and row['id'] not in ids
            ids.add(row['id'])
            for view in row['views'].values():
                assert view['path'] not in paths
                paths.add(view['path'])
    assert len(paths) == 42000
