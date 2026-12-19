import csv
import tempfile
from pathlib import Path

from _util import *  # noqa
from rtd.data import build_dataset, load_annotations, split_videos, window_label, window_ranges
from rtd.metrics import pick_threshold
from rtd.objects import items_near_wrists


# ---------------------------------------------------------------- object geometry
def _person():
    kp = synth_track("normal", 5, np.random.default_rng(0))[0].copy()
    kp[:, 2] = 0.9
    return kp, (kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max())


def _box(p, s=12):
    return [p[0] - s, p[1] - s, p[0] + s, p[1] + s]


def test_item_at_wrist_is_detected_per_hand():
    kp, pb = _person()
    assert items_near_wrists(kp, [_box(kp[9, :2])], pb) == (1.0, 0.0)
    assert items_near_wrists(kp, [_box(kp[10, :2])], pb) == (0.0, 1.0)


def test_no_object_means_visible_hands_are_empty():
    kp, pb = _person()
    assert items_near_wrists(kp, [], pb) == (0.0, 0.0)
    assert items_near_wrists(kp, [_box(kp[0, :2] + [0, -400])], pb) == (0.0, 0.0)


def test_huge_boxes_such_as_shelves_are_ignored():
    kp, pb = _person()
    assert items_near_wrists(kp, [[pb[0] - 5, pb[1] - 5, pb[2] + 5, pb[3] + 5]], pb) == (0.0, 0.0)


def test_hidden_wrist_is_unknown_not_empty():
    kp, pb = _person()
    kp[10, 2] = 0.1
    res = items_near_wrists(kp, [_box(kp[9, :2])], pb)
    assert res[0] == 1.0 and np.isnan(res[1])


# ---------------------------------------------------------------- data
def test_window_labels_respect_time_and_track():
    iv = [(2.0, 5.0, 3)]
    assert window_label(1, 2.0, 5.0, iv, 3) == 1
    assert window_label(1, 2.0, 5.0, iv, 9) == 0          # a bystander in the same interval is NOT positive
    assert window_label(1, 7.0, 10.0, iv, 3) == 0         # outside the interval
    assert window_label(1, 7.0, 10.0, [], 3) == 1         # no annotation: weak clip-level label
    assert window_label(0, 2.0, 5.0, iv, 3) == 0          # normal video is never positive


def test_annotation_csv_with_and_without_track_column():
    d = Path(tempfile.mkdtemp())
    (d / "a.csv").write_text("video,start_s,end_s\nclip1.mp4,2,5\n")
    (d / "b.csv").write_text("video,start_s,end_s,track_id\nclip1,2,5,3\n")
    assert load_annotations(d / "a.csv")["clip1"] == [(2.0, 5.0, None)]
    assert load_annotations(d / "b.csv")["clip1"] == [(2.0, 5.0, 3)]


def test_windows_skip_tracking_gaps():
    fr = np.array(list(range(0, 20)) + list(range(60, 80)))     # a 40-frame hole in the middle
    spans = list(window_ranges(fr, 32, 4))
    assert all(fr[e - 1] - fr[s] + 1 <= 48 for s, e in spans)


def test_dataset_split_has_no_video_leakage_and_mirrors_training_only():
    d = tempfile.mkdtemp()
    ann = selftest_make(d)
    ds = build_dataset(d + "/p", 32, 8, load_annotations(ann), flip=True)
    tr_v, va_v, te_v = split_videos(ds.video_labels)
    assert not (set(tr_v) & set(va_v)) and not (set(tr_v) & set(te_v)) and not (set(va_v) & set(te_v))
    assert len(tr_v) + len(va_v) + len(te_v) == len(ds.video_names)
    for v in (va_v, te_v):                                     # both classes present in held-out sets
        assert set(ds.video_labels[v]) == {0, 1}
    assert (ds.aug == 1).sum() == (ds.aug == 0).sum()          # every window has one mirrored twin


def selftest_make(d):
    import selftest
    return selftest.make_synthetic(d + "/p", 20, 20)


# ---------------------------------------------------------------- threshold choice
def test_threshold_sits_inside_the_safe_plateau_not_on_its_edge():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(60)].astype(int)
    p = np.r_[rng.uniform(0.0, 0.2, 200), rng.uniform(0.7, 0.99, 60)]    # perfectly separable
    thr = pick_threshold(y, p, 0.8)
    assert 0.2 < thr < 0.7, thr                                          # between the classes, with margin
    assert ((p[y == 1] >= thr).all()) and ((p[y == 0] < thr).all())


def test_threshold_falls_back_to_best_f1_when_precision_target_is_unreachable():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)                                                  # useless scores
    assert 0.0 <= pick_threshold(y, p, 0.99) <= 1.0
