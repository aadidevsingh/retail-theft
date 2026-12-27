from types import SimpleNamespace
import numpy as np

from rtd.hand_regions import regions, merge, predict_regions
from shelf_audit import summarize


def test_views_clip_reuse_and_skip_invalid():
    def hand(x, y):
        return (1, "left"), (x, y), None, 20
    assert regions((100, 150, 3), []) == []
    views = regions((100, 150, 3), [hand(0, 0), hand(30, 30), hand(149, 99), hand(-1, 2)])
    assert views == [(0, 0, 64), (86, 36, 64)]
    assert regions((32, 32, 3), [hand(31, 30)]) == [(0, 0, 32)]


def test_merge_prefers_confident_box_and_preserves_neighbours():
    a = np.array([10, 10, 20, 20])
    b = a + 1
    c = a + 11
    boxes = merge([(0.4, a), (0.6, b), (0.5, c), (0.9, np.zeros(4))])
    assert np.array_equal(boxes, [b, c])


def test_region_offsets_batching_and_artificial_edges():
    class Array:
        def __init__(self, a):
            self.a = np.array(a)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class Model:
        def __init__(self):
            self.calls = []

        def predict(self, crops, **kwargs):
            self.calls.append(len(crops))
            assert kwargs["conf"] == 0.25 and kwargs["imgsz"] == 320
            boxes = SimpleNamespace(xyxy=Array([[0, 3, 8, 9], [5, 5, 15, 15]]),
                                    conf=Array([.5, .7]))
            return [SimpleNamespace(boxes=boxes) for _ in crops]

    model = Model()
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    assert predict_regions(model, frame, []).shape == (0, 4)
    boxes = predict_regions(model, frame, [(30, 10, 64)] * 9)
    assert model.calls == [8, 1]
    assert np.array_equal(boxes, [[35, 15, 45, 25]])
    assert len(predict_regions(model, frame, [(0, 0, 64)])) == 2


def test_frames_without_wrist_skip_region_inference():
    frames = [dict(sample=i, people=1, wrists=n, views=n, invalid=0, expired=[], proposals=[])
              for i, n in enumerate([0, 2])]
    result = summarize(frames)
    assert result["crops"] == 2 and result["inference_frames"] == 1
    for frame in frames:
        del frame["views"]
    assert summarize(frames)["inference_frames"] == 2
