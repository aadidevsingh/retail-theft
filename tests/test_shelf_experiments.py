from compare_shelves import compare
from frozen_shelf_control import control


def test_pairing_uses_frame_counts_and_rejects_mismatch():
    base = dict(time_s=1, sample=10, people=1, wrists=1, expired=[], invalid=0, proposals=[])
    box = dict(id=1, on_shelf=True, linked=False, result="multiple_wrists")
    crop = dict(base, views=2, proposals=[box, dict(box, id=2), dict(box, id=3, result="personal_veto")])
    interval = compare([base], [crop], 1, 1)["hand_regions"]["interval"]
    assert interval["samples_passing_distance"] == 1
    assert interval["updates_passing_distance"] == 2
    try:
        compare([base], [dict(crop, wrists=0)], 1, 1)
    except ValueError:
        return
    raise AssertionError("mismatched traces accepted")


def test_control_preserves_live_pose_inputs_and_freezes_only_the_shelf():
    class Pose:
        def update(self, frame):
            return "pose-" + frame

    class Observer:
        def update(self, time, frame, people, trace):
            trace.update(view=frame, pose=people)

    rows = list(control([(0, 0, "a"), (1, .1, "b")], Pose(), Observer(), "frozen"))
    assert rows == [{"sample": 0, "view": "frozen", "pose": "pose-a"},
                    {"sample": 1, "view": "frozen", "pose": "pose-b"}]
