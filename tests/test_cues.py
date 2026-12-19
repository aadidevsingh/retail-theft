import json
import tempfile

from _util import *  # noqa
from rtd.cues import CueConfig, extract_cues, explain, risk_score

N, A, B = 160, 60, 92


def _theft(style, seed):
    return synth_track("theft", N, np.random.default_rng(seed), seg=(A, B), style=style, with_bag=True, forced=[])


def test_item_into_pocket_comes_out_empty():
    kp, held, bag = _theft("pocket_item", 3)
    cues = extract_cues(kp, times(N), held, bag=bag)
    hit = [c for c in cues if c.kind == "item_concealed_pocket"]
    assert hit, [c.kind for c in cues]
    assert "came out with no visible item" in hit[0].text
    assert hit[0].t_start < B / FPS + 1 and hit[0].t_end > A / FPS
    head, lines = explain(cues)
    assert "pocket" in head and any("picked up an item" in l for l in lines)   # the story includes the pick-up


def test_item_into_bag():
    kp, held, bag = _theft("bag_item", 8)
    cues = extract_cues(kp, times(N), held, bag=bag)
    assert any(c.kind == "item_concealed_bag" and "went into a bag" in c.text for c in cues), [c.kind for c in cues]


def test_carrying_a_bag_is_not_concealment():
    found = 0
    for seed in range(1000, 1060):
        kp, held, bag = synth_track("normal", N, np.random.default_rng(seed), with_bag=True)
        if np.nanmax(np.nanmean(bag, axis=0)) > 0.8:           # a shopper whose one hand stays on a bag strap
            found += 1
            for c in extract_cues(kp, times(N), held, bag=bag):
                # detector noise may add tiny low-severity blips, but never a real concealment cue
                assert not (c.kind == "item_concealed_bag" or ("bag" in c.kind and c.severity >= 0.3)), (seed, c.text)
    assert found >= 10, "test data should contain carriers"


def _static_person(n=140):
    kp = synth_track("normal", n, np.random.default_rng(5), forced=[])
    return kp, np.zeros((n, 2))                                # item detector says: nothing in either hand


def test_detector_flicker_does_not_turn_a_long_carry_into_a_new_visit():
    kp, held = _static_person()
    bag = np.zeros((140, 2)); bag[0:60, 0] = 1; bag[67:130, 0] = 1     # 6-frame detector dropout mid-carry
    assert not [c for c in extract_cues(kp, times(140), held, bag=bag) if "bag" in c.kind]


def test_a_hand_that_really_goes_to_the_bag_is_still_noticed():
    kp, held = _static_person()
    bag = np.zeros((140, 2)); bag[67:100, 0] = 1                        # away from the bag for 6 s, then goes to it
    cues = [c for c in extract_cues(kp, times(140), held, bag=bag) if "bag" in c.kind]
    assert cues and cues[0].t_start > 6.0


def test_taking_a_phone_out_is_not_concealment():
    ok = 0
    for seed in range(10):
        kp, held = synth_track("normal", 120, np.random.default_rng(seed), with_held=True, forced=[("phone", 40, 52)])
        cues = extract_cues(kp, times(120), held)
        assert not any(c.kind.startswith("item_concealed") for c in cues)
        ok += any(c.kind == "item_retrieved" for c in cues)
    assert ok >= 7


def test_never_claims_empty_without_an_item_detector():
    kp, held, bag = _theft("pocket_item", 3)
    cues = extract_cues(kp, times(N), held=None)
    assert cues and not any(c.kind.startswith("item_concealed") for c in cues)
    assert not any("no visible item" in c.text or "empty" in c.text for c in cues)
    assert any("item status unknown" in c.text for c in cues)


def test_single_stray_detection_does_not_make_an_empty_hand_hold_an_item():
    kp, held = synth_track("normal", 120, np.random.default_rng(2), with_held=True, forced=[("pocket", 40, 52)])
    held = np.zeros((120, 2)); held[38, :] = 1.0               # one flicker right before the hand goes in
    cues = extract_cues(kp, times(120), held)
    assert not any(c.kind.startswith("item_concealed") for c in cues)


def test_unfinished_concealment_is_marked_ongoing():
    kp, held, bag = _theft("pocket_item", 3)
    cut = A + 16                                               # hand is still in the pocket here
    cues = extract_cues(kp[:cut], times(cut), held[:cut], bag=bag[:cut])
    ongoing = [c for c in cues if c.kind.startswith("item_concealed")]
    assert ongoing and ongoing[0].ongoing and "has not come out" in ongoing[0].text
    assert ongoing[0].severity < 0.9


def test_risk_score_does_not_stack_repeats():
    kp, held, bag = _theft("pocket_item", 3)
    cues = extract_cues(kp, times(N), held, bag=bag)
    r = risk_score(cues)
    assert 0.85 < r <= 1.0 and risk_score([]) == 0.0
    assert risk_score(cues + cues) == r


def test_cue_config_json_roundtrip_and_typo_protection():
    d = tempfile.mkdtemp()
    p = d + "/c.json"
    json.dump({"min_zone_s": 0.8, "waist_y": [-0.4, 0.2]}, open(p, "w"))
    c = CueConfig.from_json(p)
    assert c.min_zone_s == 0.8 and c.waist_y == (-0.4, 0.2) and c.pocket_lateral == CueConfig().pocket_lateral
    json.dump(json.loads(CueConfig().to_json()), open(p, "w"))
    assert CueConfig.from_json(p) == CueConfig()
    json.dump({"min_zone": 1}, open(p, "w"))
    try:
        CueConfig.from_json(p)
        raise AssertionError("a misspelled setting must be rejected, not ignored")
    except ValueError:
        pass
