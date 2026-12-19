from _util import *  # noqa
from rtd.monitor import TheftMonitor


def _tracks(thief_style="pocket_item", seed=3, n=170):
    rng = np.random.default_rng(seed)
    thief = synth_track("theft", n, rng, seg=(60, 92), style=thief_style, with_bag=True, forced=[])
    bystander = synth_track("normal", n, np.random.default_rng(seed + 1), with_bag=True, forced=[("phone", 40, 52)])
    return {1: thief, 2: bystander}


def test_rules_alert_names_the_behaviour_and_ignores_the_bystander():
    alerts = run_monitor(_tracks(), use_rules=True)
    assert {a.track_id for a in alerts} == {1}
    first = alerts[0]
    assert first.source == "rules" and first.risk >= 0.75
    assert "went into the pocket" in first.headline and first.explanation


def test_follow_up_update_reports_how_an_unfinished_concealment_ended():
    alerts = run_monitor(_tracks(), use_rules=True)
    assert [a.is_update for a in alerts] == [False, True]
    assert "has not come out" in alerts[0].headline
    assert "came out with no visible item" in alerts[1].headline


def test_cooldown_prevents_alert_spam():
    assert sum(not a.is_update for a in run_monitor(_tracks(), use_rules=True)) == 1


def test_bag_theft_is_caught_by_rules_when_the_detector_sees_the_bag():
    alerts = run_monitor(_tracks("bag_item", seed=8), use_rules=True)
    assert any(a.track_id == 1 and "bag" in " ".join(a.explanation) for a in alerts)
    assert not any(a.track_id == 2 for a in alerts)


def test_normal_people_raise_no_alerts():
    for seed in range(8):
        r = np.random.default_rng(seed)
        tracks = {i: synth_track("normal", 150, r, with_bag=True) for i in (1, 2)}
        assert not run_monitor(tracks, use_rules=True), seed


def test_model_alert_attributes_a_weight_to_each_behaviour():
    # a dummy "model" that fires when the hand is near the waist/pocket for a while
    def scorer(W):
        return (W[:, :, 40:42].min(2).min(1) < 0.45).astype(float) * 0.95   # cols 40-41: wrist -> waist-centre distance
    alerts = run_monitor(_tracks(), scorer=scorer, win=32, threshold=0.5)
    thief = [a for a in alerts if a.track_id == 1 and a.source.startswith("model") and not a.is_update]
    assert thief, [(a.track_id, a.source) for a in alerts]
    by_kind = {c.kind: c.contribution for c in thief[0].cues if c.contribution is not None}
    assert by_kind.get("item_concealed_pocket", 0) > 0.5          # editing the concealment out kills the score
    assert by_kind.get("scanning", 1.0) < 0.1                     # this dummy model ignores head movement


def test_model_only_alert_without_named_behaviour_says_so():
    always_high = lambda W: np.full(len(W), 0.9)
    r = np.random.default_rng(0)
    alerts = run_monitor({1: synth_track("normal", 120, r, with_bag=True, forced=[])}, scorer=always_high, win=32)
    assert alerts and "no specific named behaviour identified" in alerts[0].headline


def test_monitor_needs_something_to_run():
    try:
        TheftMonitor()
        raise AssertionError("no scorer and no rules should be rejected")
    except ValueError:
        pass


def test_stale_tracks_are_forgotten():
    tr = _tracks()
    mon = TheftMonitor(fps=FPS, use_rules=True)
    from rtd.monitor import Detection
    k = tr[1][0]
    for f in range(40):
        mon.update(f, f / FPS, [Detection(1, (0, 0, 1, 1), k[f])])
    assert 1 in mon.tracks
    mon.update(200, 20.0, [])
    assert 1 not in mon.tracks and 1 not in mon.current_cues
