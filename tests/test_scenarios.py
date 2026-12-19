from _util import *  # noqa
from rtd.scenarios import BY_NAME, SCENARIOS, run_scenario


def test_every_scenario_behaves_exactly_as_documented():
    bad = []
    for s in SCENARIOS:
        r = run_scenario(s)
        if r.verdict == "FAIL":
            bad.append(f"{s.name}: {r.detail}")
    assert not bad, "\n".join(bad)


def test_the_library_is_balanced_and_honest():
    kinds = [s.expect for s in SCENARIOS]
    assert kinds.count("alert") >= 8 and kinds.count("no_alert") >= 4
    assert kinds.count("limitation_miss") >= 3 and kinds.count("limitation_false") >= 1
    assert all(s.note for s in SCENARIOS if s.expect.startswith("limitation"))     # every limitation says why
    assert len({s.name for s in SCENARIOS}) == len(SCENARIOS)


def test_staff_zone_is_what_stops_the_restocking_false_alarm():
    muted = run_scenario(BY_NAME["staff_restocking"])
    unmuted = run_scenario(BY_NAME["lim_restock_unmuted"])
    assert muted.staff_ids == {1} and not muted.alerts
    assert unmuted.alerts and not unmuted.staff_ids


def test_leaving_after_concealing_escalates_through_the_cooldown():
    r = run_scenario(BY_NAME["conceal_then_exit"])
    esc = [a for a in r.alerts if a.source == "escalation"]
    assert esc and "exit" in esc[0].headline.lower() or "door" in esc[0].headline.lower()
    assert esc[0].time_s > [a for a in r.alerts if not a.is_update][0].time_s


def test_one_incident_does_not_spam_the_reviewer():
    for name in ("pocket_theft", "bag_theft", "sweep_theft", "handoff_accomplice", "walkout"):
        r = run_scenario(BY_NAME[name])
        assert 1 <= len(r.alerts) <= 3, (name, [(a.time_s, a.source) for a in r.alerts])


def test_item_detector_off_changes_the_outcome_of_a_walkout():
    on = run_scenario(BY_NAME["walkout"])
    off = run_scenario(BY_NAME["lim_no_item_detector"])
    assert on.alerts and not off.alerts


def test_zone_cues_need_a_zone_map():
    import rtd.scenarios as S
    sc = S.BY_NAME["walkout"]
    plain = S.Scenario("walkout_nozones", "x", "x", sc.build, "no_alert", zones=False)
    assert not run_scenario(plain).alerts


# ------------------------------------------------------------------------- busy store
def test_a_thief_among_ten_people_is_the_only_one_who_alerts():
    import time
    t0 = time.time()
    r = run_scenario(BY_NAME["busy_store_theft"])
    assert time.time() - t0 < 30, "crowd simulation got slow: something is quadratic again"
    assert {a.track_id for a in r.alerts} == {7}                      # nine other people, zero alerts
    assert r.staff_ids == {6}                                          # the restocker is recognised as staff
    assert [a.priority for a in r.alerts][-1] == "P1"                  # walking out with the hidden item is urgent
    assert len({a.incident_id for a in r.alerts}) == 1                 # one story, one incident
    assert set(r.alerts[-1].related) <= {3, 4}                         # only the couple standing right beside them; never staff or walkers-by


def test_the_crowd_does_not_hide_or_change_the_detection():
    import rtd.scenarios as S
    alone = S.Scenario("alone", "x", "x", lambda: {7: S._crowd_thief(30, 440)}, "alert", target=7, zones=True,
                       must_kinds=("item_concealed_pocket",))
    crowded = run_scenario(BY_NAME["busy_store_theft"])
    solo = run_scenario(alone)
    t_solo = min(a.time_s for a in solo.alerts if a.track_id == 7)
    t_crowd = min(a.time_s for a in crowded.alerts if a.track_id == 7)
    assert abs(t_solo - t_crowd) <= 2.0


def test_the_odd_one_is_flagged_for_what_they_did_and_nobody_else_is():
    r = run_scenario(BY_NAME["busy_store_odd_one"])
    assert {a.track_id for a in r.alerts} == {7}
    a = r.alerts[0]
    assert "Stockroom" in a.headline and a.priority in ("P2", "P3") and a.where == ["Stockroom"]
    assert a.considerations and any("staff" in n.lower() for n in a.considerations)


def test_people_standing_shoulder_to_shoulder_in_a_queue_raise_nothing():
    r = run_scenario(BY_NAME["busy_store_queue"])
    assert not r.alerts and not r.staff_ids


def test_walkers_by_and_staff_are_not_called_accomplices():
    from rtd.scenarios import STORE, _background_crowd, _crowd_thief
    from rtd.zones import Scene
    mon, alerts = play({7: _crowd_thief(30, 440), **_background_crowd(440)}, use_rules=True,
                       scene=Scene.from_dict({**STORE, "rules": {}}, (1280, 720)))
    others = {o for c in mon.tracks[7].group_events for o in c.others} if 7 in mon.tracks else set()
    assert 6 not in others                                              # the staff member is never "shielding"
