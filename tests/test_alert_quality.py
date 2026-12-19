from _util import *  # noqa
from rtd.assess import assess, priority_of
from rtd.cues import Cue
from rtd.scenarios import BY_NAME, run_scenario


def C(kind, sev, ongoing=False):
    return Cue(kind, kind, 1.0, 2.0, sev, ongoing=ongoing)


def test_one_story_is_one_incident_with_rising_priority():
    r = run_scenario(BY_NAME["conceal_then_exit"])
    assert len({a.incident_id for a in r.alerts}) == 1 and r.alerts[0].incident_id.startswith("INC-")
    prios = [a.priority for a in r.alerts]
    assert prios[0] == "P2" and prios[-1] == "P1"                       # reaching the door makes it urgent
    assert r.alerts[-1].where == ["Door"] and "Door" in r.alerts[-1].summary


def test_different_people_get_different_incidents_and_partners_are_listed():
    r = run_scenario(BY_NAME["handoff_accomplice"])
    assert {a.track_id for a in r.alerts} == {2} and all(a.related == [1] for a in r.alerts)
    assert "Person #2" in r.alerts[0].summary


def test_summary_does_not_repeat_the_zone_the_headline_names():
    a = run_scenario(BY_NAME["restricted_entry"]).alerts[0]
    assert a.summary.count("Stockroom") == 1


def test_priority_rules():
    assert priority_of([C("left_without_checkout", .85)], "medium", []) == "P1"
    assert priority_of([C("item_concealed_pocket", .9)], "high", ["exit"]) == "P1"     # standing at the exit right now
    assert priority_of([C("item_concealed_pocket", .9)], "high", ["watch"]) == "P2"
    assert priority_of([C("scanning", .5)], "low", ["exit"]) == "P3"                   # no evidence: never urgent


def test_a_partly_hidden_person_lowers_confidence_and_says_why():
    cues = [C("item_concealed_pocket", .9), C("scanning", .5)]
    clear, _ = assess(cues, True, visibility=1.0)
    hazy, notes = assess(cues, True, visibility=0.4)
    order = ["low", "medium", "high"]
    assert order.index(hazy) == order.index(clear) - 1
    assert any("40%" in n for n in notes)


def test_monitor_measures_visibility_from_the_pose():
    kp, held, bag = BY_NAME["pocket_theft"].build()[1]
    kp = kp.copy()
    kp[60:110, 5:7, 2] = 0.05                    # both shoulders lost for 5 s (someone walked in front)
    mon, alerts = play({1: (kp, held, bag)}, use_rules=True)
    assert all(a.visibility <= 1.0 for a in alerts)
    assert mon._visibility(mon.tracks[1], seconds=3.0) <= 1.0
    low = [a for a in alerts if a.visibility < 0.6]
    for a in low:
        assert any("clearly in view" in n for n in a.considerations)
