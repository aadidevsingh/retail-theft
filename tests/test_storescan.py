import dataclasses
import tempfile
from pathlib import Path

from _util import *  # noqa
from rtd.monitor import TheftMonitor
from rtd.scan_scenarios import ANOMALIES, FRAME, SCENE, baseline_profile, normal_day, scan_tracks
from rtd.scenarios import BY_NAME, stream
from rtd.storescan import AreaMap, Dist, Finding, StoreProfile, StoreScanner


# ------------------------------------------------------------------------------- statistics
def test_dist_is_robust_to_outliers_and_orders_values_sensibly():
    rng = np.random.default_rng(0)
    xs = list(rng.lognormal(np.log(8), 0.4, 300)) + [900.0, 1200.0]          # a few absurd outliers must not distort "typical"
    d = Dist.from_samples(xs)
    assert 7 < d.q50 < 9 and d.z(8) < 0.5 < d.z(40) < d.z(200)
    assert d.one_in(40) < d.one_in(80)                                        # rarer the further out
    assert Dist.from_samples([]).n == 0                                       # no data: harmless, not a crash


def test_the_whole_store_is_covered_by_zones_and_floor_cells():
    am = AreaMap(SCENE, FRAME)
    assert am.state(1180, 540)[0] == "Door" and am.state(780, 560)[0] == "Tills"
    st, label = am.state(450, 650)
    assert st == "floor" and label.startswith("aisle ")
    labels = {am.state(x, y)[1] for x in range(20, 1280, 100) for y in range(20, 720, 100)}
    assert len(labels) > 12                                                    # distinct places everywhere, not one big blob
    assert AreaMap(None, FRAME).state(100, 100)[0] == "floor"                   # no zone map: still scans the floor


# ------------------------------------------------------------------------------- learning
def test_learning_needs_no_theft_examples_and_records_only_numbers():
    prof = baseline_profile()
    assert prof.people > 200 and 0.4 < prof.hours < 0.6
    for key in ("stay", "speed", "tort", "still:floor", "dwell:Premium shelves", "dwell:Tills"):
        assert prof.dists[key]["n"] >= 20, key
    assert prof.transitions["floor"]["Tills"] > 50
    assert any(v["R"] > 0.8 and v["rx"] > 0 for v in prof.flow.values())          # customers all flow left to right
    d = Path(tempfile.mkdtemp()) / "p.json"
    prof.save(d)
    raw = d.read_text()
    assert len(raw) < 100_000                                                    # a few KB of statistics, not footage
    import json
    doc = json.loads(raw)
    assert set(doc) == {"frame_size", "grid", "hours", "people", "dists", "counts", "transitions", "flow", "scene", "version"}
    assert doc["people"] == prof.people and isinstance(doc["people"], int)       # a head-count, never an identity
    for banned in ("kpts", "keypoint", "image", "pixel", "face", "track_id", "skeleton"):
        assert banned not in raw, banned                                          # no skeletons, images or identities in the profile
    back = StoreProfile.load(d)
    assert back.dists == prof.dists and back.frame_size == prof.frame_size and back.grid == prof.grid


def test_a_scanner_that_already_has_a_profile_cannot_be_asked_to_build_one():
    try:
        StoreScanner(baseline_profile(), scene=SCENE).build_profile()
        raise AssertionError("should refuse")
    except RuntimeError:
        pass


def test_a_short_baseline_makes_the_scanner_more_conservative():
    prof = baseline_profile()
    assert StoreScanner(dataclasses.replace(prof, hours=0.1)).margin == 2
    assert StoreScanner(dataclasses.replace(prof, hours=1.0)).margin == 1
    assert StoreScanner(dataclasses.replace(prof, hours=5.0)).margin == 0
    cov = dataclasses.replace(prof, hours=0.1).coverage()
    assert cov["hours"] == 0.1 and "stay" in cov["scored_distributions"]


# ------------------------------------------------------------------------------- finding anomalies
def _crowd_with(name, seed=7):
    fn, want = ANOMALIES[name]
    crowd = normal_day(seed, 12, 1600)                       # a busy day the profile has never seen
    extra = fn(150, 1600)
    if isinstance(extra, dict):
        ids = {100 + i for i in extra}
        crowd.update({100 + i: t for i, t in extra.items()})
    else:
        ids = {100}
        crowd[100] = extra
    return crowd, ids, want


def test_every_kind_of_anomaly_is_found_in_a_busy_store_and_nobody_else_is_flagged():
    prof = baseline_profile()
    for name in ANOMALIES:
        crowd, ids, want = _crowd_with(name)
        sc = scan_tracks(crowd, prof)
        got = {f.kind for f in sc.history if f.track_id in ids or f.scope != "person"}
        assert want & got, (name, sorted(got))
        wrongly = [(f.kind, f.track_id) for f in sc.history if f.scope == "person" and f.track_id not in ids]
        assert not wrongly, (name, wrongly)                   # eleven ordinary people stay unflagged


def test_ordinary_days_it_has_never_seen_produce_no_findings():
    prof = baseline_profile()
    total_min, found = 0.0, []
    for seed in (31, 32, 33, 34):
        sc = scan_tracks(normal_day(seed, 90, 6000), prof)
        total_min += 6000 / 10 / 60
        found += [(f.kind, f.track_id, round(f.t_start)) for f in sc.history]
    assert total_min == 40.0 and not found, found


def test_findings_explain_how_unusual_they_are_in_plain_words():
    crowd, ids, _ = _crowd_with("loitering")
    f = next(f for f in scan_tracks(crowd, baseline_profile()).history if f.kind == "loitering")
    assert f.category == "security" and f.scope == "person" and f.track_id == 100
    assert "standing still" in f.text and "typical" in f.text and "95%" in f.text
    assert f.evidence["value"] > 2 * f.evidence["typical"] and f.evidence["n"] >= 100
    assert 0.3 <= f.score <= 1.0 and f.priority in ("P2", "P3") and f.to_dict()["priority"] == f.priority


def test_a_person_on_the_floor_is_a_safety_finding_and_urgent():
    crowd, ids, _ = _crowd_with("person_down")
    f = next(f for f in scan_tracks(crowd, baseline_profile()).history if f.kind == "person_down")
    assert f.category == "safety" and f.priority == "P1" and "lying on the floor" in f.text and f.score == 1.0


def test_crowds_are_zone_level_findings_not_blamed_on_a_person():
    crowd, ids, _ = _crowd_with("crowd")
    sc = scan_tracks(crowd, baseline_profile())
    zone_level = [f for f in sc.history if f.scope == "zone"]
    assert zone_level and all(f.track_id is None for f in zone_level)
    assert any(f.kind in ("crowd_hotspot", "stationary_cluster") for f in zone_level)


def test_staff_can_be_excluded_from_scanning():
    crowd, ids, _ = _crowd_with("loitering")
    quiet = scan_tracks(crowd, baseline_profile(), ignore=ids)
    assert not [f for f in quiet.history if f.track_id in ids]


def test_a_brief_oddity_closes_again_when_it_stops():
    crowd, ids, _ = _crowd_with("running")
    sc = scan_tracks(crowd, baseline_profile())
    run = [f for f in sc.history if f.kind == "running"]
    assert run and run[0].t_last - run[0].t_start < 15           # running is a short event
    assert not any(f.kind == "running" for f in sc.open.values())  # and it closed again


def test_learning_mode_only_observes():
    sc = StoreScanner(None, scene=SCENE, frame_size=FRAME)
    for f in range(200):
        assert sc.update(f, f / 10, [], ignore=()) == []
    assert sc.open == {} and sc.history == []


# ------------------------------------------------------------------------------- inside the monitor
class _FakeScanner:
    def __init__(self, finding):
        self.finding = finding

    def update(self, *a, **k):
        return []

    def open_for(self, tid):
        return [self.finding] if tid == self.finding.track_id else []


def _run(sc, scanner):
    mon = TheftMonitor(fps=FPS, use_rules=True, scene=SCENE, cooldown_s=30, scanner=scanner)
    return [a for _, _, _, al in stream(sc, sc.build(), mon) for a in al]


def test_the_monitor_gives_the_alert_storescans_second_opinion():
    f = Finding("SCAN-001", "loitering", "security", "person", 1, "Premium shelves", 0.8,
                "Has been at Premium shelves for 40 s; a typical visit is 12 s", {"value": 40.0}, 0.0, 12.0, (300, 500))
    sc = BY_NAME["pocket_theft"]
    plain = " ".join(l for a in _run(sc, None) for l in a.explanation)
    alerts = _run(sc, _FakeScanner(f))
    text = " ".join(l for a in alerts for l in a.explanation)
    assert "Unusual for this store" not in plain
    assert "Unusual for this store: Has been at Premium shelves" in text
    assert any(c.kind == "unusual_for_store" and 0.3 <= c.severity <= 0.5 for a in alerts for c in a.cues)
    assert any("Unusual is not the same as wrong" in n for a in alerts for n in a.considerations)


def test_scanning_does_not_disturb_theft_alerts_in_a_busy_store():
    sc = BY_NAME["busy_store_theft"]
    plain = [(a.track_id, a.source, round(a.time_s, 1)) for a in _run(sc, None)]
    scanned = [(a.track_id, a.source, round(a.time_s, 1)) for a in _run(sc, StoreScanner(baseline_profile(), scene=SCENE, frame_size=FRAME))]
    assert {t for t, _, _ in scanned} == {7}                   # still only the thief
    assert scanned[0][:2] == plain[0][:2] and abs(scanned[0][2] - plain[0][2]) <= 1.0
