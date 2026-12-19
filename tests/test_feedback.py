import json
import subprocess
import sys
import tempfile
from pathlib import Path

from _util import *  # noqa
from rtd.feedback import (format_summary, latest_outcomes, load_outcomes, record_outcome, suggest_threshold,
                          summarise)
from rtd.report import group_incidents, write_report


def _rows(confirmed=0, innocent=0, unsure=0):
    out, n = [], 0
    for outcome, count in (("confirmed", confirmed), ("innocent", innocent), ("unsure", unsure)):
        for _ in range(count):
            n += 1
            out.append({"incident_id": f"INC-{n:03d}", "outcome": outcome})
    return out


# ------------------------------------------------------------------------------- recording
def test_outcomes_are_appended_to_jsonl_and_read_back():
    p = Path(tempfile.mkdtemp()) / "alerts" / "feedback.jsonl"          # parent folder is created
    assert load_outcomes(p) == []                                       # nobody has reviewed anything yet
    row = record_outcome(p, "INC-001", "Confirmed", reviewer="sam", note="left without paying")
    record_outcome(p, "INC-002", "innocent", note="own phone")
    rows = load_outcomes(p)
    assert [r["outcome"] for r in rows] == ["confirmed", "innocent"]   # case is normalised
    assert rows[0]["reviewer"] == "sam" and rows[0]["note"] == "left without paying" and rows[0]["recorded_at"]
    assert row["incident_id"] == "INC-001" and len(p.read_text().splitlines()) == 2


def test_re_reviewing_an_incident_overrides_but_keeps_the_history():
    p = Path(tempfile.mkdtemp()) / "feedback.jsonl"
    record_outcome(p, "INC-001", "unsure")
    record_outcome(p, "INC-001", "innocent", note="paid at self-checkout, till camera shows it")
    rows = load_outcomes(p)
    assert len(rows) == 2                                               # history is never rewritten
    assert latest_outcomes(rows)["INC-001"]["outcome"] == "innocent"    # ...but the latest call counts
    s = summarise(rows)
    assert (s["reviewed"], s["records"], s["innocent"], s["unsure"]) == (1, 2, 1, 0)


def test_bad_outcomes_and_corrupt_lines_are_rejected_loudly():
    p = Path(tempfile.mkdtemp()) / "feedback.jsonl"
    for incident, outcome in (("INC-001", "guilty"), ("", "confirmed"), ("  ", "innocent")):
        try:
            record_outcome(p, incident, outcome)
            raise AssertionError("should refuse")
        except ValueError:
            pass
    p.write_text(json.dumps({"incident_id": "INC-001", "outcome": "confirmed"}) + "\nnot json\n")
    try:
        load_outcomes(p)
        raise AssertionError("should refuse")
    except ValueError as e:
        assert ":2:" in str(e)                                          # says which line is bad


# ------------------------------------------------------------------------------- precision + heuristic
def test_precision_counts_only_confirmed_over_labelled():
    s = summarise(_rows(confirmed=7, innocent=3, unsure=10))
    assert s["precision"] == 0.7 and s["labelled"] == 10 and s["reviewed"] == 20
    assert summarise(_rows(unsure=5))["precision"] is None              # unsure alone says nothing about precision
    assert "Precision: n/a" in format_summary(summarise([]))


def test_too_few_reviews_never_moves_the_threshold():
    s = summarise(_rows(confirmed=0, innocent=5))                       # dreadful precision, tiny sample
    assert s["suggested_threshold"] == 0.75 and s["threshold_change"] == 0
    assert "review at least 20" in s["reason"]
    assert summarise(_rows(confirmed=19, innocent=0))["suggested_threshold"] == 0.75
    assert summarise(_rows(confirmed=0, innocent=5), min_labelled=5)["suggested_threshold"] == 0.85


def test_low_precision_raises_the_bar_and_healthy_precision_keeps_it():
    assert summarise(_rows(confirmed=10, innocent=20))["suggested_threshold"] == 0.85    # 33%: +0.10
    assert summarise(_rows(confirmed=12, innocent=8))["suggested_threshold"] == 0.80     # 60%: +0.05
    assert summarise(_rows(confirmed=16, innocent=4))["suggested_threshold"] == 0.75     # 80%: healthy, keep
    assert "false alarms" in summarise(_rows(confirmed=10, innocent=20))["reason"]


def test_very_high_precision_with_many_confirmed_trials_a_slightly_lower_bar():
    s = summarise(_rows(confirmed=38, innocent=2))                      # 95% over plenty of confirmed
    assert s["suggested_threshold"] == 0.72 and "watch precision" in s["reason"]
    assert summarise(_rows(confirmed=19, innocent=1))["suggested_threshold"] == 0.75     # 95% but <20 confirmed: keep
    assert summarise(_rows(confirmed=27, innocent=3))["suggested_threshold"] == 0.72     # exactly 90% counts


def test_the_suggestion_is_always_bounded():
    assert suggest_threshold(0.1, 2, 20, current=0.93)[0] == 0.95       # cannot run away upwards
    assert suggest_threshold(0.99, 99, 100, current=0.52)[0] == 0.50    # ...or downwards
    assert suggest_threshold(0.1, 2, 20, current=0.97)[0] == 0.95
    for precision in (0.0, 0.3, 0.6, 0.8, 1.0):
        for current in (0.5, 0.75, 0.95):
            assert 0.50 <= suggest_threshold(precision, 50, 60, current=current)[0] <= 0.95
    assert "nothing is changed automatically" in format_summary(summarise(_rows(confirmed=10, innocent=20)))


# ------------------------------------------------------------------------------- report + CLI wiring
def _alerts_dir(tmp):
    d = Path(tmp)
    row = {"video_time_s": 5.0, "track_id": 3, "source": "rules", "priority": "P2", "confidence": "high",
           "incident_id": "INC-001", "headline": "Hand went into the pocket", "summary": "s", "behaviours": [],
           "consider": [], "related": [], "where": [], "evidence": {}, "is_update": False}
    (d / "alerts.jsonl").write_text(json.dumps(row) + "\n")
    return d


def test_the_review_page_shows_the_recorded_outcome():
    d = _alerts_dir(tempfile.mkdtemp())
    assert "reviewer:" not in write_report(d).read_text()               # no feedback file: page unchanged in spirit
    record_outcome(d / "feedback.jsonl", "INC-001", "innocent", reviewer="sam", note="own phone <b>checked</b>")
    page = write_report(d).read_text()                                  # picked up automatically, next to the log
    assert "reviewer: innocent by sam" in page and "own phone &lt;b&gt;checked&lt;/b&gt;" in page
    assert "1 innocent" in page and "0 not reviewed yet" in page and "Reviewed by a human" in page
    inc = group_incidents([json.loads((d / "alerts.jsonl").read_text())], {"INC-001": "confirmed"})
    assert inc[0]["outcome"] == "confirmed"                             # plain outcome strings work too


def test_review_cli_records_lists_and_summarises():
    d = _alerts_dir(tempfile.mkdtemp())

    def cli(*args):
        r = subprocess.run([sys.executable, "review.py", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    out = cli("record", "INC-001", "confirmed", "--alerts-dir", d, "--reviewer", "sam", "--note", "left without paying")
    assert "recorded INC-001: confirmed" in out and "Precision: 100.0%" in out
    assert "INC-001: confirmed" in cli("list", "--alerts-dir", d)
    for i in range(2, 32):                                              # enough innocent reviews to move the bar
        record_outcome(d / "feedback.jsonl", f"INC-{i:03d}", "innocent")
    out = cli("summary", "--alerts-dir", d)
    assert "confirmed 1, innocent 30" in out and "suggested 0.85" in out and "--rule-threshold 0.85" in out
    bad = subprocess.run([sys.executable, "review.py", "record", "INC-001", "guilty", "--alerts-dir", d],
                         cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0                                          # only the three outcomes exist
