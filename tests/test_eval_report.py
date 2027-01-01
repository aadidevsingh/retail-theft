"""Markdown report (eval/report.py): headline/per-label/per-clip
tables, undefined ratios staying n/a, and a golden file pinning the
exact rendering so format changes are deliberate, reviewed diffs."""
from pathlib import Path

from eval.report import render_report

GOLDEN = Path(__file__).resolve().parent / "golden" / "eval_report.md"


def _summary():
    # Deliberately not in sorted label order: rendering must sort.
    return {
        "clips": 3,
        "duration_s": 360.0,
        "camera_hours": 0.1,
        "cooldown_s": 0.0,
        "alerts_raw": 4,
        "alerts": 3,
        "alerts_per_camera_hour": 30.0,
        "alerts_per_clip": {"b": 1, "a": 2, "n": 0},
        "per_label": {
            "theft": {"clips": 2, "duration_s": 240.0, "alerts": 3,
                      "alerts_per_camera_hour": 45.0},
            "normal": {"clips": 1, "duration_s": 120.0, "alerts": 0,
                       "alerts_per_camera_hour": 0.0},
        },
    }


def _scores():
    return {
        "tp": 1, "fp": 1, "fn": 1,
        "precision": 0.5, "recall": 0.5, "f1": 0.5,
        "tolerance_s": 3.0,
        "per_clip": {
            "b": {"tp": 0, "fp": 0, "fn": 1, "precision": None,
                  "recall": 0.0, "f1": None},
            "a": {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5,
                  "recall": 1.0, "f1": 2 / 3},
        },
    }


def _raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ValueError mentioning {needle!r}")


def test_golden_file_pins_the_exact_rendering():
    rendered = render_report(
        summary=_summary(), scores=_scores(),
        title="Example evaluation",
        notes=["Development clips only; not held-out evidence."])
    assert rendered == GOLDEN.read_text(encoding="utf-8")


def test_undefined_ratios_render_as_na_not_zero():
    scores = {"tp": 0, "fp": 0, "fn": 2, "precision": None,
              "recall": 0.0, "f1": None, "per_clip": {}}
    rendered = render_report(scores=scores)
    assert "| Precision | n/a |" in rendered
    assert "| Recall | 0.000 |" in rendered
    assert "| F1 | n/a |" in rendered
    assert "not zero" in rendered


def test_summary_only_and_scores_only_reports():
    summary_only = render_report(summary=_summary())
    assert "## Alerts by label" in summary_only
    assert "Precision" not in summary_only
    scores_only = render_report(scores=_scores())
    assert "## Per-clip scores" in scores_only
    assert "Alerts per camera-hour" not in scores_only


def test_rows_are_sorted_whatever_the_input_order():
    rendered = render_report(summary=_summary(), scores=_scores())
    assert rendered.index("| normal |") < rendered.index("| theft |")
    assert rendered.index("| a |") < rendered.index("| b |")
    # Same inputs, reversed dict order: byte-identical output.
    summary, scores = _summary(), _scores()
    summary["per_label"] = dict(reversed(
        list(summary["per_label"].items())))
    scores["per_clip"] = dict(reversed(
        list(scores["per_clip"].items())))
    assert render_report(summary=summary, scores=scores) == rendered


def test_unknown_duration_rate_is_na_and_cooldown_shows_when_set():
    summary = _summary()
    summary.update(duration_s=None, camera_hours=None,
                   alerts_per_camera_hour=None, cooldown_s=10.0)
    rendered = render_report(summary=summary)
    assert "| Alerts per camera-hour | n/a |" in rendered
    assert "| Cooldown (s) | 10.0 |" in rendered
    assert "Cooldown" not in render_report(summary=_summary())


def test_clip_ids_cannot_break_the_table():
    scores = _scores()
    scores["per_clip"] = {"a|b\nc": scores["per_clip"]["a"]}
    rendered = render_report(scores=scores)
    assert "| a\\|b c |" in rendered


def test_notes_render_verbatim_under_their_heading():
    rendered = render_report(
        scores=_scores(), notes=[" First caveat. ", "Second."])
    assert "## Notes\n\n- First caveat.\n- Second." in rendered
    assert "## Notes" not in render_report(scores=_scores())


def test_rejects_empty_and_malformed_inputs():
    _raises(lambda: render_report(), "summary, scores, or both")
    _raises(lambda: render_report(scores=_scores(), title=""),
            "title")
    _raises(lambda: render_report(scores=_scores(), title="a\nb"),
            "title")
    _raises(lambda: render_report(scores=_scores(), notes=[" "]),
            "notes")
    bad = _scores()
    bad["precision"] = 1.5
    _raises(lambda: render_report(scores=bad), "precision")
    bad = _scores()
    del bad["recall"]
    _raises(lambda: render_report(scores=bad), "recall")
    bad = _scores()
    bad["tp"] = True
    _raises(lambda: render_report(scores=bad), "tp")
    bad_summary = _summary()
    bad_summary["alerts"] = -1
    _raises(lambda: render_report(summary=bad_summary), "alerts")
