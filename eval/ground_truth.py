"""Ground-truth incident windows: when did something actually happen?

A clip-level label (``theft`` / ``normal`` in the manifest) says an
incident exists somewhere in a clip, not when. Precision/recall needs
the *when*: an alert 40 seconds before the concealment is not a hit
just because the clip eventually contains one. This module defines
that format -- one JSON file of labelled windows::

    {"version": 1, "name": "UCF pilot labels", "windows": [
      {"clip_id": "Shoplifting016_x264", "start_s": 21.0,
       "end_s": 24.0, "label": "theft", "note": "hand to pocket"}]}

Rules, enforced loudly at load time (a bad label file should fail
before a long eval run, not skew its numbers):

- ``label`` is ``theft`` only for now. A ``normal`` clip is defined by
  having *no* windows, so every alert on it is a false alert; a window
  labelled normal would have no matching semantics.
- ``0 <= start_s < end_s``, both finite numbers (bools rejected).
- Windows on the same clip must not overlap (touching is fine): an
  overlap would double-count one incident in recall.
- When a manifest is supplied, every ``clip_id`` must exist in it, a
  window must not sit on a ``normal`` clip, and ``end_s`` must not
  exceed the clip duration when that is known.

An empty ``windows`` list is valid: it is the ground truth for an
all-normal set, where every alert is a false alert.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

from eval import GROUND_TRUTH_VERSION

LABELS = ("theft",)
_WINDOW_FIELDS = {"clip_id", "start_s", "end_s", "label", "note"}


class GroundTruthError(ValueError):
    """The ground-truth file is missing, unreadable, or invalid."""


@dataclass(frozen=True)
class Window:
    clip_id: str
    start_s: float
    end_s: float
    label: str = "theft"
    note: str | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class GroundTruth:
    windows: tuple[Window, ...] = ()
    name: str | None = None
    version: int = GROUND_TRUTH_VERSION

    def by_clip(self):
        """Windows grouped by clip id, each list in start order."""
        grouped = {}
        for window in self.windows:
            grouped.setdefault(window.clip_id, []).append(window)
        return grouped

    @property
    def total_duration_s(self) -> float:
        return sum(w.duration_s for w in self.windows)


def _number(raw, field, where):
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise GroundTruthError(
            f"{where}: '{field}' must be a finite number, got {value!r}")
    return float(value)


def _window(raw, index):
    where = f"windows[{index}]"
    if not isinstance(raw, dict):
        raise GroundTruthError(
            f"{where}: expected an object, got {type(raw).__name__}")
    unknown = set(raw) - _WINDOW_FIELDS
    if unknown:
        raise GroundTruthError(f"{where}: unknown field(s) {sorted(unknown)}")
    clip_id = raw.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise GroundTruthError(f"{where}: 'clip_id' must be a non-empty string")
    where = f"window on clip '{clip_id}'"
    label = raw.get("label", "theft")
    if label not in LABELS:
        raise GroundTruthError(
            f"{where}: label must be one of {LABELS}, got {label!r} "
            "(normal clips have no windows)")
    start_s = _number(raw, "start_s", where)
    end_s = _number(raw, "end_s", where)
    if start_s < 0:
        raise GroundTruthError(f"{where}: start_s must be >= 0, got {start_s}")
    if end_s <= start_s:
        raise GroundTruthError(
            f"{where}: end_s ({end_s}) must be after start_s ({start_s})")
    note = raw.get("note")
    if note is not None and not isinstance(note, str):
        raise GroundTruthError(f"{where}: note must be a string, got {note!r}")
    return Window(clip_id=clip_id, start_s=start_s, end_s=end_s,
                  label=label, note=note)


def _check_against_manifest(windows, manifest):
    clips = {clip.id: clip for clip in manifest.clips}
    for window in windows:
        clip = clips.get(window.clip_id)
        if clip is None:
            raise GroundTruthError(
                f"window references unknown clip {window.clip_id!r} "
                f"(manifest has {sorted(clips)})")
        if clip.label == "normal":
            raise GroundTruthError(
                f"window on clip '{window.clip_id}': clip is labelled "
                "normal in the manifest, so it cannot contain an incident")
        if clip.duration_s is not None and window.end_s > clip.duration_s:
            raise GroundTruthError(
                f"window on clip '{window.clip_id}': end_s "
                f"({window.end_s}) exceeds clip duration "
                f"({clip.duration_s}s)")


def parse_ground_truth(data, manifest=None):
    """Validate already-parsed ground-truth JSON.

    Windows come back sorted by (clip_id, start_s) regardless of file
    order. Pass ``manifest`` to cross-check clip ids, labels and
    durations; without one, only the file's internal consistency is
    checked, so labels can be validated without the footage manifest.
    """
    if not isinstance(data, dict):
        raise GroundTruthError(
            f"ground truth: expected an object, got {type(data).__name__}")
    unknown = set(data) - {"version", "name", "windows"}
    if unknown:
        raise GroundTruthError(
            f"ground truth: unknown field(s) {sorted(unknown)}")
    if data.get("version") != GROUND_TRUTH_VERSION:
        raise GroundTruthError(
            f"ground truth: version must be {GROUND_TRUTH_VERSION}, "
            f"got {data.get('version')!r}")
    name = data.get("name")
    if name is not None and not isinstance(name, str):
        raise GroundTruthError(
            f"ground truth: name must be a string, got {name!r}")
    raw_windows = data.get("windows")
    if not isinstance(raw_windows, list):
        raise GroundTruthError("ground truth: windows must be a list")
    windows = tuple(sorted(
        (_window(raw, i) for i, raw in enumerate(raw_windows)),
        key=lambda w: (w.clip_id, w.start_s, w.end_s)))
    for prev, cur in zip(windows, windows[1:]):
        if cur.clip_id == prev.clip_id and cur.start_s < prev.end_s:
            raise GroundTruthError(
                f"windows on clip '{cur.clip_id}' overlap: "
                f"[{prev.start_s}, {prev.end_s}] and "
                f"[{cur.start_s}, {cur.end_s}]")
    if manifest is not None:
        _check_against_manifest(windows, manifest)
    return GroundTruth(windows=windows, name=name)


def load_ground_truth(path, manifest=None):
    """Read, parse and validate the ground-truth JSON at ``path``."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise GroundTruthError(
            f"ground truth: cannot read {path}: {e}") from e
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise GroundTruthError(
            f"ground truth: {path} is not valid JSON: {e}") from e
    return parse_ground_truth(data, manifest=manifest)
