"""Load and validate an evaluation clip manifest.

The format is described by ``manifest.schema.json`` next to this file;
validation here is hand-rolled (no jsonschema dependency) and mirrors
that schema. Every problem raises :class:`ManifestError` naming the
clip and field, so a bad manifest fails loudly before a long eval run
instead of halfway through it.
"""
import json
from dataclasses import dataclass
from pathlib import Path

from eval import MANIFEST_VERSION

LABELS = ("normal", "theft")
_CLIP_FIELDS = {"id", "path", "label", "duration_s", "source"}


class ManifestError(ValueError):
    """The manifest file is missing, unreadable, or invalid."""


@dataclass(frozen=True)
class Clip:
    id: str
    path: Path          # resolved against the manifest's directory
    label: str          # "normal" | "theft"
    duration_s: float | None = None
    source: str | None = None


@dataclass(frozen=True)
class Manifest:
    clips: tuple[Clip, ...]
    name: str | None = None
    version: int = MANIFEST_VERSION

    @property
    def total_duration_s(self) -> float | None:
        """Total footage seconds, or None if any clip's duration is unknown
        (a partial total would silently understate camera-hours)."""
        if any(c.duration_s is None for c in self.clips):
            return None
        return sum(c.duration_s for c in self.clips)


def _clip(raw, index, base_dir):
    where = f"clips[{index}]"
    if not isinstance(raw, dict):
        raise ManifestError(f"{where}: expected an object, got {type(raw).__name__}")
    unknown = set(raw) - _CLIP_FIELDS
    if unknown:
        raise ManifestError(f"{where}: unknown field(s) {sorted(unknown)}")
    for field in ("id", "path", "label"):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ManifestError(f"{where}: '{field}' must be a non-empty string")
    where = f"clip '{raw['id']}'"
    if raw["label"] not in LABELS:
        raise ManifestError(f"{where}: label must be one of {LABELS}, got {raw['label']!r}")
    duration = raw.get("duration_s")
    if duration is not None:
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
            raise ManifestError(f"{where}: duration_s must be a positive number, got {duration!r}")
        duration = float(duration)
    source = raw.get("source")
    if source is not None and not isinstance(source, str):
        raise ManifestError(f"{where}: source must be a string, got {source!r}")
    path = Path(raw["path"])
    if not path.is_absolute():
        path = base_dir / path
    return Clip(id=raw["id"], path=path, label=raw["label"],
                duration_s=duration, source=source)


def parse_manifest(data, base_dir="."):
    """Validate already-parsed manifest JSON. ``base_dir`` resolves clip paths."""
    if not isinstance(data, dict):
        raise ManifestError(f"manifest: expected an object, got {type(data).__name__}")
    unknown = set(data) - {"version", "name", "clips"}
    if unknown:
        raise ManifestError(f"manifest: unknown field(s) {sorted(unknown)}")
    if data.get("version") != MANIFEST_VERSION:
        raise ManifestError(
            f"manifest: version must be {MANIFEST_VERSION}, got {data.get('version')!r}")
    name = data.get("name")
    if name is not None and not isinstance(name, str):
        raise ManifestError(f"manifest: name must be a string, got {name!r}")
    raw_clips = data.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        raise ManifestError("manifest: clips must be a non-empty list")
    clips = tuple(_clip(raw, i, Path(base_dir)) for i, raw in enumerate(raw_clips))
    seen, dupes = set(), set()
    for clip in clips:
        (dupes if clip.id in seen else seen).add(clip.id)
    if dupes:
        raise ManifestError(f"manifest: duplicate clip id(s) {sorted(dupes)}")
    return Manifest(clips=clips, name=name)


def load_manifest(path):
    """Read, parse and validate the manifest JSON at ``path``.

    Clip paths resolve relative to the manifest file. Existence of the
    clip files themselves is NOT checked here — the runner reports that,
    so a manifest can be validated on a machine without the footage.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ManifestError(f"manifest: cannot read {path}: {e}") from e
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ManifestError(f"manifest: {path} is not valid JSON: {e}") from e
    return parse_manifest(data, base_dir=path.resolve().parent)
