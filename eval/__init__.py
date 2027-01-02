"""Evaluation harness for the retail theft detector.

The harness answers the operator question the detector alone cannot:
how many alerts does it raise per camera-hour of footage, and how many
of those were real? It is built in small pieces:

- ``eval.manifest``  -- which clips to evaluate, described in one JSON file
- ``eval.runner``    -- run a detector over every clip, collect alerts as JSONL
- ``eval.metrics``   -- alerts per camera-hour, per-label split, cooldown
- ``eval.ucf_pilot`` -- committed UCF-Crime pilot benchmark in harness form
- ``eval.ground_truth`` -- labelled incident windows (clip, start, end)
- ``eval.matching`` -- one-to-one alert-to-window matching with tolerance
- ``eval.precision_recall`` -- TP/FP/FN, precision, recall and F1
- ``eval.report`` -- markdown summary table from metrics and scores
- ``eval.false_alerts`` -- false alerts broken down by cue family

A manifest (see ``manifest.schema.json`` and ``manifest.example.json``)
lists clips with a stable ``id``, a ``path`` (video or pre-extracted
poses), a ``label`` (``normal`` or ``theft``) and, when known, the clip
``duration_s`` so alerts-per-camera-hour can be computed without
re-reading the footage. Paths are relative to the manifest file unless
absolute, so a manifest can travel with its dataset folder.
"""

MANIFEST_VERSION = 1
GROUND_TRUTH_VERSION = 1

__all__ = ["MANIFEST_VERSION", "GROUND_TRUTH_VERSION"]
