# Retail interactions • Research dataset v1

**Start with Review.html in the extracted video bundle.** Keep the videos folder beside it. Choose a split and action, then click an action button to jump to its midpoint in each camera. The ring marks the annotated contact location. Frames in the viewer are numbered from one. If local video playback is blocked, use a browser supporting H.264 and a local server supporting byte-range requests.

## What is included

Standard Cognition created [RetailAction](https://huggingface.co/datasets/standard-cognition/RetailAction). We converted the [Voxel51 paired-camera export](https://huggingface.co/datasets/Voxel51/RetailAction/tree/822f3e3af86e709da7aa93529d0c440a12cf81f2) into paired JSON records, a small video subset, and a review page. The original authors are Davide Mazzini, Alberto Raimondi, Bruno Abbate, Daniel Fischetti and David M. Woollard. These are source annotations. No independent manual verification of every interaction or new model training is claimed.

| Starter split | Paired scenes | Videos | Pickups | Put-backs | Touches | Scenes with no labelled action |
|---|---:|---:|---:|---:|---:|---:|
| Train | 72 | 144 | 20 | 22 | 24 | 16 |
| Validation | 21 | 42 | 8 | 7 | 5 | 6 |
| Total | 93 | 186 | 28 | 29 | 29 | 22 |

The 86 actions include multiple actions in 11 scenes. Each action appears in both views. There are 5,371 decoded frames. We checked each video hash, frame count, action bounds and decoded sequence uniqueness. The starter oversamples rare classes. Its frequencies do not estimate store behaviour. Every validation touch occurs in a multi-action clip. Do not report single-label accuracy by treating those clips as touch-only.

The three compressed indexes cover the full source metadata. The download includes the starter media only.

| Source split | Scenes | Pickups | Put-backs | Touches | No labelled action |
|---|---:|---:|---:|---:|---:|
| Train | 17,222 | 16,320 | 413 | 67 | 1,745 |
| Validation | 1,277 | 1,215 | 26 | 5 | 126 |
| Test | 2,501 | 2,409 | 49 | 8 | 229 |

The 21,000 paired scenes contain 20,512 actions. All 42,000 published video hashes were distinct. Only the 186 starter videos were decoded. Five pairs have a source support ending beyond the documented 32 frames. They remain flagged as over_32 in the indexes and are excluded from the starter. Check actual video lengths before using other indexed scenes. A unique hash does not rule out overlapping footage or re-encoding.

## Using the data

- starter.jsonl contains one line per scene. Each id includes the source split because numeric IDs repeat. The two views are rank0 and rank1. Their events correspond by list position. The local file field is relative to videos/. Each path field refers to the pinned Voxel51 repository.
- starter.csv is the same starter data in flat form. Join on scene and event_index across cameras. An empty row for a view means no source action. Multi-action scenes have several rows. Split by scene before constructing windows. Count actions once across cameras.
- The action interval is zero-based with start included and stop excluded. Slice decoded frames with frames[start:stop]. The source used one-based inclusive bounds. View-specific intervals differ in 885 source pairs. Never copy bounds across views. The original video time selection was nonuniform. Playback rate cannot recover elapsed real time.
- Coordinates x and y are normalized interaction points measured from the upper left. They do not describe item dimensions, wrist identity, carry paths or ownership. A put-back describes placing an item onto a display. It does not establish that the same person took that item earlier. Empty scenes may contain unlabelled activity.
- The publisher describes a shopper-disjoint split. Store, camera and recording-day independence cannot be established from this export. Keep test media out of development. For deployment evaluation reserve new stores and days. Use one-to-one event matches per scene, reporting per-class precision and recall. For localization also report normalized contact-point distance. Do not pass labelled times or positions into a detector as input features when scoring detection.
- Source labels map take to pickup, put to put_back and touch to touch. These actions have no payment or theft label. Keep this data separate from the project's binary theft annotations.

## Separate CCTV review queue

ucf_review.csv contains 16 provisional observations I marked by visually inspecting sampled frames in seven previously used UCF-Crime clips. Original video frames are zero-based at 30 fps. The intervals are approximate and stop is exclusive. Subject and item tags are local to the clip. A repeated tag is a tracking hypothesis. None of these intervals is approved training or evaluation truth. No UCF footage is distributed. The source hashes are in the project's benchmarks/ucf and benchmarks/products manifests. See the [UCF source](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/).

For independent review, give two reviewers the original clips without the suggested action or model outputs. Record visible item positions, hand side, contact and release frames, visibility gaps, and final visible destination. Treat a movement toward a bag or pocket as a candidate only. Require continuous evidence of an object crossing the opening to label insertion. Keep disputed or occluded paths unknown. Record disagreements and adjudication separately. Never infer intent, payment or identity.

## Reproduce from the project root

Use Python 3.12 and requirements-lite.txt. The first command verifies extracted media. Use --download only to fetch missing starter files. The full metadata rebuild downloads samples.json and checks its SHA-256. The published hash audit queries the file listing without downloading the full media library.

```bash
python interactions.py /path/to/extracted/videos
python interactions.py /path/to/extracted/videos --download --rebuild
python export_interactions.py
python audit_media.py
python review_interactions.py /path/to/extracted
python tests/run_tests.py test_interactions
```

## Rights

RetailAction and the derived records are licensed under the [Standard.AI Dataset License](STANDARD-LICENSE.txt). Keep this agreement and [Notice.txt](Notice.txt) with copies. Maintain deidentification and do not attempt reidentification. See section 2 for additional licensing requirements if revenue from products or services using these materials exceeds USD 10,000. The project MIT licence does not cover this dataset. The UCF review notes are separate.
