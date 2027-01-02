> **Historical development notes.** These experiments used earlier code, settings and trimmed clips. Refer to [the current pilot](PILOT.md) for full clips, published timing labels (including 005 and 016), results and reproduction steps. The old demo media, custom zone maps and frames are external to this release.

# Retail Theft Behaviour Detector — real-footage test

## Demo
`demo_real_footage.mp4` (40.5 s incl. 2.5 s title card, 1240×480 H.264): the detector running on real CCTV footage, with skeleton overlay, bounding box + risk score, live behaviour tags, and the new store-twin panel on the right. Key frames in `frames/`.

## Footage source
- UCF-Crime dataset, "Shoplifting" class, clip `Shoplifting016_x264.mp4` (Sultani, Chen & Shah, CVPR 2018).
- Downloaded as a single public file from the Hugging Face mirror `mteb/ucf-crime`: https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/videos/Shoplifting/Shoplifting016_x264.mp4
- Official dataset page: https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/
- Licence: none stated on the mirror or official page — research/evaluation use only; do not redistribute commercially.
- Clip: 320×240, 30 fps, 49.4 s; trimmed to 38 s for the demo (scene is empty after ~36 s). One shopper alone in a small shop; reaches to shelf ~12–20 s, boxed item in hand ~20 s, crouched with item no longer visible ~22–30 s, leaves ~32–34 s. No checkout interaction. (Event timing from frame inspection; UCF-Crime train clips have video-level labels only.)

## What was added to the project (v2)
1. **Reviewer feedback loop** (`rtd/feedback.py`, `review.py`): record confirmed/innocent/unsure per incident (JSONL, latest judgement counts, history kept), precision = confirmed/(confirmed+innocent), and a documented threshold-recalibration suggestion (no change below 20 labelled outcomes; clamped 0.50–0.95; never applied automatically). Review report shows outcome chips and counts.
2. **Store-twin panel** (`rtd/twin.py`, `detect.py --twin`): top-down floor grid with zones, people as risk-coloured dots, recent alerts/findings listed; appended beside the annotated frame in saved video.
3. **Skeleton overlay in live output** (`detect.py` draw): the pose model's skeleton is now drawn on the person in saved/preview video, not just in evidence.
4. README corrected/completed: 136 tests (was misstated as 102), StoreScan documented, new features documented.

## Run configuration
Rules mode (no trained model), `--held-items` on (yolov8n.pt), yolov8n-pose + ByteTrack, processed at 10 fps (every 3rd frame), CPU only, zones: shelves=watch, counter=checkout, `--cooldown 10` (default 30 s suppressed the later, more relevant alert — see below), privacy none (public research clip), twin panel on.

Reproduce:
```bash
python detect.py --source Shoplifting016_x264.mp4 --mode rules --fps 10 --device cpu \
  --weights yolov8n-pose.pt --held-items --object-weights yolov8n.pt \
  --zones zones_016.json --cooldown 10 --privacy none --twin \
  --alerts-dir alerts_016 --save-video annotated.mp4
```

## Results (honest)
Three P2 alerts, all medium confidence, all on track #1:
| t | risk | headline | assessment |
|---|---|---|---|
| 2.9 s | 0.79 | Left hand at waistband/inside jacket 2.8 s, right hand out of view, stood still | Likely **false/early** — she is standing by the counter; innocent explanations printed by the system fit |
| 13.3 s | 0.90 | Hand at waistband, hands to pocket/waist 3+ times, stood still 12.4 s | **Ambiguous** — browsing at the shelf; possibly pre-concealment behaviour, cannot confirm from footage |
| 24.1 s | 0.87 | Hands to pocket/waist 3+ times in 5 s, crouched/bent over | **Matches the event window** — this is during the crouch after the item disappears from view |

- Item status stayed "unknown" throughout: the COCO detector cannot see the boxed item in hand, so no `item_concealed_*` cue fired. Alerts came from hand-to-body + stillness + crouch cues alone.
- With the default 30 s cooldown, only the first (weakest) alert fired; risk was 0.87 at t=25 s but suppressed. Cooldown/escalation tuning matters on real footage.
- Pose: track #1 stable 0.2–25 s in standalone test, fragmenting after; leg keypoints mostly missing (long garment, 320×240). Shoulders/arms usable.
- Speed: 380 processed frames in ~84 s wall on this CPU (pose + object detector + drawing) ≈ 4.5 processed fps; pose-only inference ~95 ms/frame (~10.5 fps). Not real-time at 10 fps processing with both models on this CPU; pose-only roughly is.
- Tests: 136 passed, 0 failed (full suite, lite deps).

## Limitations observed
- 320×240 CCTV is marginal for yolov8n-pose, especially legs and small/crowded people (a second, busier clip, Shoplifting013, had detection in only ~35% of frames and 24 fragmented tracks — not used for the demo).
- Early false/ambiguous alerts: hand-at-waist + standing still is common innocent behaviour; precision on real footage is unproven — that is exactly what the new feedback loop is for.
- No temporal ground truth for this clip, so no precision/recall numbers are claimed. One clip is a demo, not an evaluation.
- Twin panel labels clip at this small panel size; readable but not polished.

## Next steps
Run on hours of normal footage to measure false alerts/camera-hour; label outcomes with `review.py`; try yolov8s-pose and a product-trained item detector; tune cooldown/escalation so early weak alerts don't mask later strong ones.

---

# Subtle-clip test (Shoplifting005) — added 2026-12-19

## Demo
`demo_subtle_clip.mp4` (51.7 s incl. 2.5 s title card, 1240×480 H.264, 4.9 MB): same overlay as the first demo (skeleton, box + risk, behaviour tags, store-twin panel). Key frames in `frames_subtle/` (named by segment time, i.e. demo time minus the 2.5 s title card).

## Why this clip
Twelve other UCF-Crime Shoplifting clips from the same public Hugging Face mirror (`mteb/ucf-crime`) were downloaded and contact-sheet inspected (005, 015, 018, 022, 025, 026, 028, 032, 037, 045, 053, 054). Most were rejected as crowded/tiny people (015, 018, 025, 026, 032), title-card compilations (028), seated counter scene (037), entrance rush (045), or the act being unreadable at 320×240 (053 eyewear store, 022 two boys in an aisle — both genuinely subtle but the concealment moment could not be located even at 1 fps inspection).

Chosen: `Shoplifting005_x264.mp4` — https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/videos/Shoplifting/Shoplifting005_x264.mp4 (320×240, 30 fps, 65.6 s; same licence caveat as above: none stated, research use only). A man in a long coat browses a wall display **standing up, like an ordinary shopper — no crouch, no visible item, no grab**. His hands repeatedly go in and out of his coat pockets while browsing and while walking toward the camera, apparently manipulating/pocketing something small at waist level. At a glance nothing looks like theft; that is exactly the hard case.

The source clip cuts between cameras at 10.9 s and 60.2 s, so the demo uses the single-camera middle segment **10.9–60.1 s** (49.2 s). Segment t=0 = original t=10.9 s. What happens (segment times, from 1 fps frame inspection): man already in aisle, walks to left display and browses standing ~4–12 s with hands in/out of pockets; a woman shopper passes him ~13–18 s; he walks toward camera ~18–27 s fiddling with both hands at his waist/coat pocket (the most plausible pocketing/concealment window); turns, walks back and stands browsing near the entrance ~28–49 s. No item is ever visible; UCF-Crime gives video-level labels only, so the exact concealment second cannot be confirmed.

## Run configuration
Identical to the Shoplifting016 demo for comparability: rules mode, `--held-items` (yolov8n.pt), yolov8n-pose + ByteTrack, 10 fps processing, CPU, `--cooldown 10`, privacy none, twin panel on. Only the zones differ (scene-specific): left shelves=watch, right shelves=watch, entrance=exit (no checkout visible in this view).

Reproduce:
```bash
ffmpeg -ss 10.9 -to 60.1 -i Shoplifting005_x264.mp4 -c:v libx264 -crf 16 -an clip005_segment.mp4
python detect.py --source clip005_segment.mp4 --mode rules --fps 10 --device cpu \
  --weights yolov8n-pose.pt --held-items --object-weights yolov8n.pt \
  --zones zones_005.json --cooldown 10 --privacy none --twin \
  --alerts-dir alerts_005 --save-video annotated.mp4
# zones_005.json: Left shelves x 0–0.35 watch; Right shelves x 0.80–1.0 watch; Entrance x 0.35–0.75, y 0–0.22 exit
```

## Results (honest)
Six alerts in 49 s — the man (track #3) was flagged repeatedly, but so was the other shopper, and risk stayed saturated because a long coat means hands are near pockets almost constantly:

| segment t | track | priority | risk | headline | assessment |
|---|---|---|---|---|---|
| 4.0 s | #2 (woman) | P3 | 0.79 | Right hand at waistband/inside jacket 2.0 s | Likely **false** — other shopper, foreground |
| 6.9 s | #3 (man) | P2 | 0.82 | Hands to pocket/waist 3+ times in 2 s | Browsing at display; possibly taking the item, unconfirmable |
| 17.9 s | #5 (woman) | P3 | 0.78 | Hands to pocket/waist 3+ times in 5 s | Likely **false** — woman walking past camera |
| 21.9 s | #3 | P2 | 0.82 | Hands to pocket/waist 3+ times in 12 s; both hands in pockets 3–4 s, stood still | **Best alignment** — covers his walk toward camera manipulating something at his pocket (behaviours span 9.8–21.6 s) |
| 32.3 s | #3 | P2 | 0.85 | Hands to pocket/waist 3+ times in 4 s; right hand in pocket 6.7 s | Standing near entrance, hands in pockets — ambiguous, plausibly post-concealment or just coat pockets |
| 42.3 s | #3 | P2 | 0.90 | Right hand at waistband/inside jacket | Same ambiguous standing behaviour; highest risk of the clip, but nothing visibly happens |

Verdict: **partial hit, poor precision.** The system did flag the right person during the plausible concealment window (21.9 s alert), which is the subtle behaviour working as designed — but it also alerted on the innocent shopper twice and kept re-alerting on the man for ordinary coat-pocket behaviour. On this clip it cannot distinguish "pocketing a stolen item" from "man with hands in coat pockets"; a reviewer would get ~6 alerts in under a minute from one aisle. That is the honest hard-case result, and precisely what the reviewer feedback loop / per-store threshold recalibration is meant to fix.

- Item status "unknown" throughout again: the COCO detector never saw a held item (none is visible to a human either), so no concealment cue fired; all alerts are hand-to-body + stillness.
- Track quality much better than 016/013: the man is large in frame and held as track #3 for essentially the whole segment; the woman fragmented across tracks #2/#5/#7 as she passed close to the camera.
- Speed: 492 processed frames in ~103 s wall on this CPU ≈ 4.8 processed fps with both models (similar to the 016 run).
- Twin panel quirk: its "recent alerts" list stayed on INC-001 for the whole clip instead of updating — a display bug worth fixing.

## Limitations
One clip, no temporal ground truth, concealment moment inferred not confirmed; no precision/recall claimed. Alert volume here (~7/min extrapolated) would be unusable in a real store without the feedback-loop recalibration and probably a higher rule threshold for coat/pocket-heavy scenes — deliberately not tuned here, to keep the run comparable with the 016 demo.

---

# Corroboration fix (v3) — hand-to-pocket over-triggering — added 2026-12-19

## Demo
`demo_subtle_clip_v2.mp4` (51.9 s incl. 2.5 s title card, 1240×480 H.264, 5.0 MB, ffprobe-verified):
Shoplifting005 re-run after the fix, same overlay/twin panel. The man now stays green
(risk ≈0.36–0.50) and no alert fires. Updated code: `retail_theft_detector_v3.zip` (60 files).

## Diagnosis
The old `risk_score` was a noisy-OR over cue *kinds*, so the same hand movements were counted
two or three times: `hand_at_waist` (0.50) + `repeated_hand_to_body` (0.50, derived from those
very visits) + `stood_still` (0.30) = 0.83, over the 0.75 alert bar. Hands in coat pockets
while browsing therefore alerted repeatedly, on the thief and on an innocent shopper alike.

## Fix design (`rtd/cues.py`, `rtd/monitor.py`, `rtd/assess.py`)
Principled evidence accounting, not threshold-tuning to these clips:
1. **Evidence families, counted once.** Hand-to-pocket/waist/bag/hidden visits plus their
   `repeated_hand_to_body` summary are ONE family (strongest member only). Stood-still /
   lingering-in-watch-zone is ONE context family.
2. **Corroboration gate.** Hand-to-body + context alone is capped at 0.65, below the 0.75
   alert bar, however often it repeats. It needs independent corroboration: crouching,
   scanning, rapid grabs, an item picked up within 15 s before the hand went to the
   pocket/waist (shelf-interaction sequence), a hand-off, someone standing close, StoreScan
   `unusual_for_store`, or a primary cue (item seen going in and not coming out,
   left-without-checkout, entered-restricted). Alert text now names it ("Corroborated by: …"),
   and confidence assessment no longer counts stood-still/repeated as corroboration.
3. **Decay.** Weak (hand/context) evidence decays with a 45 s half-life, so old pocket visits
   cannot keep risk saturated after the person has moved on.
4. **Same-story suppression.** After an alert, the same evidence families alone do not
   re-alert for 60 s (a new family, or risk >0.05 higher, breaks through; model alerts exempt).
5. **Twin-panel bug fixed:** on short panels only a line or two fits and the oldest findings
   were drawn first, leaving the list stuck on INC-001; it now shows the newest that fit.

Tests: 10 new (9 corroboration + 1 twin regression). **146 passed, 0 failed** (full suite);
**scenario matrix 23/23 behave as documented** (no scenario expectations changed).

## Before / after (identical settings to the runs above)
Shoplifting016 (obvious; trimmed 38 s clip, zones shelves=watch/counter=checkout):

| | before (v2) | after (v3) |
|---|---|---|
| alerts | 3 × P2 | **1 × P2** |
| 2.9 s, risk 0.79, hand at waist + still | likely false | gone |
| 13.3 s, risk 0.90, repeated hand-to-waist + still | ambiguous | gone |
| 24.1 s, repeated hand-to-waist + crouch | matches concealment | **still fires, risk 0.77, "Corroborated by: crouching / bending over"** |

Shoplifting005 (subtle; 49.2 s segment, zones shelves=watch/entrance=exit):

| | before (v2) | after (v3) |
|---|---|---|
| alerts | 6 in 49 s (4 on the man, **2 on the innocent woman**) | **0** |
| best-aligned alert | 21.9 s, risk 0.82 | none — peak risk 0.50 on every track |
| innocent-shopper alerts | 4.0 s and 17.9 s | gone |

## Honest tradeoff
Precision on these clips is fixed, but the subtle theft is now a **clean miss**, not a partial
hit: in Shoplifting005 no corroborator ever appears (no crouch, no scanning cue, no item ever
seen picked up, StoreScan not wired into `detect.py`), so pocket behaviour alone peaks at
risk 0.50 and stays there. That is the deliberate price of not alerting on every shopper with
hands in coat pockets — pose-only evidence cannot distinguish the two, and ~6 alerts/minute
from one aisle is unusable. Recovering subtle cases needs a genuinely independent signal:
a product-trained item detector (pick-then-pocket sequence), StoreScan unusualness in the
live path, or exit-without-checkout correlation — not a lower threshold. Two clips, no
temporal ground truth: still no precision/recall claim.

## Reproduce
```bash
python detect.py --source clip016_38s.mp4 --mode rules --fps 10 --device cpu \
  --weights yolov8n-pose.pt --held-items --object-weights yolov8n.pt \
  --zones zones_016.json --cooldown 10 --privacy none --twin \
  --alerts-dir alerts_016_v3 --save-video annotated_016_v3.mp4
python detect.py --source clip005_segment.mp4 --mode rules --fps 10 --device cpu \
  --weights yolov8n-pose.pt --held-items --object-weights yolov8n.pt \
  --zones zones_005.json --cooldown 10 --privacy none --twin \
  --alerts-dir alerts_005_v3 --save-video annotated_005_v3.mp4
python tests/run_tests.py    # 146 passed
python scenarios.py run      # 23/23 behave as documented
```

---

# First precision/recall numbers (eval harness) — added 2027-01-02

The sections above predate temporal ground truth, so they claimed no
precision/recall. The eval harness (`eval/`) now has labelled incident
windows, alert-to-window matching and precision/recall computation, so
the first scored numbers can be stated — with their limits attached.

## Labelled-clip score (Shoplifting005 + Shoplifting016)

- Ground truth: `eval/labels/ucf-shoplifting-005-016.json` — one theft
  window per clip (005: 24–31 s, 016: 21–24 s), taken from the pilot
  timing labels in `benchmarks/ucf/events.csv` (see `docs/PILOT.md`).
- Alerts: the committed pilot run at rule threshold 0.75
  (`eval/results/ucf-pilot-threshold-0.75.json`, converted from the
  pilot benchmark, not fresh inference), restricted to these two
  labelled clips. Matching tolerance ±3 s, one alert per window
  (`eval/matching.py`).

| TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 1.000 | 0.500 | 0.667 |

The single alert (016 at 23.0 s) lands inside its window; 005, the
subtle clip, is the known clean miss described above. Read the counts,
not just the ratios: precision 1.000 rests on **one alert**, and both
clips are development clips used while tuning since 2026-12-19, so
this is a harness sanity check, not held-out evidence and not an
estimate for unseen stores.

## Wider pilot context (12 clips, same threshold)

Scoring only two clips hides the rest of the pilot, so for context:
12 clips (8 theft, 4 normal), 678.6 s of footage, 5 alerts, none of
them on the 194.2 s of normal footage. Against the pilot's 10 labelled
events the benchmark matched 3 within ±3 s (recall 0.30, median delay
7.3 s) with 2 unmatched alerts, triggered by `repeated_hand_to_body`
and `hand_at_waist` — hand-to-body cues remain the false-alert source
to watch. The normal footage is far too short for the 0 alerts to mean
a low false-alerts-per-camera-hour rate; that needs hours of normal
footage, which is the next evaluation step.

Undefined ratios stay undefined in this harness (`n/a`, never 0 or 1),
and every ratio is reported next to the counts it came from, so a
flattering number cannot hide a tiny sample.
