# Why the shelf observer produced no departures on clip 028

**Decision.** Keep shelf evidence review-only. Prioritize measuring whether the camera and detector can localize a handled item near the correct wrist. Changing the departure or waist thresholds cannot recover candidates that never reached those checks.

## What happened during the labelled interval

On Shoplifting028_x264 from 19.0 through 28.0 seconds inclusive, the video supplied 91 samples at 10 Hz. The pose tracker supplied people on 88 samples. All 88 had at least one usable wrist somewhere in the frame. This does not establish that the relevant hand was tracked.

| Observation | Count | Interpretation |
|---|---:|---|
| Product proposals | 777 | Repeated detections count again on each sample. |
| Centres in mapped shelf polygons | 360 | A point inside a shelf polygon alone does not identify merchandise. |
| Updates linked to an existing product track | 723 | A spatial match can follow a stationary object or background detail. |
| Proposals within the wrist distance threshold | 0 | Every proposal failed before size, ambiguity, departure motion or waist checks. |

Shelf membership and track linkage overlap. The tracker compares each box centre to every usable wrist. At least one distance must be less than 0.38 times that person's shoulder-to-hip length. All 777 updates failed this condition. Restricting the analysis to the 360 on-shelf updates gives the same result.

A private visual check at 19, 21, 23, 25, 27 and 28 seconds showed proposals over timestamp digits, large regions spanning the aisle and merchandise away from the visible interaction. This is consistent with a mismatch between shelf photographs and overhead CCTV. It does not quantify localization error. The time annotations supply no item path, specific wrist or verified pickup.

## Whole-clip reconciliation

Both the original code and the traced run reproduced the stored benchmark. Of 453 sampled frames, 307 had tracked people and ran shelf inference. The model emitted 2,076 boxes across 141 temporary product tracks.

| First outcome on each update | Box updates |
|---|---:|
| No usable wrist in the frame | 7 |
| Too far from all usable wrists | 2,064 |
| Nearby but too large for the torso-relative size limit | 3 |
| Began contact inside a shelf | 1 |
| Continued contact inside that shelf | 1 |
| **Total** | **2,076** |

The only candidate started at 13.9 seconds, stayed on the shelf at 14.0 and failed wrist proximity at 14.1. The same box track was still present. No candidate produced a departure or a waist observation. The two rule alerts stayed at 21.4 seconds (0.776) and 31.8 seconds (0.778), with identical track IDs and P2 priorities in both runs. Neither included product evidence. These scores are rule outputs, not probabilities of theft.

## What to test next

1. On permissioned footage, have two reviewers independently mark the correct wrist, product centre, visibility, contact and departure. Include ordinary browsing, personal bags, phones, returns and crowded shelves. Keep ambiguous examples separate.
2. On the development set, run the same proximity check using annotated wrist and product positions, then replace one input at a time with predictions. This separates an unsuitable distance rule from wrist tracking and box localization errors.
3. Compare a hand-region detector with the full-frame model using the same pose tracks. Split by store, camera and day before tuning. Report verified pickup recall, wrong-person links, false reviews per normal camera-hour, processing cost and review time on untouched footage. Keep the current rules baseline until these tradeoffs can be measured.

## Reproduction

Use the [shelf observer instructions](PRODUCTS.md) with the verified inputs for clip 028. Run once without tracing and once with tracing in separate directories. The interval report uses inclusive sample times. The full trace stays local. See the [aggregate results](../benchmarks/products/audit028.json).

This CPU rerun used Python 3.12.14 and torch 2.8.0+cpu, torchvision 0.23.0+cpu, ultralytics 8.4.251, lap 0.5.14, numpy 2.3.5, scipy 1.17.0, opencv-python 5.1.0.95. The clip, pose weights and shelf weights matched the project SHA-256 digests.
