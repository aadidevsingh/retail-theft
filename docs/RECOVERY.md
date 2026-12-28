# Can the tracker find an item after a hand covers it?

**Keep recovery in the offline audit.** On controlled images the tracker could find a distinctive patch after one or two hidden samples. It still accepted two near-identical replacements, and the real CCTV run supplied no verified recovery. The alert system and default product tracker are unchanged.

## What changed

When the original three-sample motion check loses its patch, the audit retains the original grayscale appearance and wrist key for up to six samples in total. At 10 Hz it can bridge one or two hidden samples and wait for two consecutive visible matches. A recovered path needs up to 0.5 seconds from initial contact. The search stays within 24 pixels per axis of the first position. It never fills in missing locations or assigns a new wrist.

A return needs normalized correlation of at least 0.90 and a lead of more than 0.08 over alternatives outside a two-pixel neighbourhood. After removing the median brightness difference, the 95th percentile of absolute pixel error must be at most 48 on an eight-bit grayscale image. The tracker rejects a lost wrist, another wrist within eight pixels, a second gap, inconsistent motion or displacement more than three pixels away from the original wrist's displacement. Camera translation is estimated separately. A motion match is only evidence of a similar moving patch. Identical packaging can defeat appearance checks.

## Controlled results

| Scenario | Original three-sample check | With recovery |
|---|---:|---:|
| Brief partial cover | 11/120 supported | 11 retained and 109 recovered |
| One hidden sample | 0/120 | 120/120 recovered |
| Two hidden samples | 0/120 | 120/120 recovered |
| Return with brightness increased by 25 | 0/120 | 120/120 recovered |
| Unrelated replacement | 0 accepted | 0/120 accepted |
| Duplicate visible at return | 0 accepted | 0/120 accepted |
| Wrist ID changed | 0 accepted | 0/120 accepted |
| Replacement with top two rows changed | 0 accepted | **2/120 incorrectly accepted** |
| Replacement with two interior rows changed | 0 accepted | 0/120 accepted |

The first implementation accepted 19 of 120 replacements with altered top rows. The pixel error check reduced that to two on the same development examples. Interior changes and brightness shifts used a separate random seed. None of these trials establish a field error rate.

Each condition uses 30 start times and four widths (4, 6, 10 and 16 pixels). Patches are 16 pixels tall. The simulation supplies the initial box and wrist path, translates a high-contrast pattern four pixels per sample and JPEG-encodes each composite at quality 70. A partial cover masks the top six rows at the second sample. The original check sees three samples and recovery can see five in this benchmark. Recovery positions must be within one pixel per axis of the injected path. Windows overlap on one camera. The test does not exercise product detection, rotation, strong blur or a real hand obscuring the wrist.

## Real video and frozen control

Clip 028 had 19 shelf contact starts. Ten were too small, eight showed little movement and the only lost patch, at 12.9 seconds, returned with insufficient similarity. All four contacts in the 19–28 second label were under four pixels wide. The frozen aisle had 24 starts, of which 18 showed little movement and six were too small. Neither run yielded a recovery or a shelf departure. The final appearance check gave the same results when replayed on the cached boxes and poses.

A useful next evaluation needs manually annotated product paths across actual occlusions, including identical packages and handoffs, on a separate camera day. Count wrong-item and wrong-wrist recoveries alongside correct ones, and report the fraction too small to assess.

## Reproduce locally

Use the [pilot environment](PROTOCOL.md) and verified [clip inputs](HAND_REGIONS.md). The shelf checkpoint (shelf-pilot.pt) is not in this repository (trained on non-commercial SKU-110K data; see [PRODUCTS.md](PRODUCTS.md) for training and the published SHA-256). From the project root run

```bash
video=data/pilot/external/videos/theft/Shoplifting028_x264.mp4
python motion_audit.py --recover --source "$video" \
  --weights data/pilot/external/yolov8n-pose.pt --shelf-weights shelf-pilot.pt \
  --shelves benchmarks/products/shelves028.json --reference-frame 240 --start 19 --end 28
python recovery_stress.py --source "$video"
python tests/run_tests.py test_reacquire
```

The aggregate audit reports outcomes by contact start time. The optional two-pixel comparison remains a separate sensitivity analysis. Recovery uses the original four-pixel minimum.

[Paired CCTV results](../benchmarks/products/recovery028.json) · [Synthetic results](../benchmarks/products/recovery_stress028.json) · [Development run before the appearance check](../benchmarks/products/recovery_before_guard028.json)
