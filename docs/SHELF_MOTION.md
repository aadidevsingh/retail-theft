# Does the image move with the wrist?

**Decision.** Keep motion checks in offline evaluation. They excluded all contacts on the frozen image, but they also provided no positive evidence on clip 028. This result cannot establish pickup recall. The new scripts leave the detector and reviewer alerts unchanged.

## Clip 028

The audit reused the wrist-region model and camera map. Both branches used the same live poses at 10 Hz. In the control, the shelf model and motion check saw frame 240 repeatedly. The other branch saw the original video.

| Outcome per contact start | Live aisle | Frozen aisle |
|---|---:|---:|
| Too small to assess | 10 | 6 |
| Stationary or slow | 8 | 18 |
| Lost visual match | 1 | 0 |
| Motion supported | 0 | 0 |
| **Total** | **19** | **24** |

The four live contacts starting from 19 through 28 seconds were all under four pixels wide. An exploratory rerun with a two-pixel minimum found two stationary or slow matches and two ambiguous matches in that interval. Lowering the minimum did not recover a moving item. The video supplies a time label only. It cannot identify a correct item, wrist or pickup.

## Controlled stress test

The test inserted synthetic textured patches into 30 consecutive, non-overlapping three-sample backgrounds from seconds 19–28. The initial box and wrist path were supplied directly. Images underwent JPEG compression at quality 70. These are repeated simulations on one camera, with no product detector or pose estimation in the test loop.

| Scenario, widths 4, 6, 10 and 16 pixels | Motion supported |
|---|---:|
| High-contrast patch and wrist moving together | 120 / 120 |
| Stationary patch with moving wrist | 0 / 120 |
| Moving patch with stationary wrist | 0 / 120 |
| Top six of 16 rows covered in middle sample | 11 / 120 |
| Moving patch with low contrast | 0 / 120 |

All 150 three-pixel trials were excluded by design. Real products can rotate, disappear under fingers or blend into the shelf. Even a brief partial cover broke most matches. The next evaluation should compare a method that can recover after occlusion against manually labelled pickups, returns and empty-hand reaches from a separate camera. Mark unresolvable items as unknown.

## Method and limits

At the first accepted shelf contact, store a grayscale patch. Match it within 24 pixels on each of the next two samples. Require four pixels on each axis, intensity standard deviation of eight, normalized correlation of 0.80 and a lead greater than 0.06 over alternatives outside a two-pixel neighbourhood. Estimate camera translation from consistent optical flow outside the contact area. This assumes a mostly fixed camera and static background. It does not handle a zoom or strong parallax.

Require two pixels of translation-corrected movement on both samples, at least four by the second, continued forward progress and agreement within three pixels of the original wrist's displacement. Report the first failed check. Small, slow or uncertain cases can include real movement. A pass describes shared image motion and cannot establish object identity or shelf departure.

## Reproduce

Use the same verified inputs and environment as the [hand-region experiment](HAND_REGIONS.md). Run the following commands from the project root.

```bash
video=data/pilot/external/videos/theft/Shoplifting028_x264.mp4
python motion_audit.py --source "$video" --weights data/pilot/external/yolov8n-pose.pt \
  --shelf-weights shelf-pilot.pt --shelves benchmarks/products/shelves028.json \
  --reference-frame 240 --start 19 --end 28
python motion_stress.py --source "$video"
python tests/run_tests.py test_shelf_motion
```

[Paired audit](../benchmarks/products/motion028.json) · [Synthetic outcomes by width](../benchmarks/products/motion_stress028.json)
