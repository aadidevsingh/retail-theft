# Can wrist crops locate a product leaving the shelf?

**Keep full-frame inference as the default.** Enlarging the image around hands put more boxes close to wrists on Shoplifting028. None of the four candidate shelf contacts in the labelled interval survived to a second accepted shelf sample. There is no measured improvement in pickup accuracy.

## Paired result

Both modes used the same 320 × 240 video, 10 Hz sampling, pose settings, shelf polygons, shelf checkpoint, 0.25 confidence threshold and association rules. The label covers 19.0 through 28.0 seconds inclusive. Of 91 samples, 88 contained at least one usable wrist. The label identifies a time interval only.

| Measure | Full frame | Wrist crops |
|---|---:|---:|
| Labelled samples with a proposal passing wrist distance | 0 | 46 |
| Box updates in the interval | 777 | 651 |
| Updates passing distance in the interval | 0 | 98 |
| Shelf contact starts in the interval | 0 | 4 |
| Departures in the interval | 0 | 0 |
| Whole-clip model inputs | 307 | 385 crops across 306 frames |
| Whole-clip temporary product IDs | 141 | 838 |
| Whole-clip contact starts | 1 | 19 |
| Whole-clip departures / waist observations | 0 / 0 | 0 / 0 |

Two of the four contacts ended because multiple wrists qualified. Two tracks expired. Private inspection of the proposed regions at 19.0, 19.3, 24.6 and 27.8 seconds and 0.2 seconds to either side showed narrow boxes about 2–3 pixels wide. Three clustered near the same vertical feature. No clear item movement could be confirmed. A crop can enlarge a few pixels without resolving the object.

More box updates passed the distance check partly because the model now looks specifically around wrists. The rise in temporary IDs also warrants checking fragmentation before trusting item continuity. The two existing rule alerts remained at 21.4 and 31.8 seconds with scores 0.776 and 0.778 and priority P2. Neither carried product evidence.

## What happens if nothing on the shelf can move?

I froze the shelf image at frame 240 (8.0 seconds), before the event, while retaining the moving wrist tracks. The opening frame was a title card, so it could not test shelf clutter. The aisle control produced **24 contact starts across the clip versus 19 on the moving video**, and three versus four in the event interval. Neither produced a departure. The frozen image contains stationary people as well as merchandise. This stress test shows that proximity alone can arise without any physical interaction. It cannot estimate a real-world false-positive rate.

**Next decision.** Before relaxing any gates, test whether a candidate contains motion relative to the shelf that persists after the hand moves away. Use manually verified pickup, return and empty-hand examples from a different camera day. Compare verified pickup recall and incorrect wrist associations against both existing modes. If the product cannot be resolved at native resolution, mark the example unscorable.

[Aggregate results](../benchmarks/products/hand_regions028.json) include both modes and the frozen control. Contact starts can recur for the same temporary ID.

## How the experiment works

Use a square centred on each usable wrist, three torso lengths across with a minimum of 64 source pixels where possible. Shift the square inside the image. Reuse a sufficiently large nearby view. Evaluate up to eight crops per batch at 320 pixels. The existing full-frame path uses 416 pixels. This experiment changes field of view and inference resolution together.

Restore full-frame coordinates, discard fragments on artificial crop boundaries and suppress duplicate boxes at 0.50 intersection over union. The tracker still considers all eligible wrists. The crop's centre does not confer ownership. The original personal-item veto, timing checks and motion requirements remain in effect. No usable view means no inference on that sample. A true item can be missed near a crop boundary or during occlusion.

## Reproduce privately

Use the [pilot environment](PROTOCOL.md) and verified inputs described in [the shelf guide](PRODUCTS.md). Use fresh output directories. Run from the project root in Bash.

```bash
video=data/pilot/external/videos/theft/Shoplifting028_x264.mp4
pose=data/pilot/external/yolov8n-pose.pt
inputs=(--source "$video" --weights "$pose" --shelf-weights shelf-pilot.pt --shelves benchmarks/products/shelves028.json)
flags=(--mode rules --fps 10 --imgsz 416 --early-check --privacy skeleton --shelf-trace)
python detect.py "${inputs[@]}" "${flags[@]}" --alerts-dir alerts/full028
python detect.py "${inputs[@]}" "${flags[@]}" --shelf-hand-regions --alerts-dir alerts/hands028
python compare_shelves.py alerts/full028/shelf-trace-*.jsonl alerts/hands028/shelf-trace-*.jsonl --start 19 --end 28
python frozen_shelf_control.py "${inputs[@]}" --reference-frame 240 --start 19 --end 28
```

The comparison checks sample numbers, timestamps, person counts and usable wrist counts. Verify the same video and weights separately. The control feeds the shelf model a fixed decoded image and the pose model the moving sequence. Frame numbers use the original video rate. Keep traces, video and evidence private.
