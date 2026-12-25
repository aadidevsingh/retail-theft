# Detection experiments

[Compare clip timelines](detection.html) · [Original pilot](PILOT.md) · [Protocol](PROTOCOL.md)

## Decision

Try the first eligible check in offline review. Keep the original tracker as the default. On this sample, recovery made more observations available but created more reviews without increasing the number of matched events.

| Configuration at 0.75 | Eligible events | Primary alerts | Exact matches | Matches ±3 s | Unmatched |
|---|---:|---:|---:|---:|---:|
| Original pose baseline | 8 | 5 | 2 | 3 | 2 |
| First eligible check | 9 | 5 | 3 | 3 | 2 |
| Track recovery | 10 | 8 | 3 | 3 | 5 |
| Recovery with COCO items | 10 | 8 | 2 | 2 | 6 |
| Recovery with history reset | 10 | 6 | 2 | 3 | 3 |

There were ten annotated events. Eligible means any person's track could be evaluated inside the interval. Exact matches include the end timestamp. In 031 the first eligible check moved the alert from 11.3 s to 11.0 s, exactly the end of the label. In 001 it moved from 60.5 to 60.2 s. Median delay across three matches fell from 7.3 to 7.0 s. These are small timing differences on previously examined clips.

Recovery increased frames with any track from 3,665 to 4,135 of 6,786 (54.0% to 60.9%). It gained a match on 017 and lost one on 031. No mode alerted during the 194.2 sampled seconds of normal footage. This is too little footage to estimate operational workload.

[Early check JSON](../benchmarks/ucf/early.json) · [Recovery modes JSON](../benchmarks/ucf/continuity.json)

## What changed

**Earlier rule checks.** In rules mode, a track needs at least 25 observations at 10 fps. Checking every fourth observation meant the first decision came at observation 28. The optional `--early-check` adds one evaluation at observation 25 and preserves subsequent checks at 28, 32 and so on. Missing frames can stretch these intervals. This option does not alter model smoothing or the evidence threshold.

**Track recovery.** With `--continuity`, pose proposals down to 0.10 reach ByteTrack. New tracks still require a score of 0.40. The lower range is available for a second spatial match against an active track. A weak detection cannot create an identity on its own. This may help with brief occlusion but can also prolong a mistaken association. It does not identify people across cameras.

**Item evidence.** The rules now check that pickup precedes the visit on the same side. An unfinished visit with a still-visible item no longer counts as disappearance. Sparse flashes must accumulate enough positive samples to count as a pickup. A follow-up must refer to the same wrist as the original unfinished action. When a side is known, the storyboard selects pickup evidence and captions from that wrist. The detector skips object inference in frames without tracked people.

**Ordinary browsing.** The synthetic premium-shelf scenario previously met the alert threshold because flickering object flags produced a rapid-grabs cue. Its expected outcome is now quiet. A separate regression test requires the system to retain both the lingering and scanning observations while rejecting the false grabs. This is a deliberate change in the expected behaviour of the scenario.

**History reset experiment.** In the comparison runner only, a gap longer than 1.2 seconds can clear pose history, item evidence and pending updates. It preserves the existing alert cooldown and zone history. Resetting risks losing useful context when the person reappears. We leave it disabled in normal operation.

## Run locally

Use the environment and usage guidance in [the protocol](PROTOCOL.md). On a fresh workspace the commands below fetch public inputs and keep footage and poses outside the report. Omit the first command if you already have the matching baseline cache. The comparison uses a separate pose directory and the additional YOLOv8n COCO model.

```bash
python benchmark.py --download --out baseline.json
python benchmark.py --replay --early-check --out early.json
python benchmark.py --download --compare --out recovery.json
python pilot_report.py recovery.json comparison.html --baseline baseline.json --early early.json
```

For subsequent comparisons use `python benchmark.py --replay --compare --out recovery.json`. Cached poses must come from the matching protocol. Re-extract in a new work directory if changing weights or tracking settings.

To try the first eligible check on your own authorised video, run

```bash
python detect.py --source clip.mp4 --mode rules --fps 10 --imgsz 416 --early-check --privacy skeleton --alerts-dir alerts/early
```

For tracking recovery, replace `--early-check` with `--continuity`. Add `--held-items` to enable object evidence. Use a different alerts folder per experiment.

## Interpretation

The same 12 clips informed development and evaluation. The four normal clips contain little footage of people. Time matches can refer to a different person. Extra tracked frames measure availability, not tracking accuracy. A true continuity benchmark would need reference identities, hand annotations and product interactions. No person or item labels were inferred from the event annotations. A COCO detection near a wrist cannot prove ownership, payment status, or what happened during occlusion.

### Why object evidence can reduce sensitivity

On clip 017, the recovery tracker gave track 5 enough samples for an alert at 12.2 seconds. Pose-only cues included waist and pocket movements, stillness and bending. With the item detector enabled, it reported no visible item before those movements. The rule engine therefore discounted the hand cues. COCO covers few retail products. A store-specific comparison should label wrist visibility, whether a product is actually visible, and whether the product falls inside the detector's vocabulary. Treat an unrecognised product as an evidence gap when reviewing the result.
