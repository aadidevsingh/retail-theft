# Should we pilot live alerts in a store?

**Decision: keep the prototype in offline review.** The default pose rules missed seven of ten labelled events even with a three-second allowance. Reducing the threshold more than doubled reviewer workload without finding another event. Keep 0.75 as the comparison baseline.

[Explore the timelines](pilot.html) · [Reproduce the run](PROTOCOL.md) · [Inspect raw results](../benchmarks/ucf/results.json)

## What we measured

A reviewer needs to see relevant footage quickly, without constantly investigating unrelated alerts. We replayed 11.31 minutes of UCF-Crime CCTV through YOLOv8n-pose, ByteTrack and behavioural rules. Eight shoplifting clips contain ten labelled events. Four general surveillance clips are labelled normal. This convenience sample includes 005 and 016 from earlier development. It is exploratory and cannot establish performance on unseen stores.

| Rule threshold | Primary alerts | Matches within labels | Matches with ±3 s | Unmatched with ±3 s | Alerts on normal clips |
|---|---:|---:|---:|---:|---:|
| 0.65 | 13 | 2 | 3 | 10 | 1 |
| **0.75** | **5** | **2** | **3** | **2** | **0** |
| 0.85 | 0 | 0 | 0 | 0 | 0 |

At the default, median time from event onset to a matched alert was 7.3 seconds. The normal clips total only 194.2 sampled seconds. Just 749 of 1,942 sampled frames contained any tracked person, and clip 006 had none. Zero alerts in that sample gives little information about workload in a busy store.

## Where the system struggled

- **Timing mattered.** Alerts at 60.5 s in 001 and 23.0 s in 016 landed inside their labels. In 031 the alert arrived at 11.3 s, 0.3 s after the labelled interval. That third match depended on the tolerance.
- **Tracking limited the opportunity to alert.** In 017 and 031, no track reached a scheduled rule check with enough history inside the event. In the other six missed events, at least one track reached that point. It may have been a bystander. The JSON field `eligible_checks` counts such timestamps per labelled window.
- **More alerts often meant repeated review.** At 0.65, eight of the thirteen primary alerts came from 001 alone. At 0.75, the two unmatched prompts were in 001 and 022. Their timing does not establish that the observed actions were innocent or suspicious.

## Follow-up

The [detection comparison](DETECTION.md) now tests tracking recovery, general-purpose item evidence and earlier rule evaluation on this same sample.

## Next product experiment

1. Have two reviewers independently annotate the relevant person, visibility, timing, ordinary look-alikes and disagreements on permissioned store footage. Include normal browsing, phones, bags and restocking. Sample routine hours independently of alerts so misses remain measurable.
2. Compare pose-only rules with item evidence on the same development footage. Measure verified event recall, unmatched reviews per staffed camera-hour, time to review and the share of events with a usable track. Inspect disagreements and performance by camera angle.
3. Agree a review budget with store staff. For example, if a reviewer has 15 minutes per hour for 10 cameras and each review takes 45 seconds, capacity is two reviews per camera-hour. This is an illustrative capacity calculation. Measure actual handling time before setting a gate.
4. Freeze settings and evaluate once on separate stores or days. Keep alerts invisible to front-line staff during validation. Require human review, retention limits and a privacy assessment before any operational trial. Never use an alert alone as grounds for intervention.
