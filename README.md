# Retail Theft Behaviour Detector

Flags **suspicious-looking behaviour** in store CCTV and tells the reviewer **exactly what it saw, how sure it is, and
what innocent explanations to rule out**:

> `ALERT (medium confidence): Reached Door holding an item without stopping at checkout`
> `consider: May have paid at a till or self-checkout the zone map does not cover, or be returning an item.`

Every alert comes with a captioned snapshot and short clip for a **human reviewer**. It never acts on its own.

```
video ─► YOLOv8-pose + ByteTrack ─► one skeleton track per person
            │                              │
            │                              ├─► 32-frame window ─► 59 behaviour features ─► model (GBM or GRU) ─► score
            │                              ├─► kinesic cues: hand to pocket / waist / bag, scanning, crouching ... ┐
            │                              ├─► store zones: checkout / exit / stockroom / staff area             ├─► risk (rules)
            │                              ├─► between people: item hand-off, someone standing beside           ┤
            │                              └─► StoreScan: unusual for THIS store (learned from normal footage) ┘
            └─► optional object detector ─► "item in hand?" / "hand at a bag?" (feeds all of the above)

model score and/or rules risk ─► smoothing, cooldown, escalation ─► ALERT + reasons + confidence + "consider"
                                  ─► evidence saved under a privacy mode ─► (optional) webhook to staff
                                  ─► reviewer records confirmed / innocent / unsure ─► precision + suggested threshold
```
The classifier sees skeleton geometry and (optionally) item/bag flags. No faces, clothing, skin tone or identity.

## Try it in 2 minutes (no GPU, no video, no YOLO)
```bash
pip install -r requirements-lite.txt
python scenarios.py gallery --out gallery.mp4     # ~6-minute video tour of 12 situations, incl. a busy store with a thief among ten people
python scenarios.py run                           # the matrix below: 23 situations, what the system does in each
python demo_video.py                              # two-person demo with live behaviour panel (--scenario bag for the bag one)
python selftest.py                                # whole pipeline on synthetic people
python tests/run_tests.py                         # 149 tests (pytest also works if installed)
```

## What it notices
| Cue | Meaning |
|---|---|
| `item_concealed_pocket / _waist / _bag / _hidden` | hand held an item, went into a **pocket / waistband-jacket / bag / out of view**, and came out with no visible item (or hasn't yet) |
| `hand_in_pocket`, `hand_at_waist`, `hand_in_bag`, `hand_hidden` | hand in a concealment zone, with item status shown (unknown / none / still held) |
| `item_retrieved`, `item_picked` | took an item **out** of a pocket (usually a phone) / picked an item up |
| `rapid_grabs` | picked up 3+ items within ~8 s (sweeping a shelf) |
| `scanning`, `stood_still`, `crouching`, `repeated_hand_to_body` | looking around, stopped, bent over, hands to pocket/waist 3+ times |
| `left_without_checkout` | **reached the exit holding (or after hiding) an item without standing at the tills** |
| `entered_restricted`, `lingering_watch` | walked into the stockroom / spent a long time at a high-value shelf |
| `item_handoff_given / _received` | an item passed from one person to another |
| `stood_close_to_other` | someone stood right beside a person while they concealed something ("possible shielding") |
| `unusual_for_store` | StoreScan's second opinion: this person is doing something unusual **for this store** (see below) |

Item and bag signals come from an object detector (`--held-items`). Without it item status is *unknown* and the
system never claims a hand was empty. A hand that merely *rests on a carried bag* is not treated as going into it.

## Store layout (zones)
Tell the system where things are (`zones.example.json`; polygons are normalised 0-1, so any resolution works):
```bash
python detect.py --source clip.mp4 --held-items --zones zones.json --show
```
| role | effect |
|---|---|
| `exit` + `checkout` | walking into the exit holding an item (or after hiding one) without standing at checkout for 3+ s => `left_without_checkout` |
| `restricted` | entering is an alert (stockroom, back office) |
| `watch` | long dwell at a high-value shelf is noted |
| `staff_area` | anyone who spends 2+ s here is treated as **staff: their alerts are muted** (restocking resembles a sweep) |

Zones are a heuristic: a second till, self-checkout or a scanner app is invisible to them, so every zone cue comes with
"innocent explanations". Draw polygons carefully: a `staff_area` that customers can step into would mute a thief.

## Alerts
Every alert answers: *what happened, how urgent, how sure, where, who else, and what could be innocent?*
- **Priority**: **P1** look now (the person is at, or has just reached, the exit with an item and there is real evidence), **P2** review soon, **P3** for information.
- **Incident**: the alert, its update and any escalation about one story share an id (`INC-001`), and priority can rise as the story develops (a hidden item, then the door: P2 -> P1).
- **Update / escalation**: if a concealment is still in progress ("has not come out") an **UPDATE** says how it ended; during cooldown a *new serious* event (heading for the door after hiding an item) breaks through as an **ESCALATION**.
- **Confidence** (high / medium / low) reflects how much independent evidence agrees, and is **lowered when the person was only partly in view** (a shoulder hidden behind someone else). It is not a verdict on the person.
- **Who and where**: other people involved (hand-off partner, someone standing beside them: never staff, never people just walking past) and the zone the person is in now.
- **Consider**: innocent explanations tied to the behaviours seen, plus data gaps ("the item detector was off").
- **Storyboard**: not one snapshot but the key moments, *item in hand -> hand goes in -> during -> after*, each **cropped on the flagged person** (essential in a crowd), privacy applied, with the time and what the item detector said at that moment (judged over about a second so one flickering frame can't contradict the story).
- **Review page**: `python make_report.py --alerts-dir alerts` builds one HTML page: incidents most urgent first, each with its storyboard, a behaviour timeline, how it developed, what to rule out and the evidence files. Plain HTML, no scripts, everything escaped, links relative (the folder can be mailed).
- **Model weights**: for model alerts each behaviour shows how much the score drops if it is edited out (overlapping behaviours share credit).
- **Rules mode** (`--mode rules`, no training): risk = noisy-OR over evidence *families*, alert at `--rule-threshold` 0.75.
  Hand-to-pocket/waist/bag visits and their `repeated_hand_to_body` summary are **one** family (the same hand movements
  described twice), and standing still / lingering is context, not corroboration. So hands in coat pockets while browsing
  can never alert on their own, however often they repeat: a hand-to-body story needs independent corroboration —
  crouching, scanning, rapid grabs, an item picked up shortly before the hand went to the pocket, a hand-off, someone
  standing close, StoreScan unusualness, or a primary cue (item seen going in and not coming out, leaving without
  checkout, entering a restricted area). The alert text names what corroborated it. Weak evidence decays with age, and
  the same evidence families do not re-alert for 60 s after an alert unless something new appears. A heuristic: tune it
  with `evaluate.py --sweep`.
- Everything is logged to `alerts/alerts.jsonl` (behaviours with timestamps, priority, incident, confidence, considerations, evidence paths) and sent to the webhook.

## StoreScan: what is unusual for *this* store
The cues above recognise behaviours somebody wrote a rule for; the model needs labelled thefts. **StoreScan**
(`rtd/storescan.py`) needs neither: feed it ordinary footage and it learns what normal looks like in your store —
how long people stay in each zone and in the store, how they move, which routes they take, how many gather where,
which way traffic flows. Then it sweeps the whole store (every person, every zone, and the open floor between them,
named like `aisle C4`) and reports anything that does not fit, in plain words:

> `Has been standing still at aisle C4 for 47 s; a typical stop is 6 s and 95% of normal ones end within 14 s`

Findings are sorted **security** (loitering, long stay, pacing, running, against the flow, odd route, revisiting,
stationary cluster), **safety** (a person lying on the floor — P1, and it needs no baseline) and **operations**
(a crowd, a long queue). "Unusual" is not "wrong": findings are prompts to look, with the numbers behind them.
When a person with an open security finding also trips a theft cue, the alert gains an `unusual_for_store`
corroborating cue. The learned profile is only aggregate numbers (distributions, counts, a traffic-flow field) —
no images, skeletons or identities — so it can be shared and version-controlled. A short baseline makes the
scanner deliberately more conservative, and a check only activates once it has enough normal observations.

StoreScan runs in the live `detect.py` loop. Learn a profile from ordinary footage first (no theft labels,
the longer the better; it is saved on exit, including on Ctrl+C), then scan against it:

```bash
python detect.py --source normal_day.mp4 --zones zones.json --storescan-learn store_profile.json
python detect.py --source rtsp://camera/stream --held-items --zones zones.json \
    --storescan-profile store_profile.json --twin --webhook https://...
```

While scanning, every finding that opens is printed, appended to `alerts/storescan.jsonl`, posted to
`--webhook` (as a `store_anomaly` event) and listed on the `--twin` panel; a security finding on a person
also corroborates their theft alert as an `unusual_for_store` cue. The profile carries the zone map and
frame size it was learned with (`--zones` only fills in when it has none), and `detect.py` warns if the
source resolution differs from the profile's. Learning and scanning cannot be combined in one run.
The library API is still there for recorded tracks:

```python
from rtd.storescan import StoreScanner
learner = StoreScanner(None, scene=scene, frame_size=(1280, 720))   # learning: only observes
for k, t, dets in normal_footage:
    learner.update(k, t, dets)
profile = learner.build_profile(); profile.save("store_profile.json")

scanner = StoreScanner(profile)                                     # scanning
monitor = TheftMonitor(..., scene=scene, scanner=scanner)
alerts, scores = monitor.update(k, t, dets)
new_findings = monitor.new_findings                                 # findings that opened this frame
```

`rtd/scan_scenarios.py` builds synthetic normal days and injectable anomalies (loiterer, pacer, runner, person
down, crowd, ...) so the logic is tested without footage, including false-finding rates on held-out normal days.

## Reviewer feedback loop
Alerts only get better if somebody records what they actually were. After reviewing an incident:

```bash
python review.py record INC-001 confirmed --alerts-dir alerts --reviewer sam --note "left without paying"
python review.py record INC-002 innocent  --alerts-dir alerts --note "own phone, paid at self-checkout"
python review.py record INC-003 unsure    --alerts-dir alerts
python review.py list    --alerts-dir alerts     # latest outcome per incident
python review.py summary --alerts-dir alerts     # counts, precision, suggested --rule-threshold
```

Outcomes are appended to `alerts/feedback.jsonl` (history is never rewritten; re-reviewing an incident appends a
line and the latest one counts). **Precision = confirmed / (confirmed + innocent)**; `unsure` is counted but kept
out of the denominator. The summary *suggests* a recalibrated rule threshold with a deliberately slow heuristic
(`rtd/feedback.py`): no change until at least 20 incidents are labelled; precision under 50% raises the threshold
by 0.10, under 70% by 0.05; precision at least 90% over 20+ confirmed trials a 0.03 lower bar for borderline cases
(alert outcomes alone cannot measure missed thefts, so that step is small and must be watched); the suggestion is
always bounded to 0.50-0.95. **Nothing is changed automatically** — applying it (`detect.py --rule-threshold ...`)
is a human decision. The HTML review page shows each incident's recorded outcome and the running counts.

## Store twin panel
`--twin` appends a top-down panel to the right of the annotated frame in `--save-video` (and `--show`) output:
one dot per person at their foot position over the zone map, coloured green / amber / red by risk (alerted people
get a white ring), with the most recent alerts listed underneath. It uses no camera pixels, so the panel itself
is privacy-safe, and it answers "where is everybody and who do I look at?" at a glance in a crowd.

```bash
python detect.py --source clip.mp4 --held-items --zones zones.json --twin --save-video annotated.mp4
```

The renderer is a pure function (`rtd/twin.py: render_twin(frame_size, detections, zones=..., findings=...)`), so
it also works standalone — e.g. feeding it StoreScan findings — and is tested without video.

## Privacy and notifications
`--privacy` controls what saved evidence (and the live preview) shows:
| mode | evidence shows |
|---|---|
| `blur-others` (default) | faces of everyone **except** the flagged person are pixelated |
| `blur-all` | every face pixelated: body language stays, identity doesn't |
| `skeleton` | **no camera pixels at all**: skeletons, boxes and zones on a dark canvas |
| `none` | raw video |

Faces are located from pose keypoints (no face detector, no face recognition). A face the pose model missed is **not** hidden:
this reduces risk, it is not a guarantee. `--webhook URL [--webhook-format slack] [--camera NAME]` posts each alert (behaviours,
confidence, "consider" notes, evidence paths; no images or identities) without ever blocking the video loop.

## Scenario matrix
`python scenarios.py run` plays 23 short stories through the real monitor in a simulated store and checks each against what is
*documented*. The tests fail if behaviour drifts. Three are **busy stores**: about ten people, one of whom is the thief (or behaves
oddly), plus a long benign queue. They check that a crowd neither hides a theft nor causes false alarms, and that ten people run
about 20x faster than real time. Add your own in `rtd/scenarios.py` (a builder returning people + an expectation).

| scenario | situation | expected | result |
|---|---|---|---|
| `pocket_theft` | Item into pocket, hand comes out empty | alerts | PASS |
| `waistband_theft` | Item tucked into waistband / jacket | alerts | PASS |
| `bag_theft` | Item dropped into a bag | alerts | PASS |
| `sweep_theft` | Sweeping several items into a bag | alerts | PASS |
| `walkout` | Walks out holding an unpaid item | alerts | PASS |
| `conceal_then_exit` | Hides an item, then leaves without paying | alerts | PASS |
| `restricted_entry` | Walks into the stockroom | alerts | PASS |
| `loiter_premium` | Lingers at the premium shelf, scanning | alerts | PASS |
| `handoff_accomplice` | Hands an item to a companion who pockets it | alerts | PASS |
| `shielded_concealment` | Concealment with a person standing right beside | alerts | PASS |
| `busy_store_theft` | A thief among ten shoppers | alerts | PASS |
| `busy_store_odd_one` | One odd person in a busy store | alerts | PASS |
| `busy_store_queue` | A long queue at the tills | stays quiet | PASS |
| `phone_from_pocket` | Takes a phone out of a pocket | stays quiet | PASS |
| `carrying_own_bag` | Just carrying a bag | stays quiet | PASS |
| `browsing_comparing` | Browsing, looking around, comparing | stays quiet | PASS |
| `paid_at_till` | Picks an item, pays at the till, leaves | stays quiet | PASS |
| `staff_restocking` | Staff member restocking shelves | stays quiet | PASS |
| `lim_item_in_fist` | small item hidden in a closed fist | **misses** (documented) | LIMITATION |
| `lim_fast_snatch` | very fast snatch | **misses** (documented) | LIMITATION |
| `lim_shelf_occlusion` | legs and hips hidden behind a shelf | **misses** (documented) | LIMITATION |
| `lim_no_item_detector` | walkout with the item detector off | **misses** (documented) | LIMITATION |
| `lim_restock_unmuted` | staff restocking with no staff zone configured | **false alarm** (documented) | LIMITATION |

The limitation rows are the point: each one is a situation where the system is **known to be wrong**, with the reason
(`python scenarios.py run` prints it). In particular: it cannot see a small item in a closed fist, ignores hand visits under
0.5 s, needs shoulders and hips visible, needs the item detector for "leaving with an unpaid item", and restocking
resembles a sweep unless a `staff_area` is defined.

## Real use, step by step
```bash
pip install -r requirements.txt
```
1. **Videos**: `data/videos/normal/*.mp4` and `data/videos/theft/*.mp4`. Public starting points: UCF-Crime (Shoplifting class), DCSASS. Your own cameras work best (check legal clearance). Make the normal set rich in look-alikes: phones, keys, wallets, carried bags, restocking.
2. **Extract poses** (slow, once): `python extract_poses.py --videos data/videos --out data/poses --held-items --device cuda:0`
3. **Label the real moments** (optional, the biggest accuracy win): `annotations.csv` with `video,start_s,end_s,track_id` (`track_id` stops bystanders being labelled as thieves).
4. **Train**: `python train.py --poses data/poses --annotations annotations.csv --backend gbm` (`gbm` needs no PyTorch and is usually best for a few hundred clips; `gru` for much more data). The alert threshold is **calibrated at the event level**: validation videos are replayed through the real monitor and the threshold with the most incidents caught within `--max-false-per-hour` wins. (`--calibrate window` picks per single window; in my synthetic test that caught only 2 of 6 held-out thefts where the event-calibrated threshold caught all 6.) The window-level precision printed on the TEST line gets worse at that threshold on purpose: judge with `evaluate.py`.
5. **Evaluate like an operator**: `python evaluate.py --poses data/poses --annotations annotations.csv --model models/theft_gbm.joblib --sweep 0.3,0.5,0.7,0.9` reports incidents caught, delay, and **false alerts per camera-hour** (also `--mode rules`, `--zones`). **Run it on normal footage from your own cameras first**: that measures false alerts directly.
6. **Run**: `python detect.py --source rtsp://user:pass@camera/stream --held-items --zones zones.json --webhook https://...` (add `--twin --save-video annotated.mp4` for the top-down panel).
7. **Close the loop**: reviewers record `confirmed / innocent / unsure` per incident with `review.py`; once 20+ are labelled its summary reports precision and suggests a recalibrated `--rule-threshold` for a human to apply.

Tune behaviour thresholds without code: `python -m rtd.cues > cues.json`, edit, then `--cue-config cues.json` (typos are rejected, not ignored).
Models trained with `--held-items` data must be run with `--held-items`; checkpoints record this and the tools warn on a mismatch.

## Testing: what is and isn't covered
`python tests/run_tests.py` runs 149 tests: features, cues (detector flicker, bag-carrying, phone look-alikes, "never claim empty
without a detector"), zones, group cues, assessment, alert quality, storyboard + report, privacy, webhooks, StoreScan (learning from
synthetic normal days, injected anomalies, false findings on held-out normal days, its corroborating cue in the monitor,
and the live `detect.py --storescan-learn` / `--storescan-profile` path: profile saved, finding printed/logged/webhooked), the reviewer
corroboration gating (pocket-only shoppers never alert; pocket + crouch/scan/pick-then-pocket do), the reviewer
feedback loop (precision, the bounded threshold heuristic, outcomes on the review page, the `review.py` CLI), the store-twin panel
(including `detect.py --twin --save-video`), the 23-scenario matrix (incl. crowds and a speed guard), and the **real command-line
pipeline** (extract -> train -> evaluate -> detect, including zones + skeleton privacy + webhook).
**Not covered here:** the PyTorch GRU backend (`--backend gru`) and the live YOLO models, because they need torch, weights and
downloads. They are syntax-checked and follow standard patterns; `python selftest.py --torch` exercises the GRU on your machine.
Everything measured here is on synthetic people: it shows the logic works, **not** how accurate it is on real footage.

## Limitations & responsible use
- A pose model detects **behaviour that resembles concealment, not theft**. Innocent actions (a phone in a pocket, your own bag, a
  family member handing over a product, restocking) trigger false alerts. Treat every alert as a prompt for staff to look,
  **never as proof**, and never as grounds for automatic action. Hand-off and "standing close" cues are weak on their own on purpose.
- "Comes out empty" means **"no item visible"**; the default COCO detector knows few retail products (it ignores phones on
  purpose). For real use train a detector on your products: `--object-weights best.pt --custom-objects`.
- Zones assume a front-ish camera. Overhead/fisheye views need re-tuning. Tracker ID switches during occlusion reset a person's
  history. On a live stream, if processing is slower than real time, lower `--fps` or use a GPU.
- Keep a human in the loop and record reviewer outcomes (`review.py`): precision from confirmed/innocent judgements is the
  number that says whether the threshold is right for your store. Audit false-alert rates across groups of people before deployment.
  Don't add face recognition or appearance features. Muting "staff" by zone is a policy choice: review it.
- Follow local law on CCTV analytics: signage, data protection, retention limits, employee-monitoring rules. Delete non-flagged
  footage quickly and restrict access to alert clips.
- `opencv-python-headless` (servers, Docker) works: windows are only touched with `--show`.
- Model files (`.joblib`, `.pt`) are pickles: **only load models you trained yourself.** Pretrained weights are not included.

## Files
| File | Purpose |
|---|---|
| `extract_poses.py`, `train.py`, `evaluate.py`, `detect.py` | the pipeline: extract -> train -> evaluate -> run (`detect.py --twin` adds the store-twin panel) |
| `review.py`, `make_report.py` | record reviewer outcomes / precision + suggested threshold; HTML review page |
| `scenarios.py`, `demo_video.py`, `selftest.py` | scenario matrix + gallery video, two-person demo, synthetic end-to-end check |
| `zones.example.json` | a sample store layout |
| `rtd/cues.py` | named kinesic cues, explanation text, risk score, `CueConfig` |
| `rtd/zones.py`, `rtd/groups.py`, `rtd/assess.py` | store layout, cues between people, confidence + considerations |
| `rtd/monitor.py` | per-person history, model/rules alerts, updates, escalation, staff muting |
| `rtd/features.py`, `rtd/gbm.py`, `rtd/model.py`, `rtd/scoring.py` | features, gradient-boosting backend, GRU backend, shared loader |
| `rtd/objects.py`, `rtd/pose.py` | item/bag detector, video + YOLO pose |
| `rtd/storescan.py`, `rtd/scan_scenarios.py` | StoreScan: learn normal for this store, sweep for anomalies; synthetic normal days + injected anomalies |
| `rtd/feedback.py`, `review.py` | reviewer outcomes (confirmed / innocent / unsure), precision, suggested rule threshold |
| `rtd/twin.py` | store-twin panel: people as risk-coloured dots over the zone map + recent findings/alerts |
| `rtd/privacy.py`, `rtd/notify.py` | evidence privacy modes, webhooks (alerts and StoreScan findings) |
| `rtd/evidence.py`, `rtd/report.py`, `make_report.py` | storyboard of key moments, HTML review page (shows reviewer outcomes) |
| `rtd/scenarios.py`, `rtd/synth.py` | scenario library (incl. crowds), synthetic people |
| `rtd/draw.py`, `rtd/render.py` | dressed people, items, bags and a drawn store; scenario video + alert card |
| `rtd/data.py`, `rtd/metrics.py`, `rtd/textutil.py` | windowing/labels/splits, thresholds, text helper |
| `tests/` | 149 tests; `python tests/run_tests.py` |
