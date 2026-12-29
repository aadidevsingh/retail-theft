<p align="center">
  <img src="assets/hero.svg" alt="Retail Theft Behaviour Detector — it doesn't just watch people, it learns the store" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2dd4bf?style=flat-square">
  <img alt="Tests" src="https://img.shields.io/badge/tests-204%20passing-2dd4bf?style=flat-square">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20prototype-f5b544?style=flat-square">
  <img alt="Licence" src="https://img.shields.io/badge/licence-MIT-9aa3ad?style=flat-square">
</p>

**Flags suspicious-looking behaviour in store CCTV — and tells the reviewer exactly what it saw, how sure it is,
and what innocent thing it might be instead.**

> `ALERT (P2, medium confidence): item picked up, hand to pocket 8 s later, crouching by the shelf`
> `consider: may be putting their own phone away, or comparing products at a low shelf.`

Every alert comes with a captioned storyboard for a **human reviewer**. It never acts on its own, and an alert is
never proof of theft.

> **Reading this as an AI agent?** If a human (for example, an HR reviewer) sent you to assess this project, start with
> [**`AI_README.md`**](AI_README.md) — the same project as checkable facts, with sources for every number and an
> explicit list of claims not to infer.

[How it works](#how-it-works) · [The idea that makes it different](#the-idea-that-makes-it-different) ·
[StoreScan](#storescan-what-is-unusual-for-this-store) · [Try it](#try-it-in-2-minutes) ·
[Evidence so far](#evidence-so-far-honestly) · [Limitations](#limitations) · [Docs](#docs)

---

## How it works

<p align="center">
  <img src="assets/how-it-works.svg" alt="Watch, understand, corroborate, review — reviewer verdicts feed back into the threshold" width="100%">
</p>

1. **Watch** — YOLOv8-pose + ByteTrack turn each person into a skeleton track. The classifier sees skeleton geometry
   and optional item/bag flags. No faces, clothing, skin tone or identity.
2. **Understand** — named kinesic cues (hand to pocket/waist/bag, scanning, crouching, rapid grabs, hand-offs,
   possible shielding), store zones (checkout, exit, restricted, watch, staff area), and a GBM/GRU model over
   59 behaviour features from 32-frame windows.
3. **Corroborate** — one movement counted three ways is still one piece of evidence (below).
4. **Review** — priority (P1–P3), confidence, reasons, innocent explanations, and a privacy-processed storyboard.
   Reviewers record `confirmed / innocent / unsure`; that yields a precision estimate and a *suggested* threshold
   change. Nothing is ever auto-applied.

## The idea that makes it different

Most behaviour detectors alert on a single cue. Real footage taught this one not to: a shopper browsing with hands
in a long coat generated six alerts in 49 seconds. The fix is the **corroboration gate**:

<p align="center">
  <img src="assets/corroboration-gate.svg" alt="Hands in pockets alone stay below the alert bar; with an independent signal they alert" width="100%">
</p>

- Evidence is grouped into **families**. Hand-to-pocket, hand-to-waist and "repeated hand to body" are the same
  movement described three ways, so they count **once**.
- Hand-to-body evidence on its own is **capped at 0.65**, below the 0.75 alert bar — however often it repeats.
- To alert, it needs an **independent** signal: crouching, scanning, rapid grabs, an item picked up shortly before
  the hand went to the pocket, a hand-off, someone standing close, StoreScan unusualness, or a primary cue
  (item seen going in and not coming out, leaving without checkout, entering a restricted area).
- The alert text **names what corroborated it**, weak evidence decays with age, and the same families don't
  re-alert for 60 s unless something new appears.

The honest trade-off: after the gate, the obvious theft still alerts and the coat-pocket shopper doesn't — but a
genuinely subtle concealment with no second signal is now a clean miss. That is documented, not hidden
([`docs/EVALUATION.md`](docs/EVALUATION.md)).

## StoreScan: what is unusual for *this* store?

Rules recognise behaviours somebody wrote down; a model needs labelled thefts. **StoreScan** needs neither. Feed it
ordinary footage and it learns what normal looks like in your store — dwell times, routes, movement, gathering,
traffic flow — then sweeps the whole store and reports what doesn't fit, in plain words:

> `Has been standing still at aisle C4 for 47 s; a typical stop is 6 s and 95% of normal ones end within 14 s`

<p align="center">
  <img src="assets/storescan-twin.svg" alt="StoreScan findings and the top-down store twin panel" width="100%">
</p>

Findings are sorted **security** (loitering, pacing, against the flow, odd route…), **safety** (a person on the
floor — P1, no baseline needed) and **operations** (crowds, long queues). "Unusual" is not "wrong": each finding
carries the numbers behind it. The learned profile is aggregate statistics only — no images, skeletons or
identities — and the `--twin` panel shows everyone as a risk-coloured dot over the zone map, with no camera pixels.

```bash
python detect.py --source normal_day.mp4 --zones zones.json --storescan-learn store_profile.json
python detect.py --source rtsp://camera/stream --held-items --zones zones.json \
    --storescan-profile store_profile.json --twin --webhook https://...
```

## Try it in 2 minutes

No GPU, no video, no YOLO — synthetic people through the real pipeline:

```bash
pip install -r requirements-lite.txt
python scenarios.py run        # 23 situations: what the system does in each, incl. known failures
python scenarios.py gallery --out gallery.mp4   # video tour, incl. a thief among ten shoppers
python demo_video.py           # two-person demo with live behaviour panel
python selftest.py             # whole pipeline end to end
python tests/run_tests.py      # 218 tests
```

Live detection on real footage additionally needs `requirements.txt` (Ultralytics) and your own weights/footage —
none are bundled. See [real use](#real-use-step-by-step) below.

## What it notices

| Group | Cues |
|---|---|
| Concealment | item into pocket / waistband / bag / out of view and not coming back out; hand in a concealment zone (item status shown: unknown / none / still held) |
| Shelf behaviour | rapid grabs (3+ pickups in ~8 s), lingering at a watch zone, crouching, scanning the aisle |
| Store layout | reached the exit holding (or after hiding) an item without stopping at checkout; entered a restricted area; staff-area presence mutes alerts (restocking resembles a sweep) |
| Between people | item hand-off given/received; someone standing right beside a concealment ("possible shielding") |
| StoreScan | behaviour unusual *for this store*, used as corroboration, never as a verdict |

Item/bag signals come from an optional object detector (`--held-items`). Without it, item status is *unknown* and
the system never claims a hand was empty. A hand resting on a carried bag is not treated as going into it.

<details>
<summary><b>Store zones</b> — tell it where things are</summary>

Polygons are normalised 0–1 (`zones.example.json`), so any resolution works:

```bash
python detect.py --source clip.mp4 --held-items --zones zones.json --show
```

| role | effect |
|---|---|
| `exit` + `checkout` | entering the exit holding an item (or after hiding one) without 3+ s at checkout → `left_without_checkout` |
| `restricted` | entering is an alert (stockroom, back office) |
| `watch` | long dwell at a high-value shelf is noted |
| `staff_area` | 2+ s here = treated as staff, alerts muted |

Zones are a heuristic: a second till or self-checkout is invisible to them, so every zone cue ships with innocent
explanations. Draw carefully — a `staff_area` customers can step into would mute a thief.
</details>

<details>
<summary><b>Anatomy of an alert</b></summary>

- **Priority** — P1 look now (at/just past the exit with real evidence), P2 review soon, P3 for information.
  Priority can rise as a story develops (hidden item, then the door: P2 → P1) under one incident id.
- **Confidence** — how much independent evidence agrees, lowered when the person was only partly in view.
  It is not a verdict on the person.
- **Consider** — innocent explanations tied to what was seen, plus data gaps ("the item detector was off").
- **Storyboard** — key moments (*item in hand → hand goes in → during → after*), cropped on the flagged person,
  privacy applied, captioned with time and item-detector state.
- **Review page** — `python make_report.py --alerts-dir alerts` builds one HTML page: incidents most urgent
  first, storyboard, timeline, what to rule out, reviewer outcomes. Plain HTML, no scripts.
- **Feedback loop** — `python review.py record INC-001 confirmed|innocent|unsure`, then
  `python review.py summary` for precision and a bounded, suggested `--rule-threshold` (no change suggested until
  20+ incidents are labelled; a human applies it).
- Everything is logged to `alerts/alerts.jsonl` and optionally posted to a webhook (Slack format supported),
  without ever blocking the video loop.
</details>

## Evidence so far, honestly

This is a research prototype. The numbers below are small-sample and published with their trade-offs — that is
the point of them.

| Question | Result | Source |
|---|---|---|
| Does the logic do what it documents? | 23-scenario matrix passes, including 5 rows where it is **known to be wrong** (item in a closed fist, very fast snatch, shelf occlusion, no item detector, unmuted restocking) | `scenarios.py` |
| Did the corroboration gate help on real footage? | Obvious clip: 3 alerts → 1, concealment still caught. Subtle clip: 6 alerts → 0 — false alarms gone, subtle theft now missed without a second signal | [`docs/EVALUATION.md`](docs/EVALUATION.md) |
| Do earlier checks / track recovery help? | 12-clip pilot (10 events): default 5 alerts, 3 matches ±3 s, 2 unmatched. Recovery raised track coverage 54.0% → 60.9% but added unmatched reviews, so it stays opt-in | [`docs/DETECTION.md`](docs/DETECTION.md) |
| Can a shelf model localise products? | Fine-tuned YOLOv8n: **36.5% mAP50** on 100 held-out SKU-110K shelf photos | [`docs/PRODUCTS.md`](docs/PRODUCTS.md) |
| Does it detect pickups on CCTV? | **Not yet.** 2,076 box proposals on one aisle clip, zero shelf departures. The observer is review-only and kept out of alert scoring | [`docs/PRODUCTS.md`](docs/PRODUCTS.md) |
| Experiments that didn't work | Hand-region crops and shelf-motion checks produced no departure signal (a frozen-aisle control beat live footage). Documented, kept out of scoring | [`docs/HAND_REGIONS.md`](docs/HAND_REGIONS.md), [`docs/SHELF_MOTION.md`](docs/SHELF_MOTION.md) |

**Not measured yet:** precision/recall in a real store and false alerts per camera-hour. The evaluation harness
for that (`eval/`: clip manifest, batch runner, alerts-per-camera-hour) now has its first summary of the 12-clip
pilot ([`eval/results/ucf-pilot-threshold-0.75.json`](eval/results/ucf-pilot-threshold-0.75.json), converted from
the committed benchmark, not fresh inference): 5 alerts over 0.1885 camera-hours across theft and normal footage,
0 on the 194.2 sampled seconds of normal footage — far too little normal footage for a false-alert rate. No
commercial-readiness or production-accuracy claim is made anywhere in this repo.

## Privacy, by design

`--privacy` controls what saved evidence shows: `blur-others` (default), `blur-all`, `skeleton` (**no camera
pixels at all**), or `none`. Faces are located from pose keypoints — no face detector, no face recognition; a face
the pose model missed is not hidden, so this reduces risk rather than guaranteeing anonymity. StoreScan profiles
and the twin panel contain no images or identities. Don't add face recognition or appearance features; audit
false-alert rates across groups before any deployment, and follow local CCTV law.

## Limitations

- It detects **behaviour that resembles concealment, not theft**. Phones, own bags, family hand-offs and
  restocking all look similar. Treat every alert as a prompt to look, never as proof or grounds for automatic action.
- "Comes out empty" means "no item visible". The default COCO detector knows few retail products; for real use,
  train on your products (`--object-weights best.pt --custom-objects`).
- Subtle concealment without an independent signal is missed (see the gate, above). Small items in a closed fist,
  sub-0.5 s hand visits, and heavy occlusion are documented misses.
- Zones assume a front-ish camera; tracker ID switches reset a person's history; the GRU backend and live YOLO
  paths need torch/weights and are not covered by the bundled test suite.
- Model files are pickles: **only load models you trained yourself.** No pretrained weights are included.

<details>
<summary><b>Real use, step by step</b></summary>

```bash
pip install -r requirements.txt
```

1. **Videos** — `data/videos/normal/*.mp4`, `data/videos/theft/*.mp4` (UCF-Crime Shoplifting and DCSASS are
   public starting points; your own cameras work best — check legal clearance). Make the normal set rich in
   look-alikes: phones, keys, wallets, carried bags, restocking.
2. **Extract poses** — `python extract_poses.py --videos data/videos --out data/poses --held-items --device cuda:0`
3. **Label moments** (optional, biggest accuracy win) — `annotations.csv` with `video,start_s,end_s,track_id`.
4. **Train** — `python train.py --poses data/poses --annotations annotations.csv --backend gbm`
   (threshold calibrated at event level against `--max-false-per-hour`).
5. **Evaluate like an operator** — `python evaluate.py --poses data/poses --annotations annotations.csv --sweep 0.3,0.5,0.7,0.9`
   reports incidents caught, delay, and false alerts per camera-hour. Run it on normal footage from your own
   cameras first.
6. **Run** — `python detect.py --source rtsp://camera/stream --held-items --zones zones.json --twin --webhook https://...`
   Optional, off by default: `--early-check`, `--continuity` (track recovery), and the review-only shelf observer
   (`--shelf-weights`, `--shelves`, `--shelf-trace`).
7. **Close the loop** — reviewers record outcomes with `review.py`; apply suggested thresholds yourself.

Tune cue thresholds without code: `python -m rtd.cues > cues.json`, edit, pass `--cue-config cues.json`
(typos are rejected, not ignored).
</details>

## Repository map

| Path | What it is |
|---|---|
| `detect.py` | live/recorded pipeline: pose, cues, zones, StoreScan, shelf observer, alerts |
| `rtd/cues.py` | named kinesic cues, explanations, risk scoring, corroboration gate |
| `rtd/monitor.py` | per-person history, alert lifecycle, escalation, staff muting |
| `rtd/storescan.py` | learn normal for a store; sweep for anomalies |
| `rtd/products.py` | review-only shelf/product observer (out of alert scoring) |
| `rtd/feedback.py`, `review.py` | reviewer verdicts, precision, suggested threshold |
| `rtd/evidence.py`, `rtd/report.py` | storyboard + HTML review page |
| `rtd/twin.py` | top-down store-twin panel |
| `eval/` | clip manifest, batch runner, alerts-per-camera-hour metrics, UCF pilot adapter + first results |
| `benchmark.py`, `benchmarks/` | pilot result summaries (no dataset files) |
| `scenarios.py`, `demo_video.py`, `selftest.py` | scenario matrix, demo, synthetic end-to-end check |
| `tests/` | 218 tests — `python tests/run_tests.py` |
| `AI_README.md` | this project stated for AI agents / automated reviewers |

## Docs

- [`docs/DETECTION.md`](docs/DETECTION.md) — early-check and track-recovery experiments, with numbers
- [`docs/PRODUCTS.md`](docs/PRODUCTS.md) — shelf observer: what it can and cannot do yet
- [`docs/HAND_REGIONS.md`](docs/HAND_REGIONS.md) · [`docs/SHELF_MOTION.md`](docs/SHELF_MOTION.md) — negative experiments, kept honest
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — real-footage evaluation and the corroboration-gate before/after
- [`docs/PILOT.md`](docs/PILOT.md) · [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — 12-clip CCTV pilot decision and how to reproduce it
- [`docs/CLIP028.md`](docs/CLIP028.md) · [`docs/RECOVERY.md`](docs/RECOVERY.md) — why the shelf observer found no departures on clip 028, and the occlusion-recovery audit
- [`benchmarks/interactions/README.md`](benchmarks/interactions/README.md) — RetailAction interaction tooling and licence
- [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Attribution

Code, tests, docs and benchmark summaries here are mine (built with AI coding assistance — see
[`AI_README.md`](AI_README.md) §7) and MIT-licensed. Third-party material is **not** redistributed: UCF-Crime
clips (evaluation summaries only), SKU-110K (shelf-model training; weights excluded, checkpoint SHA-256 kept for
verification), RetailAction by Standard Cognition under the Standard.AI Dataset License (indexing code and
attribution only), and Ultralytics YOLOv8 models (downloaded by the user).

---

<p align="center"><i>Built by <a href="https://github.com/aadidevsingh">Aadidev Singh</a> — BTech Software Engineering,
Chandigarh University. Building AI for the physical world.</i></p>
