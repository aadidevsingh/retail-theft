# Normal footage — sourcing notes for false-alert measurement

Precision on two labelled clips says nothing about how often the
detector cries wolf on ordinary shopping. That number — false alerts
per camera-hour — needs normal footage, and a lot more of it than the
194.2 s in the pilot (`docs/EVALUATION.md`). This note records where
normal clips come from, what counts as a usable one, and what is still
missing. The manifest is `eval/manifests/normal-footage.json`.

## Current set

Four UCF-Crime normal clips already used in the pilot
(`Normal_Videos_003/006/010/014_x264`, 194.2 s total, durations in the
manifest). Source: UCF-Crime (Sultani, Chen & Shah, CVPR 2018),
official page
https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/
— no licence is stated there or on the mirror the pilot used, so the
footage is research/evaluation use only and is **not** redistributed in
this repo; clip hashes are in `benchmarks/ucf/sources.csv` so a local
copy can be verified. Manifest paths point at a local `videos/normal/`
folder next to the repo root layout the pilot used; adjust locally,
the ids and durations are the stable part.

At the pilot threshold these clips raised 0 alerts. With 0.054
camera-hours that is compatible with almost any false-alert rate, so
it is recorded as "no alerts observed", never as a rate.

## What a usable normal clip looks like

The failure mode being measured is ordinary behaviour that resembles
the cues: hands in coat pockets, browsing while standing still,
crouching to a low shelf, putting items in a bag or basket, phone at
the waist, groups standing close. A useful normal set therefore
deliberately includes:

- shoppers in coats/jackets with hands in pockets, browsing slowly;
- crouching/bending to low shelves and standing back up with items;
- items going into bags, baskets and trolleys, and checkout queues;
- more than one person in frame, people crossing and occluding;
- varied camera heights/angles and shop layouts, not one aisle.

Clips where nothing happens (empty aisles, staff-only views) pad the
denominator without testing anything and should be a small share.

## How much is enough

False alerts per camera-hour is a rate, so the footage has to be long
enough for the rate to be distinguishable from zero: a handful of
camera-hours only bounds very bad rates. The working target is tens of
camera-hours across several stores/cameras before quoting a rate, and
every quoted rate must carry its footage duration next to it, the
same counts-next-to-ratios rule as precision/recall.

## Adding clips

1. Add the clip to `eval/manifests/normal-footage.json` with a stable
   id, `label: "normal"`, measured `duration_s` and a `source` naming
   where it came from and its licence/permission basis. No footage
   files in the repo unless the licence clearly allows redistribution.
2. Prefer whole, untrimmed camera segments over cherry-picked quiet
   stretches — trimming out the busy parts biases the rate down.
3. If a "normal" clip turns out to contain an incident, relabel it and
   give it ground-truth windows instead of quietly dropping it.

## Still missing

- Hours-scale normal footage (the current set is minutes).
- Normal footage from more than one camera/store type.
- A run of the current detector over a normal set large enough to
  break false alerts down by cue family on real data
  (`eval/false_alerts.py` does the counting once alerts exist).
