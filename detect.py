"""
Step 3: run on a video file, webcam, or RTSP stream and raise EXPLAINED alerts.

Modes
  --mode rules   no trained model needed: named body-language cues (hand in pocket, item went in
                 and nothing came out, looking around, ...) are combined into a risk score.
  --mode model   trained classifier only (see train.py).
  --mode both    either can raise an alert (default; falls back to rules if no model file exists).

Add --held-items to also detect whether a hand is holding an item (enables "hand held an item,
went into the pocket and came out with no visible item"). Without it, item status is "unknown".

Store layout: --zones zones.json (checkout / exit / restricted / watch / staff_area, see rtd/zones.py) adds
"left without stopping at checkout", "entered the stockroom" and mutes staff.  Privacy: --privacy decides what
saved evidence shows (default: other people's faces are pixelated).  --webhook posts each alert to staff.

StoreScan (rtd/storescan.py, the store-wide "unusual for THIS store" radar) runs in the same live loop:
  --storescan-learn store_profile.json   learn what normal looks like from this footage (ordinary shoppers,
                                         no theft labels needed) and save the aggregate profile on exit.
  --storescan-profile store_profile.json sweep against a learned profile: findings are printed, logged to
                                         alerts/storescan.jsonl, posted to --webhook, listed on the --twin
                                         panel, and a security finding on a person corroborates their theft
                                         alert as an `unusual_for_store` cue.  "Unusual" is not "wrong".
--twin appends a top-down store-twin panel (people as risk-coloured dots over the zone map, recent alerts
listed; see rtd/twin.py) to the right of the annotated frame in --save-video / --show output.

On an alert it saves a captioned snapshot + pre-roll clip + a JSON log line with the full list of
detected behaviours, for a HUMAN to review. It never takes action on its own.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from rtd.cues import CueConfig
from rtd.draw import skeleton_overlay
from rtd.evidence import make_storyboard
from rtd.monitor import TheftMonitor
from rtd.notify import alert_payload, finding_payload, notify_async
from rtd.pose import FrameSource, PoseTracker
from rtd.privacy import MODES, apply_privacy
from rtd.storescan import StoreProfile, StoreScanner
from rtd.textutil import wrap_px
from rtd.twin import append_panel, render_twin
from rtd.zones import Scene


def caption(img, title, lines, colour=(60, 60, 255)):
    """Burn a readable caption banner onto the top of a frame (ASCII only: OpenCV fonts)."""
    h, w = img.shape[:2]
    scale = max(0.45, w / 1800)
    ascii_ = lambda t: t.encode("ascii", "replace").decode()
    head = wrap_px(ascii_(title), scale, 2, w - 20)
    body = [r for line in lines[:5] for r in wrap_px(ascii_(line), scale, 1, w - 20)]
    rows = head + body
    lh = int(42 * scale) + 2
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, lh * len(rows) + 10), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    for i, row in enumerate(rows):
        is_head = i < len(head)
        cv2.putText(img, row, (10, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    colour if is_head else (240, 240, 240), 2 if is_head else 1, cv2.LINE_AA)
    return img


def draw(frame, det, score, thr, alerted, cues):
    x1, y1, x2, y2 = map(int, det.box)
    colour = (0, 0, 255) if alerted else (0, 200, 0) if (score or 0) < thr else (0, 165, 255)
    if det.kpts is not None and len(det.kpts) == 17:  # show what the pose model sees
        skeleton_overlay(frame, det.kpts[:, :2], det.kpts[:, 2], colour=(255, 225, 110), thickness=1, alpha=0.85)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    label = f"#{det.track_id}" + (f" {score:.2f}" if score is not None else "")
    cv2.putText(frame, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    y = y2 + 16  # live behaviour tags under the box
    for c in [c for c in cues if c.severity >= 0.3][-2:]:
        cv2.putText(frame, c.text[:48].encode("ascii", "replace").decode(), (x1, min(y, frame.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1, cv2.LINE_AA)
        y += 16


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video path, webcam index (0), or rtsp:// URL")
    ap.add_argument("--mode", choices=["rules", "model", "both"], default="both")
    ap.add_argument("--model", default="models/theft_gbm.joblib", help="trained model (.joblib or .pt)")
    ap.add_argument("--weights", default="yolov8n-pose.pt", help="pose model")
    ap.add_argument("--held-items", action="store_true", help="also detect whether hands hold an item")
    ap.add_argument("--object-weights", default="yolov8n.pt", help="object detector (use a store-specific one for real use)")
    ap.add_argument("--custom-objects", action="store_true", help="treat EVERY class of --object-weights as a shop item")
    ap.add_argument("--fps", type=float, default=10.0, help="processing rate when no model sets it")
    ap.add_argument("--threshold", type=float, default=None, help="override the model threshold")
    ap.add_argument("--rule-threshold", type=float, default=0.75, help="0-1 risk needed for a rules alert")
    ap.add_argument("--min-consecutive", type=int, default=3, help="model: consecutive high scores needed")
    ap.add_argument("--cooldown", type=float, default=30.0, help="seconds between alerts for the same person")
    ap.add_argument("--cue-config", default=None, help="JSON overriding behaviour thresholds (python -m rtd.cues > cues.json)")
    ap.add_argument("--zones", default=None, help="store layout JSON: checkout / exit / restricted / watch / staff_area")
    ap.add_argument("--storescan-profile", default=None,
                    help="StoreScan profile JSON learned from normal footage: sweep for what is unusual for this store "
                         "(findings logged to <alerts-dir>/storescan.jsonl; security findings corroborate theft alerts)")
    ap.add_argument("--storescan-learn", default=None,
                    help="learn a StoreScan profile from this (ordinary) footage and save it to this path on exit; "
                         "cannot be combined with --storescan-profile")
    ap.add_argument("--privacy", choices=MODES, default="blur-others",
                    help="what saved evidence shows: raw video, other people's faces pixelated (default), all faces pixelated, or skeletons only")
    ap.add_argument("--webhook", default=None, help="POST every alert to this URL (any endpoint, or a Slack incoming webhook)")
    ap.add_argument("--webhook-format", choices=["generic", "slack"], default="generic")
    ap.add_argument("--camera", default="", help="camera name included in notifications")
    ap.add_argument("--alerts-dir", default="alerts")
    ap.add_argument("--preroll", type=float, default=8.0, help="seconds of video kept before an alert (clip + storyboard moments)")
    ap.add_argument("--show", action="store_true", help="live preview window")
    ap.add_argument("--save-video", default=None, help="write annotated video to this path")
    ap.add_argument("--twin", action="store_true",
                    help="append a top-down store-twin panel (people as risk-coloured dots over the zones, recent alerts) "
                         "to the right of the annotated frame in --save-video / --show output")
    ap.add_argument("--device", default="cpu", help="'cpu' or 'cuda:0'")
    ap.add_argument("--imgsz", type=int, default=640, help="pose inference image size")
    ap.add_argument("--continuity", action="store_true",
                    help="experimental ByteTrack recovery using lower-confidence detections on active tracks")
    ap.add_argument("--early-check", action="store_true",
                    help="rules only: also evaluate at the first eligible observation")
    ap.add_argument("--shelf-weights", help="review-only product tracker weights, requires --shelves")
    ap.add_argument("--shelf-hand-regions", action="store_true",
                    help="experimental review-only shelf inference around usable wrists")
    ap.add_argument("--shelf-trace", action="store_true", help="log local per-frame shelf decisions without images")
    ap.add_argument("--shelves", help="separate watch polygons around merchandise, not floor zones")
    args = ap.parse_args()
    if args.shelf_hand_regions and not args.shelf_weights:
        ap.error("--shelf-hand-regions requires --shelf-weights and --shelves")
    if args.shelf_trace and not args.shelf_weights:
        ap.error("--shelf-trace requires --shelf-weights and --shelves")
    if bool(args.shelf_weights) != bool(args.shelves):
        ap.error("Use --shelf-weights and --shelves together")
    if args.storescan_profile and args.storescan_learn:
        ap.error("--storescan-profile (scan against a learned profile) and --storescan-learn (learn one from "
                 "this footage) cannot be combined: learn first on ordinary footage, then scan with the result")
    profile = None
    if args.storescan_profile:
        if not Path(args.storescan_profile).exists():
            raise SystemExit(f"No StoreScan profile at {args.storescan_profile}. Learn one first: run on ordinary "
                             f"footage with --storescan-learn {args.storescan_profile}, then scan with "
                             f"--storescan-profile {args.storescan_profile}.")
        profile = StoreProfile.load(args.storescan_profile)

    scorer, thr, win, fps, uses_flags = None, 0.5, 32, args.fps, False
    if args.mode in ("model", "both"):
        if Path(args.model).exists():
            from rtd.scoring import load_scorer  # .pt needs torch, .joblib does not
            scorer, ck = load_scorer(args.model, args.device)
            thr = args.threshold if args.threshold is not None else ck["threshold"]
            win, fps, uses_flags = ck["win"], ck["fps"], ck.get("uses_flags", False)
            if uses_flags and not args.held_items:
                print("[WARNING] this model was trained WITH item/bag flags but --held-items is off: its scores will be "
                      "unreliable. Add --held-items (or retrain without flags).")
        elif args.mode == "model":
            raise SystemExit(f"No model at {args.model}. Train one (train.py) or use --mode rules.")
        else:
            print(f"[info] no model at {args.model}: running rules-only")
    use_rules = args.mode in ("rules", "both") or scorer is None

    src = FrameSource(args.source, fps)
    observer = None
    product_events = deque(maxlen=256)
    if args.shelf_weights:
        from rtd.products import ShelfObserver
        layout = Scene.from_json(args.shelves, src.size)
        if not layout.zones or any(z.role != "watch" or not z.name for z in layout.zones):
            ap.error("--shelves requires named watch polygons covering shelf faces")
        observer = ShelfObserver(args.shelf_weights, layout, args.device, hand_regions=args.shelf_hand_regions)
    pose = PoseTracker(args.weights, imgsz=args.imgsz, device=args.device)
    if args.continuity:
        pose.enable_continuity()
    items = None
    if args.held_items:
        from rtd.objects import HeldItemDetector
        items = HeldItemDetector(args.object_weights, device=args.device, custom_classes=args.custom_objects)
    scene = Scene.from_json(args.zones, src.size) if args.zones else None
    scanner = None
    if profile is not None:
        if tuple(profile.frame_size) != tuple(src.size):
            print(f"[WARNING] StoreScan profile was learned at {profile.frame_size[0]}x{profile.frame_size[1]} but this "
                  f"source is {src.size[0]}x{src.size[1]}: zone/floor positions in the profile may not line up. "
                  f"Re-learn at this resolution if the camera or framing changed.")
        # a profile carries the zone map it was learned with; --zones only fills in when it has none
        scanner = StoreScanner(profile, scene=scene, frame_size=src.size)
        cov = profile.coverage()
        print(f"[info] StoreScan scanning against {args.storescan_profile}: {cov['hours']}h of normal footage, "
              f"{cov['people']} people, checks active: {', '.join(cov['scored_distributions']) or 'none yet (person-down still works)'}"
              + (f"; still thin: {', '.join(cov['thin_distributions'])}" if cov["thin_distributions"] else ""))
    elif args.storescan_learn:
        scanner = StoreScanner(None, scene=scene, frame_size=src.size)   # learning: only observes, never findings
        print(f"[info] StoreScan learning what normal looks like for this store; profile will be saved to "
              f"{args.storescan_learn} on exit (use ordinary footage, the longer the better)")
    if args.early_check and scorer is not None:
        ap.error("--early-check requires rules-only mode")
    monitor = TheftMonitor(scorer, early_check=args.early_check, fps=src.fps, win=win, threshold=thr, min_consecutive=args.min_consecutive,
                           cooldown_s=args.cooldown, use_rules=use_rules, rule_threshold=args.rule_threshold, flag_features=uses_flags,
                           cue_cfg=CueConfig.from_json(args.cue_config) if args.cue_config else None, scene=scene,
                           scanner=scanner)

    alerts_dir = Path(args.alerts_dir)
    alerts_dir.mkdir(parents=True, exist_ok=True)
    preroll = deque(maxlen=max(1, int(args.preroll * src.fps)))   # (time, raw frame, detections) kept for evidence
    writer, flagged, announced = None, {}, set()
    recent_alerts = deque(maxlen=6)   # headlines for the --twin panel, newest last
    recent_findings = deque(maxlen=6)   # StoreScan findings for the --twin panel, newest last
    storescan = "scanning" if profile is not None else "learning" if args.storescan_learn else "off"
    print(f"Running: mode={'model+rules' if scorer is not None and use_rules else 'model' if scorer is not None else 'rules'}"
          f"  held-items={'on' if items else 'off (item status will be unknown)'}  zones={'on' if scene else 'off'}"
          f"  storescan={storescan}  privacy={args.privacy}  twin={'on' if args.twin else 'off'}  fps={src.fps:.1f}   (Ctrl+C / 'q' to stop)")

    def safe(frame, dets, flagged_ids):
        """A copy of the frame that is safe to save, under the chosen privacy mode (zones drawn on top)."""
        img = apply_privacy(frame, dets, args.privacy, flagged_ids, scene).copy()
        if scene is not None and args.privacy != "skeleton":
            scene.draw(img)
        return img

    trace_file = None
    if args.shelf_trace:
        trace_file = (alerts_dir / f"shelf-trace-{observer.tracker.session}.jsonl").open("x")
    try:
        for k, t, frame in src:
            dets = pose.update(frame)
            if items is not None:
                items.annotate(frame, dets)
            if observer:
                personal = items.personal_boxes if items is not None else ()
                trace = {"sample": k} if trace_file else None
                events = observer.update(t, frame, dets, personal, trace=trace)
                if trace_file:
                    print(json.dumps(trace), file=trace_file)
                if events:
                    product_events.extend(events)
                    with (alerts_dir / "products.jsonl").open("a") as log:
                        for event in events:
                            print(json.dumps(event), file=log)
            alerts, scores = monitor.update(k, t, dets)
            for tid in sorted(monitor.staff_ids - announced):
                announced.add(tid)
                print(f"[info] t={t:.1f}s person #{tid} spent time in a staff area: treated as staff, alerts muted for them")
            for f in monitor.new_findings:   # StoreScan findings that opened this frame (anomalies, not accusations)
                recent_findings.append(f)
                who = f"person #{f.track_id} " if f.track_id is not None else ""
                print(f"\n[STORESCAN] t={t:6.1f}s  {f.priority}  {f.id}  {f.category}/{f.kind}  {who}at {f.area}: {f.text}")
                print("  unusual for this store is not proof of anything; a human should look")
                with open(alerts_dir / "storescan.jsonl", "a") as fh:
                    fh.write(json.dumps({"wall_time": time.strftime("%Y%m%d_%H%M%S"), "video_time_s": round(t, 2),
                                         "camera": args.camera, **f.to_dict(),
                                         "product_observations": [e for e in product_events
                                                 if e["track_id"] == a.track_id and 0 <= t - e["time_s"] <= 8],
                        "status": "needs_human_review"}) + "\n")
                if args.webhook:
                    notify_async(args.webhook, finding_payload(f, args.camera), args.webhook_format)
            for a in alerts:
                flagged[a.track_id] = t
                recent_alerts.append(f"{a.incident_id} {a.priority} #{a.track_id}: {a.headline}")
                stamp = time.strftime("%Y%m%d_%H%M%S")
                base = alerts_dir / f"{'update' if a.is_update else 'alert'}_{a.incident_id}_{stamp}_track{a.track_id}_t{a.time_s:.0f}s"
                tag = "ALERT UPDATE" if a.is_update else "ALERT"
                title = f"{tag} {a.priority} person #{a.track_id} at {a.time_s:.1f}s  [{a.source}]  {a.confidence} confidence: {a.headline}"
                lines = a.explanation + [f"Consider: {n}" for n in a.considerations[:2]]
                snap = safe(frame, dets, {a.track_id})
                x1, y1, x2, y2 = map(int, a.box)
                cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.imwrite(str(base) + ".jpg", caption(snap, title, lines))
                clip = cv2.VideoWriter(str(base) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), src.fps,
                                       (frame.shape[1], frame.shape[0]))
                recent = list(preroll) + [(t, frame, dets)]
                for _, f_, d_ in recent:
                    clip.write(caption(safe(f_, d_, {a.track_id}), title, lines))
                clip.release()
                board = make_storyboard(recent, a, args.privacy, scene)   # item in hand / hand goes in / during / after, cropped on the person
                if board is not None:
                    cv2.imwrite(str(base) + ".storyboard.jpg", board)
                evidence = {"snapshot": f"{base}.jpg", "clip": f"{base}.mp4", "privacy": args.privacy,
                            "storyboard": f"{base}.storyboard.jpg" if board is not None else None}
                with open(alerts_dir / "alerts.jsonl", "a") as fh:
                    fh.write(json.dumps({
                        "wall_time": stamp, "video_time_s": round(a.time_s, 2), "track_id": a.track_id,
                        "source": a.source, "model_score": None if a.score is None else round(a.score, 3),
                        "behaviour_risk": round(a.risk, 3), "confidence": a.confidence, "priority": a.priority,
                        "incident_id": a.incident_id, "related": a.related, "where": a.where, "summary": a.summary,
                        "visibility": round(a.visibility, 2), "headline": a.headline,
                        "behaviours": [c.to_dict() for c in a.cues], "consider": a.considerations,
                        "box": [round(v) for v in a.box], "is_update": a.is_update, "evidence": evidence,
                        "product_observations": [e for e in product_events
                                                 if e["track_id"] == a.track_id and 0 <= t - e["time_s"] <= 8],
                        "status": "needs_human_review"}) + "\n")
                print(f"\n[{'ALERT UPDATE' if a.is_update else 'ALERT'}] t={a.time_s:6.1f}s  track #{a.track_id}  source={a.source}  "
                      f"{a.priority}  {a.incident_id}  confidence={a.confidence}  risk={a.risk:.2f}" + (f"  model={a.score:.2f}" if a.score is not None else ""))
                if a.where or a.related:
                    print(f"  where: {', '.join(a.where) or 'n/a'}" + (f"   also involved: {', '.join('#' + str(r) for r in a.related)}" if a.related else ""))
                print(f"  WHY: {a.headline}")
                for line in a.explanation:
                    print(f"    {line}")
                for note in a.considerations:
                    print(f"  consider: {note}")
                print(f"  saved: {base}.mp4 / .jpg / .storyboard.jpg   (needs human review; privacy={args.privacy})")
                if args.webhook:
                    notify_async(args.webhook, alert_payload(a, evidence, args.camera), args.webhook_format)

            preroll.append((t, frame.copy(), dets))
            if args.show or args.save_video:
                now_flagged = {tid for tid, ft in flagged.items() if t - ft < 3.0}
                vis = safe(frame, dets, now_flagged)
                for d in dets:
                    draw(vis, d, scores.get(d.track_id), thr, d.track_id in now_flagged, monitor.current_cues.get(d.track_id, []))
                if args.twin:   # top-down panel on the right; the writer below sizes itself from the widened frame
                    panel_w = max(300, min(420, vis.shape[1] // 2))
                    panel = render_twin((frame.shape[1], frame.shape[0]),
                                        [{"track_id": d.track_id, "box": d.box, "risk": scores.get(d.track_id),
                                          "alerted": d.track_id in now_flagged} for d in dets],
                                        zones=scene, findings=list(recent_findings), alerts=list(recent_alerts),
                                        panel_size=(panel_w, vis.shape[0]), time_s=t)
                    vis = append_panel(vis, panel)
                if args.save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), src.fps,
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if args.show:
                    cv2.imshow("retail theft detector", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if trace_file:
            trace_file.close()
        if scanner is not None and scanner.learning:   # also on Ctrl+C: a partial baseline still beats none
            try:
                learned = scanner.build_profile()
                out = Path(args.storescan_learn)
                out.parent.mkdir(parents=True, exist_ok=True)
                learned.save(out)
                cov = learned.coverage()
                print(f"[info] StoreScan profile saved to {out}: {cov['hours']}h of footage, {cov['people']} people, "
                      f"checks active: {', '.join(cov['scored_distributions']) or 'none yet'}"
                      + (f"; still thin (learn longer): {', '.join(cov['thin_distributions'])}" if cov["thin_distributions"] else "")
                      + f". Scan with: --storescan-profile {out}")
            except Exception as e:   # never let profile-saving mask why the loop actually ended
                print(f"[WARNING] could not save the learned StoreScan profile to {args.storescan_learn}: {e}")
        elif scanner is not None:
            print(f"[info] StoreScan findings this run: {scanner.summary() or 'none'} "
                  f"(logged to {alerts_dir / 'storescan.jsonl'})" if scanner.history else
                  "[info] StoreScan findings this run: none")
        if observer:
            stats_file = alerts_dir / f"products-{observer.tracker.session}.json"
            stats_file.write_text(json.dumps(observer.stats, indent=2))
            print(f"Product observations (review only) {observer.stats}")
        if writer:
            writer.release()
        if args.show:  # headless OpenCV builds (servers, Docker) have no windows: never touch them unless asked
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()
