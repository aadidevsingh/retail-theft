"""Render benchmark.py output as standalone, script-free HTML."""
import argparse
from html import escape
import json
from pathlib import Path

STYLE = """
*{box-sizing:border-box}body{background:#f5f4ef;color:#172f35;font:16px/1.52 system-ui;margin:0}
main{max-width:1020px;margin:auto;padding:42px 5%}h1{font-size:clamp(34px,5vw,58px);line-height:1.05;letter-spacing:-.045em;margin:.3em 0}
h2{margin:30px 0 6px;font-size:22px}small,footer{color:#50666a}header{border-top:5px solid #167266;padding-top:18px}
b{font-variant-numeric:tabular-nums}header b{font-size:12px;letter-spacing:.13em;color:#126556}
p{max-width:74ch}details{background:white;border:1px solid #d5dcd8;margin:12px 0;border-radius:10px;padding:18px}
summary{font-weight:650;cursor:pointer;color:#145e54}.metrics{display:flex;gap:22px;flex-wrap:wrap;margin:18px 0}
.metrics b{display:block;font-size:26px;letter-spacing:-.03em}.metrics span{font-size:13px}
.row{display:grid;grid-template-columns:155px 1fr 90px;align-items:center;gap:14px;padding:9px 0;border-top:1px solid #eee;font-size:13px}
.line{background:#edf0ef;height:14px;position:relative;border-radius:2px}.event,.hit,.miss{position:absolute}
.event{height:100%;background:#86c1b6}.hit,.miss{top:-4px;height:22px;width:3px;background:#13443d}.miss{background:#be4a28}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;text-align:left;border-bottom:1px solid #d5dcd8}th{color:#126556}footer{margin-top:22px;font-size:14px}a{color:#14655d}
@media(max-width:600px){.row{grid-template-columns:1fr auto}.line{grid-column:1/-1;grid-row:2}.metrics{gap:14px}}
@media print{details:not([open]){display:none}}
"""


def timeline(clip):
    seconds = clip["seconds"]
    marks = []
    matched = {j for _, j in clip["matched_indices"]}
    for start, end, _ in clip["event_windows_s"]:
        marks.append(f'<i class="event" title="Label {start:.1f}–{end:.1f}s" '
                     f'style="left:{100*start/seconds}%;width:{100*(end-start)/seconds}%"></i>')
    for j, t in enumerate(clip["alert_times_s"]):
        kind = "hit" if j in matched else "miss"
        marks.append(f'<i class="{kind}" title="Alert at {t:.1f}s" style="left:{100*t/seconds}%"></i>')
    name = escape(clip["video"].replace("_x264", "").replace("Normal_Videos_", "Normal "))
    coverage = clip["tracked_frames"] / clip["sampled_frames"]
    return (f'<div class="row"><div>{name}<br><small>{seconds:.1f}s · {coverage:.0%} tracked</small></div>'
            f'<div class="line">{"".join(marks)}</div><span>{len(matched)}/{len(clip["event_windows_s"])} labels'
            f'<br>{len(clip["alert_times_s"])} alerts</span></div>')


def panel(run, default):
    m = run["metrics"]
    metrics = [(f'{m["caught"]}/{m["incidents"]}', "Within ±3 s tolerance"),
               (run["exact_window_matches"], "Inside label windows"),
               (m["main_alerts"], "Primary alerts"), (m["false_alerts"], "Unmatched alerts"),
               (m["false_alerts_normal_footage"], "On normal clips")]
    numbers = "".join(f"<span><b>{v}</b>{k}</span>" for v, k in metrics)
    rows = "".join(timeline(c) for c in run["clips"])
    label = escape(run.get("variant", "Default" if default else "Exploratory"))
    return (f'<details {"open" if default else ""}><summary>Rule threshold {run["threshold"]:.2f}'
            f' · {label}</summary><div class="metrics">{numbers}</div>'
            f'{rows}</details>')


def render(runs):
    m = runs[0]["metrics"]
    compare = any("variant" in run for run in runs)
    heading = "Compare detection modes" if compare else "Compare thresholds"
    note = "Optional COCO item evidence at 640 px. No zones." if compare else "No item detector or zones."
    overview = ""
    if compare:
        overview = '<div style="overflow:auto"><table><tr><th>Mode</th><th>Tracked frames</th><th>Eligible events</th><th>Exact</th><th>Matches ±3 s</th><th>Unmatched</th></tr>'
        for run in runs:
            clips = run["clips"]
            frames = sum(c["tracked_frames"] for c in clips)
            sampled = sum(c["sampled_frames"] for c in clips)
            eligible = sum(n > 0 for c in clips for n in c["eligible_checks"])
            stats = run["metrics"]
            overview += (f'<tr><td>{escape(run["variant"])}</td><td>{frames}/{sampled}</td>'
                         f'<td>{eligible}/{stats["incidents"]}</td><td>{run["exact_window_matches"]}</td><td>{stats["caught"]}</td>'
                         f'<td>{stats["false_alerts"]}</td></tr>')
        overview += ('</table></div><p>Eligible events had at least one track with enough history for a '
                     'rule check during the label. More tracked frames can include incorrect associations.</p>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Retail CCTV pilot</title>
<style>{STYLE}</style><main><header><b>RETAIL ANALYTICS &nbsp; / &nbsp; UCF-CRIME PILOT</b>
<h1>Which events reached a reviewer?</h1>
<p>{m['videos']} CCTV clips · {m['footage_hours']*60:.1f} minutes · {m['incidents']} labelled events
· {m['normal_footage_hours']*60:.1f} minutes of normal footage</p></header>
<p>Each label can match one primary alert. Timing alone cannot identify the person involved.
The small normal sample cannot establish a reliable store-wide alert rate.</p>
<h2>{heading}</h2>{overview}
<p>Expand a run to inspect each clip from start to finish. Teal bands show labelled intervals.
Dark lines mark matched alerts and orange lines mark unmatched alerts.
Tracked means the share of frames with any tracked person.</p>
{''.join(panel(run, i == 0) for i, run in enumerate(runs))}
<footer>YOLOv8n-pose · ByteTrack · 10 fps · 416 px · rules only · {note}
Updates excluded. An unmatched alert may reflect unlabelled behaviour.
Two clips informed earlier development. Use these results for diagnosis only.</footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, help="reference threshold sweep for a mode comparison")
    parser.add_argument("--early", type=Path, help="first eligible check results")
    args = parser.parse_args()
    runs = json.loads(args.results.read_text())
    if args.early:
        runs = json.loads(args.early.read_text()) + runs
    if args.baseline:
        base = json.loads(args.baseline.read_text())[0]
        for run in runs:
            for field in ("video", "sampled_frames", "event_windows_s"):
                if [c[field] for c in base["clips"]] != [c[field] for c in run["clips"]]:
                    parser.error("Baseline clips, sample counts or annotations differ")
        runs.insert(0, dict(variant="Original pose baseline", **base))
    args.output.write_text(render(runs), encoding="utf-8")
