"""
One review page for everything the system flagged: incidents sorted by priority, each with its storyboard, the
timeline of behaviours, how the story developed (alert -> update -> escalation), what to rule out, and the evidence files.

Built from alerts/alerts.jsonl (written by detect.py). Pure HTML + inline CSS, no scripts, so it opens anywhere and
can be mailed as a folder. Every value from the log is HTML-escaped.

If reviewers have recorded outcomes (review.py -> alerts/feedback.jsonl), each incident also shows the
latest one (confirmed / innocent / unsure) and the page summarises them, so the next reviewer can see
what was already settled and how precise the alerts have been.
"""
from __future__ import annotations

import html
import json
import os
import urllib.parse
from pathlib import Path

from .feedback import latest_outcomes, load_outcomes

ORDER = {"P1": 0, "P2": 1, "P3": 2}
BADGE = {"P1": "#d32f2f", "P2": "#f57c00", "P3": "#c9a400"}
CONF = {"high": "#2e7d32", "medium": "#ef6c00", "low": "#757575"}
OUTCOME = {"confirmed": "#d32f2f", "innocent": "#2e7d32", "unsure": "#757575"}
E = lambda v: html.escape("" if v is None else str(v), quote=True)


def load_rows(path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def group_incidents(rows: list[dict], outcomes: dict | None = None) -> list[dict]:
    """One incident per story: alert, updates and escalations that share an incident_id (older logs: per person).

    outcomes: optional {incident_id: feedback row or outcome string} from rtd.feedback; the latest
    reviewer judgement is attached to its incident as outcome / outcome_note / reviewer.
    """
    outcomes = outcomes or {}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        key = r.get("incident_id") or f"person-{r.get('track_id')}"
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in groups.items():
        rs.sort(key=lambda r: r.get("video_time_s", 0))
        last = rs[-1]
        beh: dict[tuple, dict] = {}
        for r in rs:
            for b in r.get("behaviours", []):
                beh[(b["kind"], b["t_start"])] = b
        consider: list[str] = []
        for r in rs:
            for n in r.get("consider", []):
                if n not in consider:
                    consider.append(n)
        fb = outcomes.get(key) or {}
        if isinstance(fb, str):
            fb = {"outcome": fb}
        out.append({
            "id": key, "track_id": last.get("track_id"), "rows": rs,
            "outcome": fb.get("outcome"), "outcome_note": fb.get("note", ""), "reviewer": fb.get("reviewer", ""),
            "priority": min((r.get("priority") or "P3" for r in rs), key=lambda p: ORDER.get(p, 3)),
            "confidence": last.get("confidence") or "low", "headline": last.get("headline", ""),
            "summary": last.get("summary") or last.get("headline", ""), "related": sorted({x for r in rs for x in r.get("related", [])}),
            "where": last.get("where", []), "behaviours": sorted(beh.values(), key=lambda b: b["t_start"]),
            "consider": consider[:6], "first": rs[0].get("video_time_s", 0), "last": last.get("video_time_s", 0),
            "storyboard": next((r["evidence"]["storyboard"] for r in reversed(rs) if r.get("evidence", {}).get("storyboard")), None),
            "evidence": [(r.get("evidence", {}), r) for r in rs],
        })
    out.sort(key=lambda i: (ORDER.get(i["priority"], 3), i["first"]))
    return out


def _link(path, base):
    """A URL for an evidence file, relative to the report so the folder can be moved or mailed."""
    p = str(path)
    if os.path.exists(p) or os.path.isabs(p):
        p = os.path.relpath(p, base)
    elif (Path(base) / Path(p).name).exists():      # report built from a different working directory
        p = Path(p).name
    return urllib.parse.quote(p.replace(os.sep, "/"))


def _card(i: dict, base: Path) -> str:
    pc, cc = BADGE.get(i["priority"], "#777"), CONF.get(i["confidence"], "#777")
    board = ""
    if i["storyboard"]:
        board = f'<a href="{_link(i["storyboard"], base)}"><img class="board" src="{_link(i["storyboard"], base)}" alt="storyboard of key moments"></a>'
    beh = "".join(
        f'<tr><td class="t">{b["t_start"]:.1f}-{b["t_end"]:.1f}s</td><td>{E(b["text"])}</td>'
        f'<td><div class="bar"><i style="width:{int(100 * b["severity"])}%"></i></div></td></tr>'
        for b in i["behaviours"] if b["severity"] >= 0.3 or b["kind"].startswith("item_"))
    steps = "".join(
        f'<li><b>{r.get("video_time_s", 0):.1f}s</b> {E(r.get("source"))}: {E(r.get("priority"))}, {E(r.get("confidence"))} confidence'
        f'{" (update)" if r.get("is_update") else ""}</li>' for r in i["rows"])
    notes = "".join(f"<li>{E(n)}</li>" for n in i["consider"])
    files = []
    for ev, r in i["evidence"]:
        for k in ("clip", "snapshot", "storyboard"):
            if ev.get(k):
                files.append(f'<a href="{_link(ev[k], base)}">{k} ({r.get("video_time_s", 0):.0f}s)</a>')
    rel = f' &middot; also involved: {", ".join("#" + E(x) for x in i["related"])}' if i["related"] else ""
    where = f' &middot; at {E(", ".join(i["where"]))}' if i["where"] else ""
    outcome = ""
    if i.get("outcome"):
        who = f' by {E(i["reviewer"])}' if i.get("reviewer") else ""
        note = f': {E(i["outcome_note"])}' if i.get("outcome_note") else ""
        outcome = (f'<span class="chip" style="background:{OUTCOME.get(i["outcome"], "#777")}">'
                   f'reviewer: {E(i["outcome"])}{who}{note}</span>')
    observations = {}
    for row in i["rows"]:
        for e in row.get("product_observations", []):
            observations[e["product_id"], e["kind"]] = e
    products = ""
    if observations:
        products = "<h3>Product observations · review only</h3><ul>"
        for e in observations.values():
            action = "moved from shelf" if e["kind"] == "shelf_departure" else "appeared near waist"
            products += (f'<li>{E(e["time_s"])}s · {E(e["shelf"])} · {E(e["side"])} wrist · '
                         f'product {E(e["product_id"].split("-")[-1])} {action}</li>')
        products += "</ul><p>Check the clip for personal belongings or a tracking error.</p>"
    return f"""<section class="card" id="{E(i['id'])}">
<header><span class="badge" style="background:{pc}">{E(i['priority'])}</span>
<span class="chip" style="background:{cc}">{E(i['confidence'])} confidence</span>{outcome}
<span class="muted">{E(i['id'])} &middot; person #{E(i['track_id'])} &middot; {i['first']:.1f}s to {i['last']:.1f}s{where}{rel}</span></header>
<h2>{E(i['headline'])}</h2>
{board}
{products}
<div class="cols"><div><h3>What the system saw</h3><table>{beh or '<tr><td class="muted">no named behaviour: the model flagged a pattern it cannot name</td></tr>'}</table>
<h3>How it developed</h3><ul>{steps}</ul></div>
<div><h3>Consider before acting</h3><ul>{notes}</ul><h3>Evidence</h3><p>{' &middot; '.join(files) or '<span class="muted">none saved</span>'}</p></div></div>
<footer>{'Reviewed by a human (outcome above).' if i.get('outcome') else 'Needs human review.'} This is a prompt to look, not proof that anything happened.</footer></section>"""


CSS = """body{font:15px/1.45 system-ui,sans-serif;background:#16181b;color:#e6e6e6;margin:0;padding:24px;max-width:1100px;margin:auto}
h1{font-size:22px}h2{font-size:18px;margin:10px 0}h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:#9aa;margin:14px 0 6px}
.card{background:#202327;border:1px solid #33373d;border-radius:10px;padding:16px 18px;margin:18px 0}
.badge,.chip{color:#fff;border-radius:5px;padding:2px 9px;font-weight:600;margin-right:6px}.muted{color:#9aa}
.board{max-width:100%;border-radius:6px;border:1px solid #444;margin:6px 0}table{border-collapse:collapse;width:100%}
td{padding:3px 8px 3px 0;vertical-align:top}.t{white-space:nowrap;color:#8ab}.bar{background:#333;height:7px;width:90px;border-radius:4px}
.bar i{display:block;height:7px;border-radius:4px;background:#e57373}.cols{display:grid;grid-template-columns:1.3fr 1fr;gap:24px}
a{color:#7fb7ff}footer{color:#889;font-size:12px;margin-top:10px}ul{margin:4px 0 4px 18px;padding:0}
.idx a{display:inline-block;margin:2px 8px 2px 0}@media(max-width:800px){.cols{grid-template-columns:1fr}}"""


def build_html(incidents: list[dict], base: Path, title: str = "Alert review") -> str:
    counts = {p: sum(i["priority"] == p for i in incidents) for p in ("P1", "P2", "P3")}
    seen = {o: sum(i.get("outcome") == o for i in incidents) for o in OUTCOME}
    reviewed = (f' Reviewer outcomes: {seen["confirmed"]} confirmed, {seen["innocent"]} innocent, {seen["unsure"]} unsure, '
                f'{len(incidents) - sum(seen.values())} not reviewed yet.') if sum(seen.values()) else ""
    index = "".join(f'<a href="#{E(i["id"])}"><span class="badge" style="background:{BADGE.get(i["priority"], "#777")}">'
                    f'{E(i["priority"])}</span>{E(i["id"])}</a>' for i in incidents)
    body = "".join(_card(i, base) for i in incidents) or '<p class="muted">No alerts.</p>'
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{E(title)}</title><style>{CSS}</style></head><body><h1>{E(title)}</h1>"
            f'<p class="muted">{len(incidents)} incident(s): {counts["P1"]} urgent (P1), {counts["P2"]} to review (P2), {counts["P3"]} for information (P3). '
            f"Most urgent first.{reviewed}</p><div class=\"idx\">{index}</div>{body}</body></html>")


def write_report(alerts_dir, out=None, title="Alert review", feedback=None) -> Path:
    """feedback: reviewer-outcomes JSONL (default <alerts_dir>/feedback.jsonl if it exists; missing = none recorded)."""
    alerts_dir = Path(alerts_dir)
    out = Path(out) if out else alerts_dir / "report.html"
    rows = load_rows(alerts_dir / "alerts.jsonl")
    outcomes = latest_outcomes(load_outcomes(feedback or alerts_dir / "feedback.jsonl"))
    out.write_text(build_html(group_incidents(rows, outcomes), out.parent, title))
    return out
