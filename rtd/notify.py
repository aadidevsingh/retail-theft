"""
Tell staff when an alert fires: POST the alert to a webhook (any HTTP endpoint, or a Slack incoming webhook).
Sending never blocks the video loop and never raises: a dead endpoint must not stop the cameras being watched.
The message names the behaviours and the innocent explanations; it deliberately contains NO face or identity data.
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request


def alert_payload(a, evidence: dict | None = None, camera: str = "") -> dict:
    return {
        "event": "alert_update" if a.is_update else "behaviour_alert",
        "camera": camera, "video_time_s": round(a.time_s, 2), "track_id": a.track_id,
        "source": a.source, "priority": a.priority, "incident_id": a.incident_id, "confidence": a.confidence,
        "risk": round(a.risk, 3), "related": a.related, "where": a.where, "summary": a.summary,
        "headline": a.headline, "behaviours": [c.to_dict() for c in a.cues],
        "consider": a.considerations, "evidence": evidence or {}, "status": "needs_human_review",
    }


def finding_payload(f, camera: str = "") -> dict:
    """A StoreScan finding (an anomaly, not necessarily a theft) as a notification. Safety findings are P1."""
    return {"event": "store_anomaly", "camera": camera, "kind": f.kind, "category": f.category, "priority": f.priority,
            "scan_id": f.id, "area": f.area, "track_id": f.track_id, "score": round(f.score, 2), "headline": f.text,
            "evidence": f.evidence, "status": "needs_human_review"}


def slack_payload(p: dict) -> dict:
    if p.get("event") == "store_anomaly":
        icon = {"safety": ":sos:", "security": ":mag:", "operations": ":busts_in_silhouette:"}.get(p["category"], ":mag:")
        return {"text": f"{icon} *{p['priority']} store scan: {p['kind'].replace('_', ' ')}* at {p['area']}\n{p['headline']}\n_Unusual for this store; not proof of anything._"}
    icon = {"P1": ":rotating_light:", "P2": ":warning:", "P3": ":information_source:"}.get(p.get("priority"), ":warning:")
    lines = [f"{icon} *{p.get('priority', '')}* {p['headline']}", f"camera `{p['camera'] or 'n/a'}` | person #{p['track_id']} at {p['video_time_s']}s | "
             f"confidence *{p['confidence']}* | {p.get('incident_id', '')}"
             + (f" | at {', '.join(p['where'])}" if p.get("where") else "")]
    lines += [f"- {c['text']}" for c in p["behaviours"][:5]]
    if p["consider"]:
        lines += ["_Before acting, consider:_"] + [f"- {t}" for t in p["consider"][:3]]
    lines.append("_Needs human review. This is not proof of anything._")
    return {"text": "\n".join(lines)}


def send_webhook(url: str, payload: dict, timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception as e:  # never let a notification problem stop the monitoring
        print(f"[notify] webhook failed: {e}", file=sys.stderr)
        return False


def notify_async(url: str, payload: dict, fmt: str = "generic", timeout: float = 3.0) -> threading.Thread:
    body = slack_payload(payload) if fmt == "slack" else payload
    t = threading.Thread(target=send_webhook, args=(url, body, timeout), daemon=True)
    t.start()
    return t
