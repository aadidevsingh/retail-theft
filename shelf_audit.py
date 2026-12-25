"""Aggregate a single --shelf-trace run. No frames, coordinates or IDs in output."""
import argparse
from collections import Counter
import json


def summarize(frames, start=None, end=None):
    results, interrupted = Counter(), Counter()
    samples = inference = usable = invalid = linked = on_shelf = expired = 0
    ids, contacts, active = set(), set(), set()
    views = None
    previous = -1
    for frame in frames:
        if frame["sample"] <= previous:
            raise ValueError("expected one run in increasing sample order")
        previous = frame["sample"]
        if start is not None and frame["time_s"] < start:
            continue
        if end is not None and frame["time_s"] > end:
            continue
        samples += 1
        inference += bool(frame.get("views", frame["people"]))
        if "views" in frame:
            views = (views or 0) + frame["views"]
        usable += bool(frame["wrists"])
        invalid += frame["invalid"]
        expired += len(frame["expired"])
        for identity in frame["expired"]:
            if identity in active:
                interrupted["expired"] += 1
                active.remove(identity)
        for row in frame["proposals"]:
            result, identity = row["result"], row["id"]
            results[result] += 1
            ids.add(identity)
            linked += row["linked"]
            on_shelf += row["on_shelf"]
            if identity in active and result not in ("need_second_sample", "still_on_shelf",
                                                      "too_early", "short_motion", "motion_mismatch"):
                active.remove(identity)
                if result != "shelf_departure":
                    interrupted[result] += 1
            if result == "contact_on_shelf":
                contacts.add(identity)
                active.add(identity)
    if not samples:
        raise ValueError("no samples in selected interval")
    return dict(**({"crops": views} if views is not None else {}), samples=samples, inference_frames=inference, frames_with_usable_wrist=usable,
                boxes=sum(results.values()) + invalid, invalid=invalid, on_shelf=on_shelf,
                linked_updates=linked, distinct_track_ids=len(ids), expired_tracks=expired,
                tracks_starting_shelf_contact=len(contacts), outcomes=dict(results),
                interrupted_shelf_contacts=dict(interrupted), pending_shelf_contacts=len(active))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    with open(args.trace, encoding="utf-8") as stream:
        print(json.dumps(summarize(map(json.loads, stream), args.start, args.end), indent=2))
