"""Paired analysis of full-frame and hand-region traces of the same video."""
import argparse
import json

from shelf_audit import summarize


def measures(frames):
    result = summarize(frames)
    reached = []
    for frame in frames:
        # The tracker exits before the distance check in the first two cases.
        reached.append(sum(box["result"] not in {"already_reported", "personal_veto",
                                                "no_usable_wrist", "too_far"}
                           for box in frame["proposals"]))
    result["updates_passing_distance"] = sum(reached)
    result["samples_passing_distance"] = sum(count > 0 for count in reached)
    return result


def compare(full, crops, start, end):
    if start > end:
        raise ValueError("start must precede end")
    for a, b in zip(full, crops, strict=True):
        if "views" in a or "views" not in b:
            raise ValueError("supply the full-frame trace first and region trace second")
        if any(a[key] != b[key] for key in ("time_s", "sample", "people", "wrists")):
            raise ValueError("inconsistent sampling or pose counts")
    report = {"inclusive_seconds": [start, end]}
    for name, rows in (("full_frame", full), ("hand_regions", crops)):
        interval = [f for f in rows if start <= f["time_s"] <= end]
        report[name] = {"full_clip": measures(rows), "interval": measures(interval)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full")
    parser.add_argument("regions")
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    args = parser.parse_args()
    with open(args.full) as a, open(args.regions) as b:
        print(json.dumps(compare(list(map(json.loads, a)), list(map(json.loads, b)),
                                 args.start, args.end), indent=2))
