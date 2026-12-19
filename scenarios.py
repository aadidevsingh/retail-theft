"""
Scenario matrix: what does the system do in each situation? Thefts it should catch, harmless look-alikes it
should leave alone, and documented limitations.

  python scenarios.py list
  python scenarios.py run              # all scenarios, prints the matrix (exit code 1 if behaviour drifted)
  python scenarios.py run walkout paid_at_till
  python scenarios.py render walkout --out walkout.mp4
  python scenarios.py gallery --out gallery.mp4      # a video tour of the scenarios (about 6 minutes)
"""
import argparse
import sys

from rtd.scenarios import BY_NAME, SCENARIOS, run_scenario


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "render", "gallery"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    chosen = [BY_NAME[n] for n in args.names] if args.names else SCENARIOS

    if args.cmd == "list":
        for s in SCENARIOS:
            print(f"{s.name:22s} {s.expect:17s} {s.title}")
        return
    if args.cmd == "run":
        bad = 0
        print(f"{'scenario':22s} {'expected':17s} {'verdict':11s} what happened")
        print("-" * 118)
        for s in chosen:
            r = run_scenario(s)
            bad += r.verdict == "FAIL"
            print(f"{s.name:22s} {s.expect:17s} {r.verdict:11s} {r.detail[:78]}")
            if s.note:
                print(f"{'':22s} {'':17s} {'':11s} note: {s.note}")
        print(f"\n{len(chosen) - bad}/{len(chosen)} behave as documented" + ("" if not bad else f"  ({bad} FAILED)"))
        sys.exit(1 if bad else 0)
    from rtd.render import render_gallery, render_scenario
    if args.cmd == "render":
        render_scenario(chosen[0], args.out or f"{chosen[0].name}.mp4")
    else:
        render_gallery(chosen if args.names else [BY_NAME[n] for n in GALLERY], args.out or "gallery.mp4")


GALLERY = ["pocket_theft", "bag_theft", "walkout", "conceal_then_exit", "busy_store_theft", "busy_store_odd_one",
           "handoff_accomplice", "phone_from_pocket", "carrying_own_bag", "busy_store_queue", "staff_restocking", "lim_item_in_fist"]

if __name__ == "__main__":
    main()
