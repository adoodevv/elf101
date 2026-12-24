"""Turns run logs into the results tables for docs/BENCHMARKS.md. Needs nothing but Python.

    python3 tools/report.py                      # the newest run
    python3 tools/report.py logs/run-A.jsonl logs/run-B.jsonl

Every pick attempt counts, so an item that is missed once and then packed is one miss and one
success. Hand timing comes from the hand detections' camera time stamps.
"""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
files = sys.argv[1:] or sorted(f for f in glob.glob(os.path.join(ROOT, "logs", "run-*.jsonl")) if os.path.getsize(f))[-1:]
if not files:
    sys.exit("No run logs in logs/.")

picks, held, seen_after, run_s = [], [], [], 0.0
for f in files:
    mine, last_hand = [], None
    for line in open(f):
        try:
            e = json.loads(line)
        except ValueError:
            continue                                   # last line cut off by a power-down
        if e.get("event") == "cycle" and e.get("pick"):
            mine.append(e["pick"])
        elif e.get("event") == "hand_in":
            last_hand = e["t"]
            if e.get("wall") and e.get("image_stamp"):
                seen_after.append(1000 * (e["wall"] - e["image_stamp"]))
        elif e.get("event") == "arm_paused" and last_hand is not None and not e.get("estop"):
            if e.get("ms_after_hand_msg") is not None and 0 <= e["t"] - last_hand < 1:
                held.append(e["ms_after_hand_msg"])
    picks += mine
    if mine:
        run_s += mine[-1]["t"] + mine[-1]["seconds"] - mine[0]["t"]

print("Runs:", ", ".join(os.path.basename(f) for f in files), "\n")
by = defaultdict(list)
for p in picks:
    by[p["label"]].append(p)
print("| Item | Attempts | Packed | Success | Missed | Dropped | Other | Pick to drop |")
print("|---|---|---|---|---|---|---|---|")
for label, ps in [*sorted(by.items()), ("**All**", picks)]:
    n = {k: sum(p["result"] == k for p in ps) for k in ("packed", "missed", "dropped")}
    ok = [p["seconds"] for p in ps if p["result"] == "packed"]
    if ps:
        print(f"| {label} | {len(ps)} | {n['packed']} | {100 * n['packed'] / len(ps):.0f} % | {n['missed']} | {n['dropped']} "
              f"| {len(ps) - sum(n.values())} | {st.mean(ok):.1f} s |" if ok else f"| {label} | {len(ps)} | 0 | 0 % | | | | |")
if run_s:
    print(f"\nTotal: {int(run_s // 60)} min {run_s % 60:.0f} s, {60 * sum(p['result'] == 'packed' for p in picks) / run_s:.1f} items per minute, "
          f"{run_s / max(1, len(picks)):.1f} s per attempt.")
if held:
    print(f"\nHand pause, {len(held)} stops while moving: arm held {st.median(held):.0f} ms (median), {max(held):.0f} ms (worst) after "
          "the detection reached it.")
if seen_after:
    print(f"Camera to detection message: {st.median(seen_after):.0f} ms (median), {max(seen_after):.0f} ms (worst), {len(seen_after)} detections.")
