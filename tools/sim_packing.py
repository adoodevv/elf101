"""Run the whole packing loop on a laptop: simulated arm, a random tray, the real
ledger, planner, IK and motion gate. Useful to check config/recipe.json changes and
to see the log the real run will produce.

    python tools/sim_packing.py              # 3 hampers from config/recipe.json
    python tools/sim_packing.py --miss 0.2   # 20% of grasps come up empty
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from elf_core import config as C  # noqa: E402
from elf_core.arm import ElfArm  # noqa: E402
from elf_core.ledger import Ledger  # noqa: E402
from elf_core.packer import Detection, Packer  # noqa: E402
from elf_core.sim import SimBackend  # noqa: E402
from elf_core.table import TableModel  # noqa: E402

# Placeholder poses and camera model until the real ones are taught/calibrated.
POSES = {"rest": {"shoulder_pan": 0, "shoulder_lift": -95, "elbow_flex": 90, "wrist_flex": 60,
                  "wrist_roll": 0, "gripper": 5},
         **{f"hamper_{i}": {"shoulder_pan": 70 - 70 * i, "shoulder_lift": -30, "elbow_flex": 40,
                            "wrist_flex": 70, "wrist_roll": 0, "gripper": 5} for i in range(3)}}
H = [[0, 0.00025, 0.14], [-0.000375, 0, 0.12], [0, 0, 1]]     # 640x480 image -> 12 x 24 cm tray
TRAY = [(0.14, 0.12), (0.26, 0.12), (0.26, -0.12), (0.14, -0.12)]
SIZE = {"sweet": (30, 22), "biscuit": (60, 36), "toy": (48, 30)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--miss", type=float, default=0.0, help="chance a grasp comes up empty")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cfg = C.load()

    sim = SimBackend(POSES["rest"])
    arm_cfg = C.arm_config(cfg)
    arm_cfg.poses = {**POSES, **arm_cfg.poses}
    clock = [0.0]
    arm = ElfArm(sim, arm_cfg, C.kinematics(cfg), clock=lambda: clock[0],
                 sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    led = Ledger.from_config(C.repo_path(cfg["files"]["recipe"]))
    table_path = C.repo_path(cfg["files"]["table"])
    table = TableModel.load(table_path) if os.path.exists(table_path) else TableModel(H, 0.0, TRAY)
    packer = Packer(led, arm, table, C.packer_config(cfg), log=lambda m: None, clock=lambda: clock[0])

    # pour a tray with one spare of each item
    tray = []
    for label, n in led.recipe.items():
        for _ in range(n * led.hampers + 1):
            w, h = SIZE.get(label, (40, 30))
            if rng.random() < 0.5:
                w, h = h, w
            tray.append(Detection(label, rng.uniform(0.7, 0.98), rng.uniform(20, 620 - w),
                                  rng.uniform(20, 460 - h), w, h))

    while True:
        sim.object_width_pct = None if rng.random() < a.miss else 30.0
        r = packer.step(tray)
        print(f"[{clock[0]:6.1f}s] {r['message']}")
        if r["action"] in ("done", "idle"):
            break
        if r["action"] == "packed":
            xyz = packer.history[-1]["xyz"]
            tray = [d for d in tray if [round(v, 4) for v in table.to_table(*d.center)] != xyz[:2]]
    picks = [h for h in packer.history if h["result"] == "packed"]
    print(f"\n{len(picks)} items packed in {clock[0]:.0f} s of simulated arm time "
          f"({60 * len(picks) / max(clock[0], 1e-9):.1f} items/min; target >= 3)")


if __name__ == "__main__":
    main()
