"""Check the SO-101 and teach Elf-101's poses. Runs on the laptop or the RDK X5.

    python tools/arm_check.py              # port and id from config/elf.json
    python tools/arm_check.py --port /dev/ttyACM0 --id my_follower

Connects with LeRobot's SO101Follower using your existing calibration, then takes
commands. Torque starts OFF, so you can move the arm by hand.

  p                 print joints, gripper %, and where the tool point is (metres)
  free / hold       torque off / on
  save NAME         store the current joint angles as pose NAME in config/elf.json
                    (rest, hamper_0, hamper_1, hamper_2)
  go NAME           move to a saved pose (slowly)
  grip PCT          open/close the gripper to PCT (0-100)
  reach X Y Z [YAW] move the tool point to (X, Y, Z) metres pointing down; asks first
  pick X Y Z [YAW] [hN]
                    the packer's real pick at (X, Y, Z), with the sag correction; with
                    hN (h0, h1, h2) it then drops the item in that hamper and goes to rest.
                    Z is the tool point height at the grasp: find it by touching the
                    table with the fingertips and reading z with p, then add ~half the
                    item's height. Asks first.
  q                 quit (asks whether to release torque)

There is no hand guard here: keep clear of the arm when it moves.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from elf_core import config as C  # noqa: E402
from elf_core.arm import MOTORS, ElfArm, UnreachableError  # noqa: E402
from elf_core.kinematics import JOINTS  # noqa: E402
from elf_hw.so101 import LeRobotBackend  # noqa: E402

SLOW = 20.0


def show(arm, kin):
    q = arm.read()
    t = kin.fk([q[j] for j in JOINTS])
    tilt = np.degrees(np.arccos(np.clip(-t[2, 2], -1, 1)))
    print("  " + "  ".join(f"{m}={q[m]:7.1f}" for m in MOTORS))
    print(f"  tool point x={t[0, 3]:.3f} y={t[1, 3]:.3f} z={t[2, 3]:.3f} m, "
          f"{tilt:.0f} deg from pointing down")


def main():
    cfg = C.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=cfg["arm"]["port"])
    ap.add_argument("--id", default=cfg["arm"]["id"])
    a = ap.parse_args()

    backend = LeRobotBackend(a.port, a.id, cfg["arm"].get("calibration_dir"))
    backend.connect()
    backend.torque(False)
    kin = C.kinematics(cfg)
    arm = ElfArm(backend, C.arm_config(cfg), kin)
    torque = False
    print("Torque is off. Commands: p, free, hold, save NAME, go NAME, grip PCT, reach X Y Z [YAW], pick X Y Z [YAW] [hN], q")
    show(arm, kin)

    def need_torque():
        nonlocal torque
        if not torque:
            arm._goal = None           # start the move from where the arm really is
            backend.torque(True)
            torque = True

    try:
        while True:
            parts = input("> ").strip().split()
            if not parts:
                continue
            cmd, args = parts[0], parts[1:]
            try:
                if cmd == "p":
                    show(arm, kin)
                elif cmd == "free":
                    backend.torque(False)
                    torque = False
                    arm._goal = None
                elif cmd == "hold":
                    need_torque()
                    backend.write(backend.read())
                elif cmd == "save" and args:
                    q = arm.read()
                    cfg["poses"][args[0]] = {m: round(q[m], 1) for m in MOTORS}
                    C.save(cfg)
                    print(f"  saved pose '{args[0]}'")
                elif cmd == "go" and args:
                    need_torque()
                    arm.cfg = C.arm_config(cfg)
                    arm.move_pose(args[0], SLOW)
                    show(arm, kin)
                elif cmd == "grip" and args:
                    need_torque()
                    print(f"  gripper now {arm.gripper(float(args[0]), 0.5):.1f}%")
                elif cmd == "reach" and len(args) >= 3:
                    xyz = [float(v) for v in args[:3]]
                    yaw = float(args[3]) if len(args) > 3 else None
                    q = arm.solve(xyz, yaw, max_tilt_deg=arm.cfg.grasp_tilt_deg, seed=arm.read())
                    print("  target joints: " + "  ".join(f"{j}={q[j]:.1f}" for j in JOINTS))
                    if input("  move there slowly? [y/N] ").lower() == "y":
                        need_torque()
                        arm.move_joints(q, SLOW)
                        print("  before correction:")
                        show(arm, kin)
                        corr = arm.settle(q)
                        print("  after correction (" + "  ".join(f"{j} {corr[j]:+.1f}" for j in JOINTS) + "):")
                        show(arm, kin)
                elif cmd == "pick" and len(args) >= 3:
                    hamper = next((int(v[1:]) for v in args[3:] if v.lower().startswith("h")), None)
                    nums = [float(v) for v in args if not v.lower().startswith("h")]
                    x, y, z = nums[:3]
                    yaw = nums[3] if len(nums) > 3 else None
                    arm.cfg = C.arm_config(cfg)
                    print(f"  pick at x={x:.3f} y={y:.3f} z={z:.3f}"
                          + (f" yaw={yaw:.0f}" if yaw is not None else "")
                          + (f", drop in hamper_{hamper}" if hamper is not None else ""))
                    if input("  go? [y/N] ").lower() == "y":
                        need_torque()
                        held = arm.pick(x, y, z, yaw)
                        g = arm.read()["gripper"]
                        print(f"  {'holding it' if held else 'nothing in the jaws'} (gripper {g:.1f}%)")
                        if held and hamper is not None:
                            print("  dropped" if arm.place(hamper) else "  lost it on the way")
                            arm.rest()
                        show(arm, kin)
                elif cmd == "q":
                    break
                else:
                    print("  commands: p, free, hold, save NAME, go NAME, grip PCT, reach X Y Z [YAW], "
                          "pick X Y Z [YAW] [hN], q")
            except (UnreachableError, KeyError, ValueError) as e:
                print(f"  {e}")
    except (KeyboardInterrupt, EOFError):
        print()
    release = not torque or input("Release torque? The arm will drop if it isn't resting. [y/N] ").lower() == "y"
    backend.disconnect(release_torque=release)


if __name__ == "__main__":
    main()
