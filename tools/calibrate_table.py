"""Camera-to-arm calibration for a fixed table height. Runs on the RDK X5.

    # terminal 1: camera + both detectors, no packing node
    ros2 launch elf101_ros elf101.launch.py packing:=false
    # terminal 2
    python3 tools/calibrate_table.py --points 6

For each point:
  1. Put ONE item (a sweet works well) on the table and keep your hands away.
     Press Enter: the item detector's box centre is averaged over 1 s.
  2. Take the item away and mark where its centre was. If there is an earlier
     config/table_calib.json, the arm moves above the spot by itself, pointing straight
     down, and you nudge it with the keyboard until the closed fingertips just touch the
     mark. Without one (or with --by-hand), the torque is off and you move it by hand.
     Press Enter: the arm's tool point is recorded.

Put points 1-4 at the corners of the tray, going round it in order; the tray area
is then those four corners. Put the rest anywhere inside the tray.

Writes config/table_calib.json (homography, table height, tray corners) and prints
the fit error. Under ~5 mm is good; redo outlier points if it's larger.
Because the same pixels the detector publishes are used, the detector's own image
resizing never matters. Re-run this if the camera or the arm moves.
"""
import argparse
import json
import os
import sys
import termios
import threading
import time
import tty

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from ai_msgs.msg import PerceptionTargets  # noqa: E402

from elf_core import config as C  # noqa: E402
from elf_core.arm import ElfArm, UnreachableError  # noqa: E402
from elf_core.kinematics import JOINTS  # noqa: E402
from elf_core.perception import detections  # noqa: E402
from elf_core.table import TableModel, apply_homography, is_convex_quad  # noqa: E402
from elf_hw.so101 import LeRobotBackend  # noqa: E402


START_Z = 0.005        # tool point height to start nudging from: well above the tray floor
KEYS = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "q": (0, 0, 1), "e": (0, 0, -1)}


def read_key() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)          # one key at a time; Ctrl+C still works
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def jog(arm, x, y, z, key=read_key, slow=25.0) -> bool:
    """Go above (x, y) pointing straight down, then nudge until the user is happy.
    True = record this spot, False = start the point again."""
    tilt = arm.cfg.grasp_tilt_deg
    arm.move_joints({**arm.solve([x, y, z + 0.04], None), "gripper": arm.cfg.gripper_close_pct})
    target = np.array([x, y, z], float)
    q = arm.solve(target, None, tilt)
    arm.move_joints(q, slow)
    corr = arm.settle(q)
    print("  nudge the closed fingertips onto the mark (seen from behind the arm):\n"
          "    w / s  forward / back     a / d  left / right     q / e  up / DOWN     1 mm each\n"
          "    capital letters move 5 mm (not down)     Enter = just touching, record     r = redo")
    while True:
        k = key()
        if k in ("\n", "\r"):
            return True
        if k == "r":
            return False
        if k.lower() not in KEYS:
            continue
        step = 0.005 if k.isupper() and k != "E" else 0.001
        new = target + step * np.array(KEYS[k.lower()])
        try:
            q = arm.solve(new, None, tilt)
        except UnreachableError as e:
            print(f"  {e}")
            continue
        target = new
        arm.move_joints(arm.offset([q], corr)[0], slow)
        if k.lower() != "e":       # never "correct" downwards: that would press into the table
            corr = arm.settle(q, corr)
        t = arm.tcp()
        print(f"    asked {target[0]:.3f} {target[1]:.3f} {target[2]:.3f}   at {t[0]:.3f} {t[1]:.3f} {t[2]:.3f}")


def lift_and_rest(arm) -> None:
    x, y, z = arm.tcp()
    arm.move_joints(arm.solve([x, y, z + 0.05], None), 25.0)
    arm.rest()


def main():
    cfg = C.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--topic", default=cfg["detector"]["topic"])
    ap.add_argument("--by-hand", action="store_true", help="move the limp arm by hand instead")
    ap.add_argument("--tip-above-tcp", type=float, default=0.026,
                    help="how far the real fingertips are above the model's tool point (m)")
    a = ap.parse_args()
    if a.points < 4:
        sys.exit("need at least 4 points")

    rclpy.init()
    node = rclpy.create_node("elf_calibrate_table")
    latest = []
    lock = threading.Lock()

    def on_msg(msg):
        with lock:
            latest.append((time.monotonic(), detections(msg, cfg["items"]["classes"])))
            del latest[:-60]

    node.create_subscription(PerceptionTargets, a.topic, on_msg, 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    backend = LeRobotBackend(cfg["arm"]["port"], cfg["arm"]["id"], cfg["arm"].get("calibration_dir"))
    backend.connect()
    backend.torque(False)
    kin = C.kinematics(cfg)
    arm = ElfArm(backend, C.arm_config(cfg), kin)
    table_file = C.repo_path(cfg["files"]["table"])
    old = TableModel.load(table_file) if os.path.isfile(table_file) and not a.by_hand else None
    if old is not None:
        input("The arm will move by itself. Fold it at rest, clear the area, press Enter to power it ")
        backend.torque(True)
        arm.rest()
    at_rest = True

    pixels, points = [], []
    try:
        while len(pixels) < a.points:
            i = len(pixels) + 1
            where = f"tray corner {i}" if i <= 4 else "anywhere in the tray"
            input(f"\nPoint {i}/{a.points} ({where}): place one item, hands clear, press Enter ")
            t0 = time.monotonic()
            time.sleep(1.0)
            with lock:
                frames = [d for t, d in latest if t > t0]
            centres = [max(d, key=lambda x: x.confidence).center for d in frames if d]
            if len(centres) < 5:
                print(f"  only {len(centres)} frames with a detection; is the detector running "
                      f"and the item in view? Try again.")
                continue
            uv = np.median(np.array(centres), axis=0)
            print(f"  pixel centre ({uv[0]:.1f}, {uv[1]:.1f}) from {len(centres)} frames")
            if old is not None:
                input("  now remove the item and keep your hands clear. The ARM WILL MOVE. Press Enter ")
                x, y = old.to_table(*uv)
                print(f"  moving above ({x:.3f}, {y:.3f})")
                try:
                    at_rest = False
                    kept = jog(arm, x, y, START_Z)
                    q = arm.read()
                    lift_and_rest(arm)
                    at_rest = True
                except UnreachableError as e:
                    print(f"  {e}\n  move the spot closer to the arm and try again")
                    arm.rest()
                    at_rest = True
                    continue
                if not kept:
                    continue
            else:
                input("  now remove the item, touch the table there with the fingertips, press Enter ")
                q = backend.read()
            t = kin.fk([q[j] for j in JOINTS])
            tilt = np.degrees(np.arccos(np.clip(-t[2, 2], -1, 1)))
            # The fingertips touch the dot, but the model's tool point is a bit beyond them,
            # so a leaning gripper shifts it sideways. Swing it back under the fingertips.
            p = t[:3, 3] - a.tip_above_tcp * t[:3, 2] - np.array([0, 0, a.tip_above_tcp])
            print(f"  tool point ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m, {tilt:.0f} deg from vertical")
            if tilt > 10:
                print(f"  the gripper wasn't pointing down. REDO POINT {i}: put the item back on the SAME spot")
                continue
            if i == 4 and not (is_convex_quad(pixels + [uv.tolist()])
                               and is_convex_quad([v[:2] for v in points] + [p[:2]])):
                print("  this isn't the fourth corner (points 1-4 must go round the tray). REDO POINT 4")
                continue
            advice = ""
            if points and abs(p[2] - np.median([v[2] for v in points])) > 0.005:
                advice = " The height differs from the other points by over 5 mm: redo it with a light touch."
            if input(f"  Enter = keep, r = redo this point.{advice} ").strip().lower() == "r":
                continue
            pixels.append(uv.tolist())
            points.append(p.tolist())
    finally:
        if not at_rest:
            print("The arm is NOT at rest, so it stays powered. Support it, then run "
                  "tools/arm_check.py and type 'go rest'.")
        backend.disconnect(release_torque=at_rest)

    tray = [list(map(float, p[:2])) for p in points[:4]]
    model = TableModel.fit(pixels, points, tray)
    for i, (uv, p) in enumerate(zip(pixels, points), 1):
        e = np.linalg.norm(apply_homography(model.homography, uv) - np.array(p[:2])) * 1000
        print(f"  point {i}: error {e:.1f} mm")
    for i, p in enumerate(points, 1):
        print(f"  point {i}: height {p[2] * 1000:.1f} mm, off the height model by "
              f"{(p[2] - model.z_at(p[0], p[1])) * 1000:+.1f} mm")
    print("height model: " + ("sloped (points agree)" if model.plane else "one height for the whole tray"))
    log = C.repo_path("logs/table_points.json")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        json.dump({"pixels": pixels, "points": points}, f)
    zs = np.array(points)[:, 2]
    print(f"RMS error {model.rms_mm:.1f} mm; table height {model.table_z:.4f} m "
          f"(spread {np.ptp(zs) * 1000:.1f} mm; more than ~5 mm means the table or the arm isn't level)")
    # can the arm actually pick at the tray corners and centre?
    arm_cfg = C.arm_config(cfg)
    probe = tray + [list(np.mean(tray, axis=0))]
    for name, (x, y) in zip(["corner 1", "corner 2", "corner 3", "corner 4", "centre"], probe):
        z = model.z_at(x, y) + 0.010
        ok = kin.ik((x, y, z), None, [0, 0, 0, 60, 0], max_tilt_deg=arm_cfg.grasp_tilt_deg)[1]
        for dz in (arm_cfg.hover_m, arm_cfg.lift_m):
            ok = ok and kin.ik((x, y, z + dz), None, [0, 0, 0, 60, 0],
                               max_tilt_deg=arm_cfg.max_tilt_deg)[1]
        if not ok:
            print(f"  WARNING: tray {name} ({x:.3f}, {y:.3f}) is out of reach for a top-down pick; "
                  f"move the tray closer to the arm (see docs/ARM_SETUP.md, 1d)")
    out = table_file
    model.save(out)
    print(f"saved {out}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
