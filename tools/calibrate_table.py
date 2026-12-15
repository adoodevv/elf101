"""Camera-to-arm calibration for a fixed table height. Runs on the RDK X5.

    # terminal 1: camera + both detectors, no packing node
    ros2 launch elf101_ros elf101.launch.py packing:=false
    # terminal 2
    python3 tools/calibrate_table.py --points 6

For each point:
  1. Put ONE item (a sweet works well) on the table and keep your hands away.
     Press Enter: the item detector's box centre is averaged over 1 s.
  2. Take the item away. With the arm's torque off, move the gripper so its
     fingertips touch the table exactly where the item's centre was, gripper
     pointing straight down. Press Enter: the arm's tool point is recorded.

Put points 1-4 at the corners of the tray, going round it in order; the tray area
is then those four corners. Put the rest anywhere inside the tray.

Writes config/table_calib.json (homography, table height, tray corners) and prints
the fit error. Under ~5 mm is good; redo outlier points if it's larger.
Because the same pixels the detector publishes are used, the detector's own image
resizing never matters. Re-run this if the camera or the arm moves.
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from ai_msgs.msg import PerceptionTargets  # noqa: E402

from elf_core import config as C  # noqa: E402
from elf_core.kinematics import JOINTS  # noqa: E402
from elf_core.perception import detections  # noqa: E402
from elf_core.table import TableModel, apply_homography  # noqa: E402
from elf_hw.so101 import LeRobotBackend  # noqa: E402


def main():
    cfg = C.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--topic", default=cfg["detector"]["topic"])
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
            input("  now remove the item, touch the table there with the fingertips, press Enter ")
            q = backend.read()
            p = kin.position([q[j] for j in JOINTS])
            tilt = np.degrees(np.arccos(np.clip(-kin.fk([q[j] for j in JOINTS])[2, 2], -1, 1)))
            print(f"  tool point ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m, {tilt:.0f} deg from vertical")
            if tilt > 10:
                print("  the gripper wasn't pointing down: redo this point")
                continue
            pixels.append(uv.tolist())
            points.append(p.tolist())
    finally:
        backend.disconnect(release_torque=True)

    tray = [list(map(float, p[:2])) for p in points[:4]]
    model = TableModel.fit(pixels, points, tray)
    for i, (uv, p) in enumerate(zip(pixels, points), 1):
        e = np.linalg.norm(apply_homography(model.homography, uv) - np.array(p[:2])) * 1000
        print(f"  point {i}: error {e:.1f} mm")
    zs = np.array(points)[:, 2]
    print(f"RMS error {model.rms_mm:.1f} mm; table height {model.table_z:.4f} m "
          f"(spread {np.ptp(zs) * 1000:.1f} mm; more than ~5 mm means the table or the arm isn't level)")
    # can the arm actually pick at the tray corners and centre?
    arm_cfg = C.arm_config(cfg)
    probe = tray + [list(np.mean(tray, axis=0))]
    z = model.table_z + 0.010
    for name, (x, y) in zip(["corner 1", "corner 2", "corner 3", "corner 4", "centre"], probe):
        ok = kin.ik((x, y, z), None, [0, 0, 0, 60, 0], max_tilt_deg=arm_cfg.grasp_tilt_deg)[1]
        for dz in (arm_cfg.hover_m, arm_cfg.lift_m):
            ok = ok and kin.ik((x, y, z + dz), None, [0, 0, 0, 60, 0],
                               max_tilt_deg=arm_cfg.max_tilt_deg)[1]
        if not ok:
            print(f"  WARNING: tray {name} ({x:.3f}, {y:.3f}) is out of reach for a top-down pick; "
                  f"move the tray closer to the arm (see docs/ARM_SETUP.md, 1d)")
    out = C.repo_path(cfg["files"]["table"])
    model.save(out)
    print(f"saved {out}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
