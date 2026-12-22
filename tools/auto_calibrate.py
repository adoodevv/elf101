"""The arm calibrates the camera by itself, using one item. Runs on the RDK X5.

    # terminal 1: camera + both detectors, no packing node
    ros2 launch elf101_ros elf101.launch.py packing:=false
    # terminal 2, with every item out of the camera's view
    python3 tools/auto_calibrate.py

  1. It shows you the outermost spots from above, so you can check they are inside the tray.
  2. It touches the tray gently at five spots to learn its height.
  3. You put one item between the open jaws. The arm then sets it down at nine known
     spots; after each one it folds to rest, the detector finds the item, and the arm
     picks it up again.

Item position (arm) and box centre (camera) pairs give the pixel-to-table map. Because the
same gripper, item and detector are used for packing, their small offsets cancel out.
Writes config/table_calib.json. There is NO hand detection here: keep clear when it moves.
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from elf_core import config as C  # noqa: E402
from elf_core.arm import ElfArm, UnreachableError  # noqa: E402
from elf_core.table import TableModel, apply_homography, fit_homography  # noqa: E402

HANDOVER_PCT = 50.0      # jaws open this far while you put the item between them
RELEASE_PCT = 35.0       # just enough to let go without pushing the item
RELEASE_UP = 0.002       # let go this far above the picking height
PROBE_STEP, PROBE_GAP = 0.003, 0.004


def go_above(arm, x, y, z, gripper):
    q = arm.solve([x, y, z], None)
    arm.move_joints({**q, "gripper": gripper})
    return arm.settle(q)


def lower_to(arm, x, y, z_from, z_to, corr):
    down = arm.plan_line([x, y, z_from], [x, y, z_to], None, arm.cfg.grasp_tilt_deg)
    arm.follow(arm.offset(down, corr), arm.cfg.slow_speed_deg_s)
    return arm.settle(down[-1], corr)


def straight_up(arm, dz=0.07):
    x, y, z = arm.tcp()
    arm.move_joints(arm.solve([x, y, z + dz], None), arm.cfg.max_speed_deg_s)


def probe_height(arm, x, y, start=0.010, lowest=-0.034):
    """Lower the closed jaws in small steps until the arm stops following: that is the
    table. Returns the measured tool point height there."""
    corr = go_above(arm, x, y, start + 0.02, arm.cfg.gripper_close_pct)
    z, last = start, None
    while z >= lowest:
        q = arm.solve([x, y, z], None, arm.cfg.grasp_tilt_deg)
        arm.move_joints(arm.offset([q], corr)[0], arm.cfg.slow_speed_deg_s)
        new = arm.settle(q, corr)
        at = arm.tcp()[2]
        # one late step can just be a sticky servo; two in a row without moving is the table
        if at - z > PROBE_GAP and last is not None and last - at < 0.0015:
            arm.move_joints(arm.offset([arm.solve([x, y, at + 0.004], None)], corr)[0],
                            arm.cfg.slow_speed_deg_s)      # stop pressing straight away
            return float(at)
        corr, last, z = new, at, z - PROBE_STEP
    return None


def fit_height(probes):
    """[(x, y, z)] -> (plane or None, middle height). Sloped only if the points agree."""
    p = np.asarray(probes, float)
    mid = float(np.median(p[:, 2]))
    if len(p) >= 5:
        a = np.c_[p[:, :2], np.ones(len(p))]
        c = np.linalg.lstsq(a, p[:, 2], rcond=None)[0]
        if np.sqrt(np.mean((a @ c - p[:, 2]) ** 2)) < 0.0025 and np.hypot(c[0], c[1]) < 0.15:
            return c.tolist(), mid
    return None, mid


def grid(xs, ys):
    """Nine spots in a snake order, so the arm never has far to go."""
    out = []
    for i, x in enumerate(xs):
        out += [(x, y) for y in (ys if i % 2 == 0 else ys[::-1])]
    return out


def run(arm, look, height_of_grasp, xs, ys, ask=input, log=print):
    """look() -> (u, v) of the only item in view, or None."""
    spots = grid(xs, ys)
    corners = [(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1])]
    mid = (xs[len(xs) // 2], ys[len(ys) // 2])

    ask("\nHands clear. The arm will show you the four outermost spots, well above the tray. Press Enter ")
    for i, (x, y) in enumerate(corners, 1):
        go_above(arm, x, y, 0.035, arm.cfg.gripper_close_pct)
        a = ask(f"  spot {i}/4: is this inside the tray, at least 2.5 cm from every wall? [Y/n] ").strip().lower()
        if a.startswith("n"):
            arm.rest()
            log("Stopped. Move the tray so it is centred under these spots (or change --x / --y), then start again.")
            return None

    log("\nFinding the tray's height (five gentle touches) ...")
    probes = []
    for x, y in corners + [mid]:
        z = probe_height(arm, x, y)
        straight_up(arm, 0.05)
        log(f"  ({x:.3f}, {y:+.3f}): " + (f"{z * 1000:.1f} mm" if z is not None else "no contact"))
        if z is not None:
            probes.append((x, y, z))
    if len(probes) < 3:
        arm.rest()
        log("Could not feel the tray at enough spots. Is the tray under the arm?")
        return None
    plane, z_mid = fit_height(probes)
    model = TableModel(np.eye(3).tolist(), z_mid, plane=plane)

    def hand_over(x, y):
        z = model.z_at(x, y) + height_of_grasp
        corr = go_above(arm, x, y, z + 0.05, HANDOVER_PCT)
        lower_to(arm, x, y, z + 0.05, z, corr)
        while True:
            ask("  Put the item flat on the tray, in the MIDDLE between the jaws. Hand away, press Enter ")
            arm.gripper(arm.cfg.gripper_close_pct, arm.cfg.gripper_settle_s)
            if arm.holding():
                break
            log("  nothing held, let's try again")
            arm.gripper(HANDOVER_PCT, 0.3)
        straight_up(arm)

    pixels, points = [], []
    log("")
    hand_over(*mid)
    for i, (x, y) in enumerate(spots, 1):
        z = model.z_at(x, y) + height_of_grasp
        corr = go_above(arm, x, y, z + 0.05, arm.cfg.gripper_close_pct)
        if not arm.holding():
            log("  the item slipped out: take it out of view, then")
            hand_over(x, y)
            corr = go_above(arm, x, y, z + 0.05, arm.cfg.gripper_close_pct)
        lower_to(arm, x, y, z + 0.05, z + RELEASE_UP, corr)
        at = arm.tcp()
        arm.gripper(RELEASE_PCT, arm.cfg.release_settle_s)
        straight_up(arm)
        arm.rest()
        uv = look()
        if uv is None:
            log(f"  spot {i}/{len(spots)}: the camera didn't see exactly one item, skipped")
        else:
            pixels.append([float(uv[0]), float(uv[1])])
            points.append([float(at[0]), float(at[1])])
            log(f"  spot {i}/{len(spots)}: arm ({at[0]:.3f}, {at[1]:+.3f})  pixel ({uv[0]:.1f}, {uv[1]:.1f})")
        if i == len(spots):
            break
        for dz in (0.0, -0.002, 0.002):
            if arm.pick(at[0], at[1], z + dz, None):
                break
        else:
            arm.rest()
            log("  couldn't pick it up again: take it out of view, then")
            hand_over(*spots[i])
    arm.rest()

    if len(pixels) < 5:
        log(f"Only {len(pixels)} good spots, need 5. Nothing saved.")
        return None

    def errors(h):
        return np.array([np.linalg.norm(apply_homography(h, u) - np.array(p)) * 1000
                         for u, p in zip(pixels, points)])
    keep = np.ones(len(pixels), bool)
    h = fit_homography(pixels, points)
    e = errors(h)
    if len(pixels) >= 7 and e.max() > 5.0:       # the item rolled or slid at one spot
        keep[e.argmax()] = False
        h = fit_homography(np.array(pixels)[keep], np.array(points)[keep])
        e = errors(h)
    log("")
    for i, (err, k) in enumerate(zip(e, keep), 1):
        log(f"  point {i}: error {err:.1f} mm" + ("" if k else "  (left out)"))
    m = 0.012                                    # pick a little beyond the tested spots
    tray = [[xs[0] - m, ys[0] + m], [xs[-1] + m, ys[0] + m], [xs[-1] + m, ys[-1] - m], [xs[0] - m, ys[-1] - m]]
    out = TableModel(h.tolist(), z_mid, tray, float(np.sqrt(np.mean(e[keep] ** 2))), plane)
    log(f"RMS error {out.rms_mm:.1f} mm; tray height {z_mid * 1000:.1f} mm "
        + ("(sloped)" if plane else "(one height)"))
    if not out.rms_mm < 4.0:
        log("That is too inaccurate to pick with, so nothing was saved. Did the camera or tray move? Run it again.")
        return None
    return out, {"pixels": pixels, "points": points, "probes": probes}


def main():
    import rclpy
    from ai_msgs.msg import PerceptionTargets
    from elf_core.perception import detections
    from elf_hw.so101 import LeRobotBackend

    cfg = C.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, nargs=3, default=[0.210, 0.255, 0.300], help="forward positions (m)")
    ap.add_argument("--y", type=float, nargs=3, default=[0.045, 0.0, -0.045], help="left (+) to right (-) (m)")
    ap.add_argument("--item", default=cfg["items"]["classes"][0])
    ap.add_argument("--topic", default=cfg["detector"]["topic"])
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("elf_auto_calibrate")
    latest, lock = [], threading.Lock()

    def on_msg(msg):
        found = [d for d in detections(msg, cfg["items"]["classes"]) if d.confidence >= cfg["items"]["min_conf"]]
        with lock:
            latest.append((time.monotonic(), found))
            del latest[:-60]

    node.create_subscription(PerceptionTargets, a.topic, on_msg, 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def frames(seconds=1.0):
        time.sleep(0.4)
        t0 = time.monotonic()
        time.sleep(seconds)
        with lock:
            return [d for t, d in latest if t > t0]

    def look():
        got = [d[0].center for d in frames() if len(d) == 1]
        return np.median(np.array(got), axis=0) if len(got) >= 8 else None

    f = frames()
    if len(f) < 5:
        sys.exit("No messages from the item detector. Is the launch running in the other terminal?")
    if max(len(d) for d in f) > 0:
        sys.exit("The camera still sees items. Take every one out of the tray AND the hampers, then start again.")

    backend = LeRobotBackend(cfg["arm"]["port"], cfg["arm"]["id"], cfg["arm"].get("calibration_dir"))
    backend.connect()
    arm = ElfArm(backend, C.arm_config(cfg), C.kinematics(cfg))
    done = False
    try:
        input("The arm must be folded at rest. Press Enter to power it ")
        backend.torque(True)
        arm.rest()
        result = run(arm, look, C.packer_config(cfg).grasp_height_m.get(a.item, 0.004), a.x, a.y)
        done = True
    except UnreachableError as e:
        sys.exit(f"{e}")
    finally:
        if not done:
            print("\nThe arm stays powered where it is. Support it, then run tools/arm_check.py and type 'go rest'.")
        backend.disconnect(release_torque=done)
    if result:
        model, raw = result
        path = C.repo_path(cfg["files"]["table"])
        model.save(path)
        log = C.repo_path("logs/table_points.json")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w") as fh:
            json.dump(raw, fh)
        print(f"saved {path}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
