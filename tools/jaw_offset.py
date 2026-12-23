"""Measures where the middle of the jaws really is, by turning the wrist. Runs on the RDK X5.

    # terminal 1: camera + detectors, no packing node
    ros2 launch elf101_ros elf101.launch.py packing:=false
    # terminal 2, with every item out of the camera's view
    python3 tools/jaw_offset.py

config/table_calib.json was made with the wrist in its usual direction, so it is only exact
there. If the jaws don't close exactly on the wrist's turning axis, a turned wrist puts them
beside the item. Here the arm sets one Milo cube down on the same spot with the wrist turned
five ways. The camera sees how far, and which way round, the cube lands each time, and that
gives the offset (arm.jaw_offset_mm) and any error in the wrist's zero (arm.jaw_yaw_offset_deg).
Both are written to config/elf.json. There is NO hand detection here: keep clear when it moves.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from elf_core import config as C  # noqa: E402
from elf_core.arm import JOINTS, ElfArm, UnreachableError  # noqa: E402
from elf_core.table import TableModel  # noqa: E402

HANDOVER_PCT = 50.0
RELEASE_PCT = 95.0       # all the way: the arm shifts sideways a little as it leaves the tray
RETRY_DZ = (0.0, -0.003, -0.006)


def rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def fit(spot, turns, seen, usual_turn, log=print):
    """`turns`: jaw direction (deg, full circle) at each set-down; `seen`: where the camera map
    says the cube landed; `usual_turn`: the jaw direction the map was made with, at this spot.
    Returns (offset [along the jaws, across them] in metres, rms in metres)."""
    n = len(turns)
    k = np.arange(n, dtype=float)
    rows, rhs = [], []
    for i in range(n):
        x, y = rot(turns[i])[:, 0], rot(turns[i])[:, 1]
        for a in (0, 1):
            # seen = spot + fixed shift + jaw middle + (where the cube sits + creep) across the jaws
            rows.append([a == 0, a == 1, x[a], y[a], k[i] * y[a]])
            rhs.append(seen[i][a] - spot[a])
    m, r = np.array(rows, float), np.array(rhs)
    sol = np.linalg.lstsq(m, r, rcond=None)[0]
    e = (m @ sol - r).reshape(n, 2)
    rms = float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))
    # the map is right at the usual turn, so there the fixed shift cancels the offset
    back = -rot(usual_turn).T @ sol[:2]
    log(f"along the jaws: {sol[2] * 1000:+.1f} mm from turning, {back[0] * 1000:+.1f} mm from the map "
        "(these should be close)")
    log(f"cube crept {sol[4] * 1000:+.1f} mm per set-down; fit error {rms * 1000:.1f} mm")
    return [float((sol[2] + back[0]) / 2), float(back[1])], rms, float(abs(sol[2] - back[0]))


def cube_turn(image, box):
    """Direction of a cube's sides in the picture, degrees, 0..90, or None."""
    import cv2
    u0, v0 = max(0, int(box[0]) - 6), max(0, int(box[1]) - 6)
    crop = image[v0:int(box[1] + box[3]) + 6, u0:int(box[0] + box[2]) + 6]
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (3, 3), 0), cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 55) | (hsv[..., 2] < 110)).astype(np.uint8)      # coloured or dark
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not found:
        return None
    c = max(found, key=cv2.contourArea)
    if cv2.contourArea(c) < 150:
        return None
    return cv2.minAreaRect(c)[2] % 90


def mean_mod90(angles):
    a = np.radians(np.array(angles) * 4)
    return math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 4


def run(arm, look, table, height, spot, rolls, ask=input, log=print):
    """look() -> ((u, v), side direction on the table in degrees or None), or None."""
    x, y = spot
    z = table.z_at(x, y) + height

    def above(roll, dz, gripper):
        q = arm.solve([x, y, z + dz], None, seed={**(arm._goal or arm.read()), "wrist_roll": roll})
        arm.move_joints({**q, "gripper": gripper})
        return q, arm.settle(q)

    def lower(q, corr, z_to):
        down = arm.plan_line([x, y, z + 0.05], [x, y, z_to], None, arm.cfg.grasp_tilt_deg, seed=q)
        arm.follow(arm.offset(down, corr), arm.cfg.slow_speed_deg_s)
        return down[-1], arm.settle(down[-1], corr), z_to

    def up(q, corr, z_from):
        """Straight up, stopping at each height until the joints are where they should be. Without
        that the fingertips swing sideways as they leave the tray and drag the cube along."""
        at = z_from
        for h in (0.01, 0.03, 0.06, 0.10):
            path = arm.plan_line([x, y, at], [x, y, z + h], None, seed=q)
            arm.follow(arm.offset(path, corr), arm.cfg.slow_speed_deg_s)
            q, at = path[-1], z + h
            corr = arm.settle(q, corr)

    def hand_over(roll):
        q, corr = above(roll, 0.05, HANDOVER_PCT)
        g = lower(q, corr, z)
        while True:
            ask("  Put ONE cube flat on the tray, in the middle between the jaws, its sides square to them. "
                "Hand away, press Enter ")
            arm.gripper(arm.cfg.gripper_close_pct, arm.cfg.gripper_settle_s)
            if arm.holding():
                break
            log("  nothing held, let's try again")
            arm.gripper(HANDOVER_PCT, 0.3)
        up(*g)

    def turn_of(q):
        a = arm.kin.fk([q[j] for j in JOINTS])[:3, 0]
        return math.degrees(math.atan2(a[1], a[0]))

    ask("\nHands clear of the arm. Press Enter ")
    hand_over(rolls[0])
    turns, seen, sides = [], [], []
    for i, roll in enumerate(rolls, 1):
        q, corr = above(roll, 0.05, arm.cfg.gripper_close_pct)
        if not arm.holding():
            log("  the cube slipped out: take it out of view, then")
            hand_over(roll)
            q, corr = above(roll, 0.05, arm.cfg.gripper_close_pct)
        g = lower(q, corr, z + 0.002)
        arm.gripper(RELEASE_PCT, arm.cfg.release_settle_s)
        up(*g)
        arm.rest()
        got = look()
        if got is None:
            log(f"  {i}/{len(rolls)}: the camera didn't see exactly one cube, skipped")
        else:
            uv, side = got
            t = table.to_table(*uv)
            turns.append(turn_of(g[0])); seen.append(t); sides.append(side)
            log(f"  {i}/{len(rolls)}: wrist {roll:+.0f}, landed {1000 * (t[0] - x):+.1f} mm forward, "
                f"{1000 * (t[1] - y):+.1f} mm left" + ("" if side is None else f", sides at {side:.0f} deg"))
        if i == len(rolls):
            break
        for dz in RETRY_DZ:
            q, corr = above(roll, 0.05, RELEASE_PCT)
            g = lower(q, corr, z + dz)
            arm.gripper(arm.cfg.gripper_close_pct, arm.cfg.gripper_settle_s)
            held = arm.holding()
            up(*g)
            if held and arm.holding():
                break
        else:
            arm.rest()
            log("  couldn't pick it up again: take it out of view, then")
            hand_over(rolls[i])
    arm.rest()
    q0 = arm.solve([x, y, z], None, seed={**arm._goal, "wrist_roll": arm.cfg.poses["rest"]["wrist_roll"]})
    return {"spot": [x, y], "turns": turns, "seen": seen, "sides": sides, "usual_turn": turn_of(q0)}


def result(raw, log=print):
    if len(raw["turns"]) < 5:
        log(f"Only {len(raw['turns'])} good set-downs, need 5. Nothing saved.")
        return None
    off, rms, gap = fit(raw["spot"], raw["turns"], raw["seen"], raw["usual_turn"], log)
    d = [s - t for s, t in zip(raw["sides"], raw["turns"]) if s is not None]
    zero = mean_mod90(d) if len(d) >= 4 else 0.0
    spread = max((abs((v - zero + 45) % 90 - 45) for v in d), default=0.0)
    log(f"jaw middle: {off[0] * 1000:+.1f} mm along the jaws, {off[1] * 1000:+.1f} mm across them")
    log(f"wrist zero: {zero:+.1f} deg off (spread {spread:.0f} deg)")
    if rms > 0.003 or gap > 0.006:
        log("The set-downs don't agree well enough, so nothing was saved. Send Claude this output.")
        return None
    if spread > 10:
        log("The cube's sides weren't clear: keeping the wrist zero as it was.")
        zero = None
    return off, zero


def main():
    cfg = C.load()
    usual = cfg["poses"]["rest"]["wrist_roll"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot", type=float, nargs=2, default=[0.255, 0.0])
    ap.add_argument("--turns", type=float, nargs="+", default=[0, -45, -90, -120, 45, 0],
                    help="wrist turns from its usual direction, degrees")
    ap.add_argument("--refit", action="store_true", help="redo the maths on the last run; the arm doesn't move")
    a = ap.parse_args()
    log_path = C.repo_path("logs/jaw_offset.json")

    def finish(raw):
        r = result(raw)
        if r:
            off, zero = r
            cfg["arm"]["jaw_offset_mm"] = [round(1000 * v, 1) for v in off]
            if zero is not None:
                cfg["arm"]["jaw_yaw_offset_deg"] = round(-zero, 1)
            C.save(cfg)
            print("saved to config/elf.json")

    if a.refit:
        with open(log_path) as f:
            finish(json.load(f))
        return
    import cv2
    import rclpy
    from ai_msgs.msg import PerceptionTargets
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    from elf_core.perception import detections
    from elf_hw.so101 import LeRobotBackend

    table = TableModel.load(C.repo_path(cfg["files"]["table"]))
    rclpy.init()
    node = rclpy.create_node("elf_jaw_offset")
    latest, lock, jpeg = [], threading.Lock(), [None]

    def on_msg(msg):
        found = [d for d in detections(msg, ["sweet"]) if d.confidence >= cfg["items"]["min_conf"]]
        with lock:
            latest.append((time.monotonic(), found))
            del latest[:-60]

    def on_image(msg):
        jpeg[0] = bytes(msg.data)

    node.create_subscription(PerceptionTargets, cfg["detector"]["topic"], on_msg, 10)
    node.create_subscription(CompressedImage, cfg["detector"].get("image_topic", "/image"), on_image,
                             qos_profile_sensor_data)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def frames(seconds=1.0):
        time.sleep(0.5)
        t0 = time.monotonic()
        time.sleep(seconds)
        with lock:
            return [d for t, d in latest if t > t0]

    def look():
        got = [d[0] for d in frames() if len(d) == 1]
        if len(got) < 8:
            return None
        u, v = np.median([d.center for d in got], axis=0)
        side = None
        if jpeg[0]:
            img = cv2.imdecode(np.frombuffer(jpeg[0], np.uint8), cv2.IMREAD_COLOR)
            d = got[-1]
            s = cube_turn(img, (d.u, d.v, d.w, d.h))
            if s is not None:                       # turn the picture's angle into the table's
                r = math.radians(s)
                p, q = table.to_table(u, v), table.to_table(u + 20 * math.cos(r), v + 20 * math.sin(r))
                side = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 90
        return (float(u), float(v)), side

    f = frames()
    if len(f) < 5:
        sys.exit("No messages from the item detector. Is the launch running in the other terminal?")
    if max(len(d) for d in f) > 0:
        sys.exit("The camera still sees cubes. Take every one out of the tray AND the hampers, then start again.")

    backend = LeRobotBackend(cfg["arm"]["port"], cfg["arm"]["id"], cfg["arm"].get("calibration_dir"))
    backend.connect()
    arm = ElfArm(backend, C.arm_config(cfg), C.kinematics(cfg))
    done, raw = False, None
    try:
        input("The arm must be folded at rest. Press Enter to power it ")
        backend.torque(True)
        arm.rest()
        raw = run(arm, look, table, C.packer_config(cfg).grasp_height_m.get("sweet", 0.001), a.spot,
                  [usual + t for t in a.turns])
        done = True
    except UnreachableError as e:
        sys.exit(f"{e}")
    finally:
        if not done:
            print("\nThe arm stays powered where it is. Support it, then run tools/arm_check.py and type 'go rest'.")
        backend.disconnect(release_torque=done)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as fh:
        json.dump(raw, fh)
    print()
    finish(raw)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
