import math, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from elf_core.arm import ArmConfig, ElfArm, EStopError
from elf_core.guard import MotionGate
from elf_core.kinematics import JOINTS, SO101Kinematics
from elf_core.ledger import Ledger
from elf_core.packer import Detection, Packer, PackerConfig
from elf_core.sim import SimBackend
from elf_core.table import TableModel, fit_homography, apply_homography

K = SO101Kinematics()


def test_fk_matches_urdf_reference():
    # values from MuJoCo's so101_new_calib.xml (gripperframe site) for the same angles
    p = K.position([-21.1, 34.6, 47.4, -11.7, 13.0])
    assert np.allclose(p, [0.21458, 0.06589, -0.09202], atol=2e-4)


def test_ik_top_down_over_tray():
    for xyz in [(0.20, 0.0, 0.03), (0.25, 0.08, 0.02), (0.15, -0.12, 0.05), (0.12, 0.0, 0.02)]:
        for yaw in (0.0, 45.0, 90.0, None):
            q, ok, info = K.ik(xyz, yaw, np.zeros(5))
            assert ok, (xyz, yaw, info)
            t = K.fk(q)
            assert np.linalg.norm(t[:3, 3] - xyz) < 0.0015
            assert t[2, 2] < -0.99                       # pointing down
            if yaw is not None:                          # jaws along yaw (either way round)
                x = t[:3, 0]
                assert abs(abs(x[0] * math.cos(math.radians(yaw)) + x[1] * math.sin(math.radians(yaw)))) > 0.99


def test_homography_recovers_mapping():
    h_true = np.array([[0.0004, 0.00002, 0.12], [0.00001, -0.0004, 0.15], [1e-6, 2e-6, 1.0]])
    px = [(50, 40), (600, 60), (580, 420), (70, 400), (320, 240), (200, 300)]
    pts = [apply_homography(h_true, p) for p in px]
    h = fit_homography(px, pts)
    for p in [(100, 100), (500, 350)]:
        assert np.allclose(apply_homography(h, p), apply_homography(h_true, p), atol=1e-6)


# ----------------------------------------------------------------- arm + packer on the simulator

def make_rig(gate=None):
    poses = {"rest": {"shoulder_pan": 0, "shoulder_lift": -60, "elbow_flex": 60, "wrist_flex": 70,
                      "wrist_roll": 0, "gripper": 5},
             **{f"hamper_{i}": {"shoulder_pan": -60 + 40 * i, "shoulder_lift": -20, "elbow_flex": 20,
                                "wrist_flex": 70, "wrist_roll": 0, "gripper": 5} for i in range(3)}}
    cfg = ArmConfig(rate_hz=50, max_speed_deg_s=600, slow_speed_deg_s=600, poses=poses)
    sim = SimBackend()
    t = [0.0]
    arm = ElfArm(sim, cfg, K, gate=gate, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    # camera looking down with image "up" pointing away from the arm: a 640x480 image
    # covers x 0.14..0.26 m and y +0.12..-0.12 m
    h = [[0, 0.00025, 0.14], [-0.000375, 0, 0.12], [0, 0, 1]]
    table = TableModel(h, table_z=0.0, tray=[(0.13, 0.13), (0.27, 0.13), (0.27, -0.13), (0.13, -0.13)])
    return sim, arm, table, t


def test_pick_detects_empty_grasp():
    sim, arm, _, _ = make_rig()
    sim.object_width_pct = None
    assert arm.pick(0.22, 0.0, 0.01, 0.0) is False
    sim.object_width_pct = 30.0
    assert arm.pick(0.22, 0.0, 0.01, 0.0) is True


def test_pick_corrects_servo_sag():
    sim, arm, table, kin = make_rig()
    sim.object_width_pct = 30.0
    sim.sag = {"shoulder_lift": -1.5, "elbow_flex": -4.5, "wrist_flex": 0.5}   # as measured on the real arm
    target = np.array([0.22, 0.03, 0.01])
    seen = []
    real_close = arm.gripper
    def gripper(pct, settle_s=0.0):
        if pct == arm.cfg.gripper_close_pct:
            seen.append(arm.tcp())
        return real_close(pct, settle_s)
    arm.gripper = gripper
    assert arm.pick(*target, 0.0) is True
    err_mm = np.linalg.norm(seen[0] - target) * 1000
    assert err_mm < 2.0, err_mm


def test_packing_run_fills_hampers_in_order():
    sim, arm, table, _ = make_rig()
    sim.object_width_pct = 30.0
    led = Ledger({"sweet": 2, "cat": 1, "tree": 1}, 3)
    packer = Packer(led, arm, table, PackerConfig(), log=lambda *_: None)
    tray = ([Detection("sweet", 0.9, 40 + 60 * i, 100, 30, 20) for i in range(6)]
            + [Detection("cat", 0.85, 60 + 110 * i, 250, 50, 32) for i in range(3)]
            + [Detection("tree", 0.8, 100 + 120 * i, 380, 60, 32) for i in range(3)])
    results = []
    while True:
        r = packer.step(tray)
        if r["action"] == "done":
            break
        assert r["action"] == "packed", r
        results.append(r)
        picked = packer.history[-1]["xyz"]
        tray = [d for d in tray if not np.allclose(
            [*table.to_table(*d.center)], picked[:2], atol=1e-4)]
    assert len(results) == 12
    assert all(led.is_complete(h) for h in range(3))
    assert [rec["hamper"] for rec in packer.history[:4]] == [0] * 4


def test_failed_spot_is_skipped_after_two_misses():
    sim, arm, table, _ = make_rig()
    sim.object_width_pct = None        # every grasp comes up empty
    led = Ledger({"sweet": 1}, 1)
    packer = Packer(led, arm, table, PackerConfig(), log=lambda *_: None)
    tray = [Detection("sweet", 0.9, 300, 200, 30, 20)]
    assert packer.step(tray)["action"] == "missed"
    assert packer.step(tray)["action"] == "missed"
    assert packer.step(tray)["action"] == "idle"
    packer.tray_changed()
    assert packer.step(tray)["action"] == "missed"


def test_hand_pause_holds_then_resumes_and_estop_aborts():
    gate = MotionGate(max_age=0.2, resume_delay=1.0)
    sim, arm, _, t = make_rig(gate)
    pauses = []
    arm.on_pause = pauses.append
    writes_before = sim.writes

    # hand guard publishes "clear" every 50 ms, except a hand between t=0.5 and t=0.8
    def tick(s):
        t[0] += s
        gate.update(not (0.5 <= t[0] < 0.8), t[0])
    arm.sleep = tick
    gate.update(True, -2.0); gate.update(True, 0.0)
    arm.move_joints({"shoulder_pan": 80}, speed_deg_s=20)   # ~6 s move
    assert pauses and 0.5 <= pauses[0] <= 0.55
    assert sim.read()["shoulder_pan"] == 80
    assert sim.writes > writes_before

    gate.press_estop()
    try:
        arm.move_joints({"shoulder_pan": 0})
        assert False, "should have stopped"
    except EStopError:
        pass
    assert sim.read()["shoulder_pan"] == 80   # nothing sent after the press


def test_perception_messages():
    from types import SimpleNamespace as NS
    from elf_core.perception import detections, hand_present
    rect = lambda x, y, w, h: NS(x_offset=x, y_offset=y, width=w, height=h)
    items = NS(targets=[NS(type="sweet", rois=[NS(type="sweet", rect=rect(10, 20, 30, 40), confidence=0.9)]),
                        NS(type="cup", rois=[NS(type="cup", rect=rect(0, 0, 5, 5), confidence=0.9)])])
    d = detections(items, ["sweet", "cat", "tree"])
    assert len(d) == 1 and d[0].center == (25.0, 40.0)
    people = NS(targets=[NS(type="person", rois=[NS(type="body", rect=rect(0, 0, 1, 1), confidence=0.0),
                                                  NS(type="hand", rect=rect(0, 0, 1, 1), confidence=0.0)])])
    assert hand_present(people)
    assert not hand_present(NS(targets=[]))


def test_table_height_plane_and_quad():
    from elf_core.table import is_convex_quad
    px = [(390, 330), (370, 135), (610, 130), (595, 340), (495, 185), (495, 320)]
    h = [[0, -0.0006, 0.40], [-0.00045, 0, 0.22], [0, 0, 1]]
    xy = [apply_homography(h, u) for u in px]
    m = TableModel.fit(px, [(x, y, -0.013 - 0.03 * (x - 0.25)) for x, y in xy])
    assert m.plane and abs(m.z_at(0.30, 0.0) + 0.0145) < 1e-4
    noisy = [(x, y, -0.013 + (0.008 if i % 2 else -0.008)) for i, (x, y) in enumerate(xy)]
    n = TableModel.fit(px, noisy)
    assert n.plane is None and n.z_at(0.3, 0) == n.table_z
    assert is_convex_quad(px[:4]) and not is_convex_quad(px[:3] + [px[4]])


def test_calibration_jog_lands_on_the_mark():
    import importlib.util, os, sys, types
    for name in ("rclpy", "ai_msgs", "ai_msgs.msg"):
        sys.modules.setdefault(name, types.ModuleType(name))
    if not hasattr(sys.modules["ai_msgs.msg"], "PerceptionTargets"):
        sys.modules["ai_msgs.msg"].PerceptionTargets = object
    path = os.path.join(os.path.dirname(__file__), "..", "tools", "calibrate_table.py")
    spec = importlib.util.spec_from_file_location("calibrate_table", path)
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    sim, arm, table, kin = make_rig()
    sim.sag = {"shoulder_lift": -1.5, "elbow_flex": -4.5, "wrist_flex": 0.5}
    keys = iter("wwaD" + "e" * 18 + "\n")
    assert ct.jog(arm, 0.20, 0.04, 0.005, key=lambda: next(keys))
    assert np.linalg.norm(arm.tcp() - [0.202, 0.036, -0.013]) < 0.002
    q = arm.read()
    assert -K.fk([q[j] for j in JOINTS])[2, 2] > np.cos(np.radians(3))
    ct.lift_and_rest(arm)


def test_arm_calibrates_the_camera_itself():
    """A floor that stops the arm, sagging servos, an item that goes where it is put."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import auto_calibrate as ac
    floor = lambda x, y: -0.014 - 0.09 * (x - 0.25)
    H = np.array([[0, -0.0006, 0.40], [-0.00045, 0, 0.22], [0.00001, 0, 1]])
    Hinv = np.linalg.inv(H)

    class World(SimBackend):
        item, held = None, False
        def tcp(self): return K.fk([self.q[j] for j in JOINTS])[:3, 3]
        def write(self, goal):
            before = dict(self.q)
            self.object_width_pct = 16.0 if self.held else None
            super().write(goal)
            p = self.tcp()
            if p[2] < floor(*p[:2]):
                self.q.update({j: before[j] for j in JOINTS})     # the table stops it
                p = self.tcp()
            g = goal["gripper"]
            if self.held and g > 18:
                self.held, self.item = False, p[:2].copy()        # let go
            elif self.item is not None and g <= 16 and before["gripper"] > 16:
                if np.linalg.norm(p[:2] - self.item) < 0.012 and p[2] - floor(*p[:2]) < 0.009:
                    self.held, self.item, self.q["gripper"] = True, None, 16.0

    _, ref, _, _ = make_rig()
    sim = World(ref.cfg.poses["rest"])
    sim.sag = {"shoulder_lift": -1.5, "elbow_flex": -4.5, "wrist_flex": 0.5}
    arm = ElfArm(sim, ref.cfg, K, sleep=lambda s: None)

    def ask(prompt):
        if "MIDDLE" in prompt:
            sim.item = sim.tcp()[:2].copy()
        return ""

    def look():
        if sim.item is None:
            return None
        u = Hinv @ [*sim.item, 1.0]
        return u[:2] / u[2]
    lines = []
    model, raw = ac.run(arm, look, 0.004, [0.21, 0.255, 0.30], [0.045, 0.0, -0.045],
                        -0.013, -0.07, ask, lines.append)
    assert len(raw["points"]) == 9, "\n".join(lines)
    assert model.rms_mm < 1.0
    for x, y in [(0.21, 0.04), (0.29, -0.04)]:
        u = Hinv @ [x, y, 1.0]
        assert np.linalg.norm(np.array(model.to_table(*(u[:2] / u[2]))) - [x, y]) < 0.002
    assert sum("couldn't" in s or "slipped" in s for s in lines) == 0


def test_gate_says_why_it_is_waiting():
    g = MotionGate(max_age=0.2, resume_delay=1.0)
    assert "hands detector" in g.why_blocked(0.0)
    g.update(False, 1.0)
    assert "a hand" in g.why_blocked(1.1) and "hands detector" in g.why_blocked(2.0)
    g.update(True, 2.0)
    assert not g.may_move(2.1) and "stay clear" in g.why_blocked(2.1)


def test_refit_removes_creep():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import auto_calibrate as ac
    spots = np.array(ac.grid([0.21, 0.255, 0.30], [0.045, 0.0, -0.045]))
    s, t = 0.00055, 0.06
    m = np.array([[s * np.sin(t), -s * np.cos(t)], [-s * np.cos(t), -s * np.sin(t)]])
    to_px = lambda xy: np.linalg.solve(m, np.array(xy) - [0.25, 0.0]) + [480, 270]
    creep = [-0.004 * k for k in range(7)] + [-0.008, -0.012]      # nudged before spot 8
    px = [to_px(p + [c, 0]) for p, c in zip(spots, creep)]
    model = ac.fit_with_slip(px, spots, [0.21, 0.255, 0.30], [0.045, 0.0, -0.045], -0.013, None, 8, lambda *_: None)
    assert model.rms_mm < 0.01
    for p in spots:
        assert np.allclose(model.to_table(*to_px(p)), p, atol=1e-6)


def test_gate_needs_both_detectors():
    g = MotionGate(max_age=0.2, resume_delay=1.0, sources=("hand", "item"))
    for k in range(60):
        g.update(True, k / 30, "hand")
    assert not g.may_move(2.0)                       # the item detector never spoke
    t = 2.0
    for k in range(60):
        t = 2.0 + k / 30
        g.update(True, t, "hand"); g.update(True, t, "item")
    assert g.may_move(t)
    g.update(False, t + 0.03, "item")                # only our own model sees the hand
    g.update(True, t + 0.03, "hand")
    assert not g.may_move(t + 0.04) and "a hand" in g.why_blocked(t + 0.04)


# ---------------------------------------------------------------- toys lying any way round
def _toy_picture(cx, cy, deg, size=(80, 46), color=(80, 140, 240), extra=()):
    cv2 = pytest.importorskip("cv2")
    img = np.full((544, 960, 3), 225, np.uint8)
    for (x, y, a) in [(cx, cy, deg), *extra]:
        box = cv2.boxPoints(((x, y), size, a)).astype(np.int32)
        cv2.fillPoly(img, [box], color)
    pts = cv2.boxPoints(((cx, cy), size, deg))
    u0, v0 = pts.min(0)
    u1, v1 = pts.max(0)
    return img, (u0, v0, u1 - u0, v1 - v0)


@pytest.mark.parametrize("deg", [0, 20, 45, 70, 90, 135])
def test_outline_reads_the_direction_of_a_toy(deg):
    from elf_core.orient import outline
    img, box = _toy_picture(480, 260, deg)
    o = outline(img, box)
    assert abs((o.axis_deg - deg + 90) % 180 - 90) < 3
    assert np.hypot(o.u - 480, o.v - 260) < 2


def test_outline_separates_two_touching_toys():
    from elf_core.orient import outline
    img, box = _toy_picture(480, 260, 0, extra=[(480, 310, 25)])
    o = outline(img, box, max_length=92, max_width=54)
    assert o is None or (abs(o.v - 260) < 8 and o.width < 54)


def _floor_packer(**kw):
    table = TableModel([[0.0005, 0, 0], [0, 0.0005, 0], [0, 0, 1]], 0.0)   # 0.5 mm per pixel
    led = Ledger(recipe={"sweet": 3, "cat": 1}, hampers=1)
    cfg = PackerConfig(floor_px=[(300, -200), (700, -200), (700, 200), (300, 200)],
                       size_mm={"cat": [43, 27]}, open_pct={"cat": 88}, **kw)
    return Packer(led, None, table, cfg, log=lambda *_: None)


def test_jaws_stay_inside_the_tray_walls():
    p = _floor_packer()
    assert p._fit_jaws(0.25, 0.0, None, 70) == (None, 70)          # middle: any direction
    yaw, _ = p._fit_jaws(0.25, 0.085, None, 70)                    # near a side wall
    assert yaw == 0                                                # close along the wall
    assert p._fit_jaws(0.25, 0.085, 90, 88) is None                # can't: a finger would hit it
    assert p._fit_jaws(0.25, 0.070, 90, 88)[1] == 78               # opens less to fit


# ---------------------------------------------------------------- jaws beside the wrist's axis
def _tool():
    import importlib.util
    p = os.path.join(os.path.dirname(__file__), "..", "tools", "jaw_offset.py")
    spec = importlib.util.spec_from_file_location("jaw_offset", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_jaw_offset_is_measured_and_then_cancelled():
    from elf_core import config as C
    t = _tool()
    cfg = C.load()
    ex, ey, creep, sits, zero = 0.009, -0.004, -0.002, 0.003, 6.0     # what the real arm might have
    table = TableModel(np.eye(3).tolist(), -0.013)

    def true_middle(q, y_extra=0.0):
        """Where the jaws' middle really is: beside the point the kinematics thinks it is."""
        f = K.fk([q[j] for j in JOINTS])
        a = math.degrees(math.atan2(f[1, 0], f[0, 0]))
        return f[:2, 3] + t.rot(a + zero) @ [ex, ey + y_extra], a      # a + zero: the real direction

    be = SimBackend(cfg["poses"]["rest"])
    arm = ElfArm(be, C.arm_config(cfg), K, sleep=lambda s: None)
    arm.cfg.jaw_yaw_offset_deg = 0.0
    arm.cfg.jaw_offset_mm = (0.0, 0.0)
    be.object_width_pct = 17.0
    state = {"n": 0, "at": None, "side": 0.0}
    grip = arm.gripper

    def gripper(pct, settle=0.0):
        r = grip(pct, settle)
        if pct == t.RELEASE_PCT and settle == arm.cfg.release_settle_s:   # the cube is let go here
            p, a = true_middle(arm.read(), sits + creep * state["n"])
            state.update(at=p, side=(a + zero) % 90, n=state["n"] + 1)
        return r
    arm.gripper = gripper
    usual_roll = cfg["poses"]["rest"]["wrist_roll"]

    # the camera map was made with the usual wrist, so it calls that jaw middle "the arm's x, y"
    def look():
        q = arm.solve([0.255, 0.0, -0.012], None, seed={**cfg["poses"]["rest"], "wrist_roll": usual_roll})
        m, _ = true_middle(q)
        return tuple(state["at"] - (m - np.array([0.255, 0.0]))), state["side"]
    raw = t.run(arm, look, table, 0.001, [0.255, 0.0], [usual_roll + d for d in (0, -45, -90, -120, 45, 0)],
                ask=lambda s: "", log=lambda *_: None)
    r = t.result(raw, log=lambda *_: None)
    assert np.allclose(r["jaw_offset_mm"], [ex * 1000, (ey + sits) * 1000], atol=0.8)
    assert abs(r["jaw_yaw_offset_deg"] + zero) < 0.5

    # with it, a turned wrist closes around the cube wherever it is
    for k, v in r.items():
        setattr(arm.cfg, k, v)
    for x, y in [(0.255, 0.0), (0.21, 0.06), (0.30, -0.05)]:
        q = arm.solve([x, y, 0.04], None, seed={**cfg["poses"]["rest"], "wrist_roll": usual_roll})
        cube = true_middle(q)[0]
        for yaw in (0, 40, 90, 140):
            _, qt = arm.turned([x, y, 0.04], yaw)
            m, a = true_middle(qt)
            along, across = t.rot(a + zero).T @ (cube - m)
            assert abs(along) < 0.002 and abs(across) < 0.005, (x, y, yaw, along, across)
            assert abs((a + zero - yaw + 90) % 180 - 90) < 2.5


def test_flat_hand_box_on_the_picture_edge_is_ignored():
    from types import SimpleNamespace as N
    from elf_core.perception import hand_present

    def msg(w, h):
        roi = N(type="hand", confidence=0.6, rect=N(x_offset=0, y_offset=543, width=w, height=h))
        return N(targets=[N(type="", rois=[roi])])
    assert not hand_present(msg(940, 1), min_conf=0.3, min_px=16)
    assert hand_present(msg(200, 40), min_conf=0.3, min_px=16)
    assert hand_present(msg(940, 1))                       # D-Robotics' model: unfiltered, as before


def test_goes_from_hamper_to_next_item_without_folding_to_rest():
    from elf_core import config as C
    cfg = C.load()
    ends, times = [], []
    for look in (False, True):
        ac = C.arm_config(cfg)
        sim, clock = SimBackend(ac.poses["rest"]), [0.0]
        arm = ElfArm(sim, ac, C.kinematics(cfg), clock=lambda: clock[0],
                     sleep=lambda s: clock.__setitem__(0, clock[0] + s))
        sim.object_width_pct = 17.0
        got = []
        close, rests = arm.gripper, []
        arm.gripper = lambda pct, s=0.0: (got.append(sim.read()) if pct == ac.gripper_close_pct else None, close(pct, s))[1]
        rest = arm.rest
        arm.rest = lambda: (rests.append(clock[0]), rest())
        led = Ledger({"sweet": 3}, 3)
        table = TableModel.load(C.repo_path(cfg["files"]["table"]))
        pc = C.packer_config(cfg)
        pc.look_from_hamper = look
        packer = Packer(led, arm, table, pc, log=lambda *_: None, clock=lambda: clock[0])
        tray = [Detection("sweet", 0.9, u, v, 38, 38) for v in (110, 220, 330) for u in (370, 470, 570)]
        while packer.step(tray)["action"] == "packed":
            x, y = packer.history[-1]["xyz"][:2]
            tray = [d for d in tray if math.dist(table.to_table(*d.center), (x, y)) > 0.005]
        assert led.is_complete(2) and not arm.at_hamper
        assert len(rests) == (1 if look else 9)
        ends.append(got)
        times.append(clock[0])
    for a, b in zip(*ends):                       # the same grasp, wherever the arm came from
        assert max(abs(a[j] - b[j]) for j in JOINTS) < 1.0
    print("simulated", times)
    assert times[1] < 0.9 * times[0]


def test_jaws_turn_a_little_beside_a_wall():
    from elf_core import config as C
    cfg = C.load()
    p = Packer(Ledger({"cat": 1}, 3), None, TableModel.load(C.repo_path(cfg["files"]["table"])), C.packer_config(cfg),
               log=lambda *_: None)
    for x, y, yaw in ((0.263, 0.064, 52), (0.245, -0.070, 27)):      # left behind on Dec 24
        got = p._fit_jaws(x, y, yaw, 88)
        assert got and 0 < abs(got[0] - yaw) <= 25
    assert p._fit_jaws(0.25, 0.0, 52, 88) == (52, 88)                # room all round: no change


def test_hand_inside_a_hamper_needs_a_higher_score():
    from types import SimpleNamespace as N
    from elf_core import config as C
    from elf_core.perception import hand_present
    hg = C.load()["hand_guard"]

    def seen(conf, x, y, w, h):
        roi = N(type="hand", confidence=conf, rect=N(x_offset=x, y_offset=y, width=w, height=h))
        return hand_present(N(targets=[N(type="", rois=[roi])]), ("hand",), hg["item_min_conf"], hg["item_min_px"],
                            hg["hamper_px"], hg["hamper_min_conf"])
    assert not seen(0.68, 822, 428, 136, 112)     # the cat in the shade, Dec 24
    assert seen(0.85, 822, 428, 136, 112)         # a hand in the hamper
    assert seen(0.55, 600, 428, 358, 112)         # a hand reaching past it
    assert seen(0.55, 400, 200, 100, 100)         # over the tray
