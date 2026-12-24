"""Arm motion for Elf-101: smooth joint moves, top-down picks and hamper drops.

Hardware-free: it talks to a *backend* with two methods,
    read() -> {"shoulder_pan": deg, ..., "gripper": pct}
    write({"shoulder_pan": deg, ...})
so the same code drives the real SO-101 (elf_hw.so101.LeRobotBackend) and the
simulator used by the tests (elf_core.sim.SimBackend).

Safety: before every servo command the motion gate is checked. When it says stop
(hand in the workspace, stale hand-guard data, or the stop button) no new command is
sent, so the servos hold the last target (at most one control tick ahead). The move
resumes where it left off once the gate opens again. The stop button aborts the
move instead, with EStopError.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .guard import MotionGate
from .kinematics import JOINTS, SO101Kinematics

MOTORS = JOINTS + ["gripper"]


class EStopError(RuntimeError):
    pass


class UnreachableError(RuntimeError):
    pass


@dataclass
class ArmConfig:
    rate_hz: float = 50.0
    max_speed_deg_s: float = 60.0       # fastest joint, for normal moves
    slow_speed_deg_s: float = 25.0      # descending onto an item
    hover_m: float = 0.05               # height above the grasp point before descending
    lift_m: float = 0.07                # height to lift the item before travelling
    cartesian_steps: int = 6            # IK waypoints on the way down and up
    max_tilt_deg: float = 20.0          # hover/lift waypoints may lean this far from vertical
    grasp_tilt_deg: float = 5.0         # at the grasp itself
    gripper_open_pct: float = 70.0
    gripper_close_pct: float = 0.0      # target when closing; an item stops the jaws before this
    gripper_empty_margin_pct: float = 4.0  # jaws within this of close_pct = nothing held
    gripper_settle_s: float = 0.5
    release_settle_s: float = 0.4
    jaw_yaw_offset_deg: float = 0.0     # set to 90 if the jaws close along TCP y, not x
    # The servos stop a few degrees short of their goal under the arm's weight. After a
    # precise move, read the joints and nudge the goal until they match (see settle()).
    # Travel between the tray and the hampers high up, so the arm clears the box walls:
    # rise to carry_z over the pick point, swing to the hamper, and come back via a point
    # high over the tray before folding to rest. Heights are tool-point z in metres.
    carry_z: float = 0.15
    carry_xy: tuple = (0.20, 0.0)
    min_z: float = -0.04                # refuse targets below this (the table is about -0.026)
    settle_iters: int = 6
    settle_gain: float = 0.6            # <1: the servos overshoot small nudges (stiction)
    settle_wait_s: float = 0.15
    settle_tol_deg: float = 0.6
    settle_max_deg: float = 10.0
    # middle of the jaws from the wrist's turning axis: along the jaws, across them (jaw_offset.py)
    jaw_offset_mm: tuple = (0.0, 0.0)
    map_shift_mm: tuple = (0.0, 0.0)    # camera map error, measured by the same tool...
    map_shift_turn_deg: float | None = None  # ...where the usual wrist points the jaws this way
    poses: dict = field(default_factory=dict)  # "rest", "hamper_0".. : {motor: value}

    @classmethod
    def from_dict(cls, arm: dict, gripper: dict, motion: dict, poses: dict) -> "ArmConfig":
        c = cls()
        for k, v in {**arm, **motion}.items():
            if hasattr(c, k) and v is not None:
                setattr(c, k, v)
        for k, v in gripper.items():
            if hasattr(c, "gripper_" + k) and v is not None:
                setattr(c, "gripper_" + k, v)
        c.poses = {k: v for k, v in (poses or {}).items() if v}
        return c


class ElfArm:
    def __init__(self, backend, cfg: ArmConfig, kin: SO101Kinematics | None = None,
                 gate: MotionGate | None = None, clock=time.monotonic, sleep=time.sleep,
                 on_pause=None):
        self.backend = backend
        self.cfg = cfg
        self.kin = kin or SO101Kinematics()
        self.gate = gate
        self.clock = clock
        self.sleep = sleep
        self.on_pause = on_pause          # called with the time a pause was first seen
        self.paused = False
        self.abort = threading.Event()    # set from another thread to cancel the current move
        self._goal: dict | None = None
        self._carry_cache: dict = {}
        self.at_hamper: str | None = None  # pose name while waiting over a hamper after a drop

    # ------------------------------------------------------------ basics
    def read(self) -> dict:
        return dict(self.backend.read())

    def tcp(self) -> np.ndarray:
        q = self.read()
        return self.kin.position([q[j] for j in JOINTS])

    def _send(self, goal: dict) -> None:
        self._wait_for_gate()
        self.backend.write(goal)
        self._goal = dict(goal)

    def _wait_for_gate(self) -> None:
        if self.abort.is_set():
            raise EStopError("move aborted")
        if self.gate is None:
            return
        while True:
            if self.abort.is_set():
                raise EStopError("move aborted")
            if self.gate.estop:
                if self.on_pause:
                    self.on_pause(self.clock())
                raise EStopError("stop button pressed")
            now = self.clock()
            if self.gate.may_move(now):
                self.paused = False
                return
            if not self.paused:
                self.paused = True
                if self.on_pause:
                    self.on_pause(now)
            self.sleep(1.0 / self.cfg.rate_hz)

    # ------------------------------------------------------------ joint moves
    def move_joints(self, target: dict, speed_deg_s: float | None = None) -> None:
        """Smooth (cosine-eased) move from the last target to `target`. Motors missing
        from `target` keep their current value."""
        start = self._goal or self.read()
        goal = {m: float(target.get(m, start[m])) for m in MOTORS}
        span = max(abs(goal[m] - start[m]) for m in MOTORS)
        speed = speed_deg_s or self.cfg.max_speed_deg_s
        # cosine easing peaks at pi/2 times the mean speed
        n = max(1, int(math.ceil(span / speed * math.pi / 2 * self.cfg.rate_hz)))
        dt = 1.0 / self.cfg.rate_hz
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            t0 = self.clock()
            self._send({m: start[m] + (goal[m] - start[m]) * s for m in MOTORS})
            rest = dt - (self.clock() - t0)
            if rest > 0:
                self.sleep(rest)

    def settle(self, target: dict, corr: dict | None = None) -> dict:
        """Nudge the goal until the measured arm joints match `target`. Starts from the
        correction `corr` (degrees per joint) and returns the one it ended with, so the
        next nearby moves can reuse it. The gripper is left alone."""
        c = self.cfg
        corr = {j: float((corr or {}).get(j, 0.0)) for j in JOINTS}
        for _ in range(c.settle_iters):
            self.sleep(c.settle_wait_s)
            q = self.read()
            err = {j: target[j] - q[j] for j in JOINTS}
            if max(abs(e) for e in err.values()) <= c.settle_tol_deg:
                break
            for j in JOINTS:
                corr[j] = float(np.clip(corr[j] + c.settle_gain * err[j], -c.settle_max_deg, c.settle_max_deg))
            self._send({**(self._goal or q), **{j: target[j] + corr[j] for j in JOINTS}})
        return corr

    @staticmethod
    def offset(waypoints: list[dict], corr: dict) -> list[dict]:
        return [{**q, **{j: q[j] + corr.get(j, 0.0) for j in JOINTS}} for q in waypoints]

    def move_pose(self, name: str, speed_deg_s: float | None = None) -> None:
        if name not in self.cfg.poses:
            raise KeyError(f"pose '{name}' is not taught yet: run tools/arm_check.py")
        self.move_joints(self.cfg.poses[name], speed_deg_s)

    def gripper(self, pct: float, settle_s: float = 0.0) -> float:
        self.move_joints({"gripper": pct}, speed_deg_s=120.0)
        if settle_s:
            self.sleep(settle_s)
        return self.read()["gripper"]

    # ------------------------------------------------------------ cartesian
    def solve(self, xyz, yaw_deg: float | None, max_tilt_deg: float | None = None,
              seed: dict | None = None) -> dict:
        if xyz[2] < self.cfg.min_z:
            raise UnreachableError(
                f"z={xyz[2]:.3f} m is below the table (lowest allowed {self.cfg.min_z:.3f}); "
                "check the number, e.g. -0.009 not -0.090")
        seed = seed or self._goal or self.read()
        tilt = self.cfg.max_tilt_deg if max_tilt_deg is None else max_tilt_deg
        s = [seed[j] for j in JOINTS]
        if yaw_deg is None:
            # Any jaw direction will do: keep the wrist roll where it is rather than
            # letting the solver turn it. Solve once freely, put the seed's roll back,
            # and hold the jaw direction that gives.
            q, ok, info = self.kin.ik(xyz, None, s, max_tilt_deg=tilt)
            if ok:
                q = np.array(q, float)
                q[4] = s[4]
                x_axis = self.kin.fk(q)[:3, 0]
                keep = math.degrees(math.atan2(x_axis[1], x_axis[0]))
                q2, ok2, info2 = self.kin.ik(xyz, keep, q, max_tilt_deg=tilt)
                if ok2:
                    q, ok, info = q2, ok2, info2
        else:
            q, ok, info = self.kin.ik(xyz, yaw_deg + self.cfg.jaw_yaw_offset_deg, s, max_tilt_deg=tilt)
        if not ok:
            raise UnreachableError(
                f"cannot reach {np.round(xyz, 3).tolist()} (err {info['err_mm']:.1f} mm, "
                f"tilt {info['tilt_deg']:.0f} deg, yaw err {info['yaw_err_deg']:.0f} deg)")
        return dict(zip(JOINTS, (float(v) for v in q)))

    def _jaw_turn(self, q: dict) -> float:
        a = self.kin.fk([q[j] for j in JOINTS])[:3, 0]
        return math.atan2(a[1], a[0])

    def turned(self, xyz, yaw_deg: float, seed: dict | None = None) -> tuple[np.ndarray, dict]:
        """Where to send the arm so that jaws turned to `yaw_deg` close around `xyz` (a point
        from the camera map), plus the joints there. The map was made with the wrist at its
        usual direction; turned away from it, the jaws' middle swings round the wrist's axis.
        tools/jaw_offset.py measures how far."""
        c = self.cfg
        xyz = np.asarray(xyz, float)
        q = self.solve(xyz, yaw_deg, seed=seed)
        ox, oy = (v / 1000 for v in c.jaw_offset_mm)
        if not (ox or oy):
            return xyz, q

        def middle(model_turn):
            t = model_turn - math.radians(c.jaw_yaw_offset_deg)         # the jaws' real direction
            return np.array([ox * math.cos(t) - oy * math.sin(t), ox * math.sin(t) + oy * math.cos(t), 0.0])
        shift = np.array([c.map_shift_mm[0] / 1000, c.map_shift_mm[1] / 1000, 0.0])
        if c.map_shift_turn_deg is not None and c.poses.get("rest"):
            # the usual wrist direction swings with the base, and the map's error with it
            usual = self.solve(xyz, None, seed={**q, "wrist_roll": c.poses["rest"]["wrist_roll"]})
            shift = shift + middle(math.radians(c.map_shift_turn_deg)) - middle(self._jaw_turn(usual))
        at = xyz - shift - middle(self._jaw_turn(q))
        return at, self.solve(at, yaw_deg, seed=q)

    def plan_line(self, a, b, yaw_deg, end_tilt_deg: float | None = None, seed=None) -> list[dict]:
        """IK waypoints along the straight line a -> b (all solved before moving)."""
        out = []
        steps = np.linspace(0, 1, self.cfg.cartesian_steps + 1)[1:]
        for s in steps:
            p = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s
            tilt = end_tilt_deg if (s == steps[-1] and end_tilt_deg is not None) else None
            seed = self.solve(p, yaw_deg, tilt, seed)
            out.append(seed)
        return out

    def follow(self, waypoints: list[dict], speed_deg_s=None) -> None:
        for q in waypoints:
            self.move_joints(q, speed_deg_s)

    # ------------------------------------------------------------ tasks
    def holding(self) -> bool:
        g = self.read()["gripper"]
        return abs(g - self.cfg.gripper_close_pct) > self.cfg.gripper_empty_margin_pct

    def pick(self, x: float, y: float, z: float, yaw_deg: float | None,
             open_pct: float | None = None) -> bool:
        """Top-down grasp of an item whose grasp point is (x, y, z). Returns True when
        something is still in the jaws after lifting it. Plans every waypoint first,
        so an unreachable item raises before the arm moves. `open_pct`: how wide to open
        the jaws for this item (default gripper_open_pct)."""
        c = self.cfg
        hover = np.array([x, y, z + c.hover_m])
        # straight from a hamper, plan as if from rest, so the same item gives the same grasp
        seed = dict(c.poses["rest"]) if self.at_hamper and "rest" in c.poses else None
        if yaw_deg is None:
            hover_q = self.solve(hover, None, seed=seed)
        else:
            hover, hover_q = self.turned(hover, yaw_deg, seed)
        grasp = hover - [0, 0, c.hover_m]
        lift = grasp + [0, 0, c.lift_m]
        down = self.plan_line(hover, grasp, yaw_deg, c.grasp_tilt_deg, seed=hover_q)
        up = self.plan_line(grasp, lift, yaw_deg, seed=down[-1])

        if self.at_hamper:
            self._leave_hamper(hover)
        self.move_joints({**hover_q, "gripper": c.gripper_open_pct if open_pct is None else open_pct})
        corr = self.settle(hover_q)                       # line up above the item
        self.follow(self.offset(down, corr), c.slow_speed_deg_s)
        corr = self.settle(down[-1], corr)                # and at the grasp point
        self.gripper(c.gripper_close_pct, c.gripper_settle_s)
        up = self.offset(up, corr)
        if not self.holding():
            self.follow(up)
            return False
        self.follow(up)
        return self.holding()

    def place(self, hamper: int) -> bool:
        """Carry the held item to the taught drop pose of `hamper` and release it.
        Returns False (and keeps the jaws closed) if the item was lost on the way."""
        name = f"hamper_{hamper}"
        if name not in self.cfg.poses:
            raise KeyError(f"pose '{name}' is not taught yet: run tools/arm_check.py")
        here = self.tcp()
        up = self._carry_q([here[0], here[1], max(here[2], self.cfg.carry_z)])
        if up is not None:
            self.move_joints(up)
            # swing round at that height towards the hamper before reaching out to it
            self.move_joints({**up, "shoulder_pan": self.cfg.poses[name]["shoulder_pan"]})
        self.move_joints({**self.cfg.poses[name], "gripper": self.read()["gripper"]
                          if self.holding() else self.cfg.poses[name]["gripper"]})
        if not self.holding():
            return False
        self.gripper(self.cfg.gripper_open_pct, self.cfg.release_settle_s)
        self.at_hamper = name
        return True

    def _leave_hamper(self, over) -> None:
        """The way in, backwards: pull back and up from the hamper, then swing round high
        above the tray to the next item, without folding to rest first."""
        name, self.at_hamper = self.at_hamper, None
        up = self._carry_q([over[0], over[1], self.cfg.carry_z], self.cfg.poses.get("rest"))
        if up is None:
            return self.rest()
        up["gripper"] = self.read()["gripper"]
        self.move_joints({**up, "shoulder_pan": self.cfg.poses[name]["shoulder_pan"]})
        self.move_joints(up)

    def rest(self) -> None:
        """Fold to rest. From anywhere high or away from the tray, go via a point high
        over the tray first so the arm doesn't drag across the hamper walls."""
        self.at_hamper = None
        here = self.tcp()
        cx, cy = self.cfg.carry_xy
        far = math.hypot(here[0] - cx, here[1] - cy) > 0.06
        if far or here[2] > self.cfg.carry_z - 0.03:
            over = self._carry_q([cx, cy, self.cfg.carry_z])
            if over is not None:
                self.move_joints({**over, "gripper": self.read()["gripper"]})
        self.move_pose("rest")

    def _carry_q(self, xyz, seed: dict | None = None) -> dict | None:
        """Joints for a high travel point; the gripper may lean, it only has to clear things.
        One quick solve, keeping the wrist roll; the point over the tray is cached."""
        key = tuple(round(v, 3) for v in xyz)
        if key in self._carry_cache:
            return self._carry_cache[key]
        seed = seed or self._goal or self.read()
        q, ok, _ = self.kin.ik(xyz, None, [seed[j] for j in JOINTS], max_tilt_deg=45.0, lean_first=True)
        out = None
        if ok:
            out = dict(zip(JOINTS, (float(v) for v in q)))
            out["wrist_roll"] = float(seed["wrist_roll"])
        if key == tuple(round(v, 3) for v in (*self.cfg.carry_xy, self.cfg.carry_z)):
            self._carry_cache[key] = out
        return out
