"""SO-101 forward and inverse kinematics in plain numpy (no placo, no ROS).

Joint angles are in degrees, exactly as LeRobot's SO101Follower reports them with
use_degrees=True. LeRobot's own kinematics examples feed those degrees straight into
so101_new_calib.urdf, so the joint frames below are copied from that file
(TheRobotStudio/SO-ARM100, Simulation/SO101/so101_new_calib.urdf, Apache-2.0).

Frames: x forward from the base, y to the left, z up, metres. The tool point (TCP)
defaults to the URDF's gripper_frame_link; Elf-101 uses the ElRobot gripper, so set
`tcp` in config/elf.json once you have measured it (see docs/ARM_SETUP.md).
The approach direction of the gripper is the TCP frame's +z axis.
"""
from __future__ import annotations

import math

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# (xyz, rpy) of each revolute joint's origin in its parent link, from the URDF.
_ORIGINS = [
    ((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),           # shoulder_pan
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),                    # shoulder_lift
    ((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),          # elbow_flex
    ((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),           # wrist_flex
    ((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),                  # wrist_roll
]
URDF_TCP = ((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0))  # gripper_frame_joint

# URDF joint limits in degrees (the servo calibration may allow a little less).
LIMITS_DEG = np.array([
    [-110.0, 110.0],
    [-100.0, 100.0],
    [-96.8, 96.8],
    [-95.0, 95.0],
    [-157.2, 162.8],
])


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _tf(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _rpy(*rpy)
    t[:3, 3] = xyz
    return t


def _rz(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    t = np.eye(4)
    t[:2, :2] = [[c, -s], [s, c]]
    return t


_ORIGIN_TFS = [_tf(*o) for o in _ORIGINS]


class SO101Kinematics:
    def __init__(self, tcp=URDF_TCP):
        self.tcp_tf = _tf(*tcp)

    # ------------------------------------------------------------------ FK
    def fk(self, q_deg) -> np.ndarray:
        """4x4 pose of the TCP in the base frame for 5 joint angles in degrees."""
        t = np.eye(4)
        for o, q in zip(_ORIGIN_TFS, np.radians(np.asarray(q_deg, float)[:5])):
            t = t @ o @ _rz(q)
        return t @ self.tcp_tf

    def position(self, q_deg) -> np.ndarray:
        return self.fk(q_deg)[:3, 3]

    # ------------------------------------------------------------------ targets
    @staticmethod
    def top_down(yaw_deg: float) -> np.ndarray:
        """Rotation for a gripper pointing straight down (TCP +z = world -z), with the
        jaws closing along the horizontal direction `yaw_deg` (0 = along base x)."""
        y = math.radians(yaw_deg)
        x_axis = np.array([math.cos(y), math.sin(y), 0.0])
        z_axis = np.array([0.0, 0.0, -1.0])
        y_axis = np.cross(z_axis, x_axis)
        return np.column_stack([x_axis, y_axis, z_axis])

    # ------------------------------------------------------------------ IK
    def ik(self, xyz, yaw_deg: float | None, seed_deg, max_tilt_deg: float = 0.0,
           iters: int = 100, tol_mm: float = 1.0, tol_deg: float = 2.0, lean_first: bool = False):
        """Damped least squares IK for a top-down grasp.

        xyz: TCP target in metres. yaw_deg: jaw closing direction, or None to leave the
        wrist roll free. max_tilt_deg: how far from straight down the gripper may lean;
        0 means straight down. The SO-101's wrist_flex limit (about 95 deg) makes a
        strictly vertical gripper impossible a few cm above the table in much of the
        workspace, so hover and lift waypoints allow some tilt.
        Returns (q_deg, ok, info) and tries a few starting points."""
        seeds = [np.asarray(seed_deg, float)[:5]]
        # positive shoulder_pan turns the arm towards -y in this frame
        pan = -math.degrees(math.atan2(xyz[1], xyz[0] - _ORIGINS[0][0][0]))
        for lift, elbow, wrist in ((0, 0, 60), (-50, 60, 75), (30, -30, 80), (-20, 30, 70)):
            seeds.append(np.array([pan, lift, elbow, wrist, 0.0]))
        xyz = np.asarray(xyz, float)
        down, lean = (1.0, 0.0), (0.05, max_tilt_deg)
        if max_tilt_deg <= tol_deg:
            tries = [(*down, seeds)]
        elif lean_first:                    # any tilt will do: skip the straight-down attempt
            tries = [(*lean, seeds)]
        else:
            # straight down from the two likeliest starts, then the allowed lean, and only then
            # the unlikely starts: where straight down is impossible, they all fail slowly
            tries = [(*down, seeds[:2]), (*lean, seeds[:2]), (*down, seeds[2:]), (*lean, seeds[2:])]
        best = None
        for w_dir, allow, starts in tries:
            for s in starts:
                q = self._solve(xyz, yaw_deg, s, iters, w_dir)
                info = self.errors(q, xyz, yaw_deg)
                ok = (info["err_mm"] <= tol_mm and info["tilt_deg"] <= max(allow, tol_deg)
                      and info["yaw_err_deg"] <= tol_deg)
                score = info["err_mm"] + max(0.0, info["tilt_deg"] - allow) + info["yaw_err_deg"]
                if best is None or (ok, -score) > (best[1], -best[3]):
                    best = (q, ok, info, score)
                if ok:
                    return q, True, info
        return best[0], best[1], best[2]

    def errors(self, q, xyz, yaw_deg) -> dict:
        t = self.fk(q)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -t[2, 2]))))
        yaw_err = 0.0
        if yaw_deg is not None:
            x = t[:3, 0]
            ang = math.degrees(math.atan2(x[1], x[0])) - yaw_deg
            yaw_err = abs((ang + 90.0) % 180.0 - 90.0)   # jaws are symmetric: mod 180
        return {"err_mm": float(np.linalg.norm(t[:3, 3] - xyz) * 1000), "tilt_deg": tilt,
                "yaw_err_deg": yaw_err}

    def _residual(self, q, xyz, yaw_deg, w_dir=1.0):
        t = self.fk(q)
        r_pos = (xyz - t[:3, 3]) * 1000.0               # mm
        z = t[:3, 2]
        r_dir = np.cross(z, np.array([0.0, 0.0, -1.0]))  # zero when pointing down
        res = [r_pos, np.degrees(r_dir) * w_dir]
        if yaw_deg is not None:
            x = t[:3, 0]
            want = self.top_down(yaw_deg)[:, 0]
            # the jaws are symmetric: yaw and yaw+180 grip the same way
            if np.dot(x, want) < 0:
                want = -want
            res.append(np.degrees(np.cross(x, want))[2:3])
        return np.concatenate(res)

    def _solve(self, xyz, yaw_deg, q0, iters, w_dir=1.0):
        q = np.clip(q0.copy(), LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
        lam, stuck = 0.01, 0
        for _ in range(iters):
            r = self._residual(q, xyz, yaw_deg, w_dir)
            nr = np.linalg.norm(r)
            if nr < 1e-2:
                break
            jac = np.empty((r.size, 5))
            for i in range(5):
                dq = np.zeros(5)
                dq[i] = 0.01
                jac[:, i] = (self._residual(q + dq, xyz, yaw_deg, w_dir) - r) / -0.01
            step = np.linalg.solve(jac.T @ jac + lam * np.eye(5), jac.T @ r)
            step = np.clip(step, -30.0, 30.0)
            q_new = np.clip(q + step, LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
            nr_new = np.linalg.norm(self._residual(q_new, xyz, yaw_deg, w_dir))
            stuck = stuck + 1 if nr_new > nr * 0.999 else 0
            if stuck >= 6:                  # no longer getting closer: it won't
                break
            if nr_new < nr:
                q, lam = q_new, max(lam * 0.3, 1e-4)
            else:
                lam *= 3.0
                if lam > 1e6:
                    break
        return q
