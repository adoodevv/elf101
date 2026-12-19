"""A stand-in for the SO-101 so the packing loop runs on any laptop.

Joints follow their targets instantly. The gripper closes fully unless
`object_width_pct` is set, in which case the jaws stop there (an item is held).
"""
from __future__ import annotations

from .arm import MOTORS


class SimBackend:
    def __init__(self, start: dict | None = None):
        self.q = {m: 0.0 for m in MOTORS}
        self.q["gripper"] = 50.0
        if start:
            self.q.update(start)
        self.object_width_pct: float | None = None   # set by the test/sim before a grasp
        self.sag: dict = {}                           # degrees each joint stops short, like the real servos
        self.writes = 0

    def read(self) -> dict:
        return dict(self.q)

    def write(self, goal: dict) -> None:
        self.writes += 1
        for m, v in goal.items():
            if m == "gripper" and self.object_width_pct is not None:
                v = max(v, self.object_width_pct)
            self.q[m] = float(v) - self.sag.get(m, 0.0)

    def disconnect(self, release_torque: bool = True) -> None:
        pass
