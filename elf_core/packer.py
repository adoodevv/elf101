"""The packing loop: detections in, one pick-and-place out, ledger updated.

No ROS here, so it runs the same on the laptop (with the simulator) and on the
RDK X5 (called from elf101_ros/elf_node.py). One call to `step()` is one cycle:
look at the tray, choose the next (item, hamper), pick it, pack it, go back to rest.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .arm import ElfArm, EStopError, UnreachableError
from .ledger import Ledger
from .planner import TrayItem, next_pick, status_message
from .table import TableModel


@dataclass
class Detection:
    label: str
    confidence: float
    u: float      # box top-left x, pixels
    v: float      # box top-left y, pixels
    w: float
    h: float

    @property
    def center(self) -> tuple[float, float]:
        return self.u + self.w / 2, self.v + self.h / 2


@dataclass
class PackerConfig:
    min_conf: float = 0.6
    grasp_height_m: dict = field(default_factory=dict)   # label -> TCP height above the table
    default_grasp_height_m: float = 0.008
    square_ratio: float = 1.2      # boxes closer to square than this: let the IK choose the yaw
    fail_radius_m: float = 0.02    # failed picks within this distance count as the same item
    max_fails_per_spot: int = 2
    retry_lower_m: float = 0.003


@dataclass
class Located:
    det: Detection
    item: TrayItem
    yaw_deg: float | None


class Packer:
    def __init__(self, ledger: Ledger, arm: ElfArm, table: TableModel, cfg: PackerConfig,
                 log=print, clock=time.monotonic):
        self.ledger = ledger
        self.arm = arm
        self.table = table
        self.cfg = cfg
        self.log = log
        self.clock = clock
        self.fails: list[tuple[float, float]] = []    # (x, y) of failed picks since the tray changed
        self.history: list[dict] = []                  # one record per attempted pick

    # ------------------------------------------------------------ perception -> table
    def locate(self, dets: list[Detection]) -> list[Located]:
        out = []
        for d in dets:
            if d.confidence < self.cfg.min_conf or d.label not in self.ledger.recipe:
                continue
            cu, cv = d.center
            x, y = self.table.to_table(cu, cv)
            if not self.table.in_tray((x, y)):
                continue
            z = self.table.z_at(x, y) + self.cfg.grasp_height_m.get(d.label, self.cfg.default_grasp_height_m)
            out.append(Located(d, TrayItem(d.label, d.confidence, (x, y, z)), self._yaw(d, x, y)))
        return out

    def _yaw(self, d: Detection, x: float, y: float) -> float | None:
        """Close the jaws across the short side of the box. The box is axis-aligned in
        the image, so map its short axis through the homography to the table."""
        long_, short = max(d.w, d.h), max(min(d.w, d.h), 1e-6)
        if long_ / short < self.cfg.square_ratio:
            return None
        cu, cv = d.center
        if d.w < d.h:
            x2, y2 = self.table.to_table(cu + d.w / 2, cv)
        else:
            x2, y2 = self.table.to_table(cu, cv + d.h / 2)
        return math.degrees(math.atan2(y2 - y, x2 - x))

    def _failed_here(self, xyz) -> bool:
        n = sum(1 for fx, fy in self.fails
                if math.hypot(fx - xyz[0], fy - xyz[1]) < self.cfg.fail_radius_m)
        return n >= self.cfg.max_fails_per_spot

    def tray_changed(self) -> None:
        """Someone reached into the tray: give previously failed items another go."""
        self.fails.clear()

    # ------------------------------------------------------------ one cycle
    def step(self, dets: list[Detection]) -> dict:
        if all(self.ledger.is_complete(h) for h in range(self.ledger.hampers)):
            return {"action": "done", "message": status_message(self.ledger, [])}

        located = self.locate(dets)
        usable = [l for l in located if not self._failed_here(l.item.xyz)]
        pick = next_pick(self.ledger, [l.item for l in usable], self.cfg.min_conf)
        if pick is None:
            return {"action": "idle", "message": status_message(self.ledger, [l.item for l in located])}
        chosen = next(l for l in usable if l.item is pick.item)

        rec = {"t": self.clock(), "label": pick.item.label, "hamper": pick.hamper,
               "xyz": [round(v, 4) for v in pick.item.xyz], "yaw": chosen.yaw_deg}
        x, y, z = pick.item.xyz
        # a missed pick is usually a little high: go lower on the next try at the same spot
        z -= self.cfg.retry_lower_m * sum(1 for fx, fy in self.fails
                                          if math.hypot(fx - x, fy - y) < self.cfg.fail_radius_m)
        try:
            ok = self.arm.pick(x, y, z, chosen.yaw_deg)
            result = "missed"
            if ok:
                result = "packed" if self.arm.place(pick.hamper) else "dropped"
                if result == "packed":
                    self.ledger.record(pick.hamper, pick.item.label)
            self.arm.rest()
        except UnreachableError as e:
            result, ok = "unreachable", False
            self.log(str(e))
            self.fails.extend([(x, y)] * self.cfg.max_fails_per_spot)   # don't try that spot again
            self.arm.rest()
        except EStopError:
            rec.update(result="estop", seconds=round(self.clock() - rec["t"], 2))
            self.history.append(rec)
            raise
        if result in ("missed", "dropped"):
            self.fails.append((x, y))
        rec.update(result=result, seconds=round(self.clock() - rec["t"], 2))
        self.history.append(rec)
        hamper_no = pick.hamper + 1
        msg = {"packed": f"Packed a {pick.item.label} into hamper {hamper_no}.",
               "missed": f"Missed a {pick.item.label}; will try again.",
               "dropped": f"Dropped a {pick.item.label} on the way to hamper {hamper_no}; "
                          "please check where it landed.",
               "unreachable": f"A {pick.item.label} is out of reach; skipping it."}[result]
        self.log(msg)
        left = [l.item for l in located if l is not chosen]
        return {"action": result, "message": msg + " " + status_message(self.ledger, left)}
