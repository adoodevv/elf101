"""The packing loop: detections in, one pick-and-place out, ledger updated.

No ROS here, so it runs the same on the laptop (with the simulator) and on the
RDK X5 (called from elf101_ros/elf_node.py). One call to `step()` is one cycle:
look at the tray, choose the next (item, hamper), pick it, pack it, go back to rest.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from . import orient
from .arm import ElfArm, EStopError, UnreachableError
from .ledger import Ledger
from .planner import TrayItem, next_pick, status_message
from .table import TableModel, point_in_polygon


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
    open_pct: dict = field(default_factory=dict)          # label -> jaw opening for the approach
    size_mm: dict = field(default_factory=dict)           # label -> [length, width] of long items
    square_ratio: float = 1.45     # boxes closer to square than this: let the IK choose the yaw
    # The tray's floor in the camera picture (pixel corners). With it, items can be picked right
    # up to where the open jaws would touch a wall; without it, only inside the calibrated area.
    floor_px: list = field(default_factory=list)
    jaw_mm_per_pct: float = 0.54   # jaw opening: 100 % = 54 mm
    finger_mm: tuple = (8.0, 22.0) # finger thickness (outside the opening) and width
    default_open_pct: float = 70.0
    fail_radius_m: float = 0.02    # failed picks within this distance count as the same item
    max_fails_per_spot: int = 2
    retry_lower_m: float = 0.003
    # After a drop, wait over the hamper for the next picture instead of folding to rest. Only
    # when the arm hides nothing of the tray from the camera at every hamper pose.
    look_from_hamper: bool = False


@dataclass
class Located:
    det: Detection
    item: TrayItem
    yaw_deg: float | None
    open_pct: float | None = None
    clear: bool = True      # False: a long item whose direction couldn't be read


class Packer:
    def __init__(self, ledger: Ledger, arm: ElfArm, table: TableModel, cfg: PackerConfig,
                 log=print, clock=time.monotonic):
        self.ledger = ledger
        self.arm = arm
        self.table = table
        self.cfg = cfg
        self.log = log
        self.clock = clock
        self.floor = [table.to_table(u, v) for u, v in cfg.floor_px]
        self.near_wall = 0                             # items seen that the jaws can't get around
        self.fails: list[tuple[float, float]] = []    # (x, y) of failed picks since the tray changed
        self.history: list[dict] = []                  # one record per attempted pick

    # ------------------------------------------------------------ perception -> table
    def locate(self, dets: list[Detection], image=None) -> list[Located]:
        """`image`: the BGR camera picture the boxes came from, for the direction of long
        items (cfg.size_mm). Without it, their direction is guessed from the box."""
        out = []
        self.near_wall = 0
        for d in dets:
            if d.confidence < self.cfg.min_conf or d.label not in self.ledger.recipe:
                continue
            cu, cv = d.center
            x, y = self.table.to_table(cu, cv)
            yaw, clear = self._yaw(d, x, y), True
            if d.label in self.cfg.size_mm and image is not None:
                o = self._outline(d, image)
                clear = o is not None
                if o:
                    x, y = self.table.to_table(o.u, o.v)
                    a = math.radians(o.axis_deg + 90)          # across the long axis
                    x2, y2 = self.table.to_table(o.u + 20 * math.cos(a), o.v + 20 * math.sin(a))
                    yaw = math.degrees(math.atan2(y2 - y, x2 - x))
            open_pct = self.cfg.open_pct.get(d.label)
            if not self.floor:
                if not self.table.in_tray((x, y)):
                    continue
            else:
                if not point_in_polygon((x, y), self.floor):
                    continue
                fit = self._fit_jaws(x, y, yaw, open_pct or self.cfg.default_open_pct)
                if fit is None:
                    self.near_wall += 1
                    continue
                yaw, open_pct = fit
            z = self.table.z_at(x, y) + self.cfg.grasp_height_m.get(d.label, self.cfg.default_grasp_height_m)
            out.append(Located(d, TrayItem(d.label, d.confidence, (x, y, z)), yaw, open_pct, clear))
        return out

    def _fit_jaws(self, x: float, y: float, yaw: float | None, open_pct: float):
        """(yaw, opening) that keeps the open fingers inside the tray walls, or None.
        An item that can be gripped any way round (yaw None) may be given a direction."""
        thick, wide = (v / 1000 for v in self.cfg.finger_mm)

        def fits(yaw_, pct):
            reach = pct * self.cfg.jaw_mm_per_pct / 2000 + thick
            a = math.radians(yaw_)
            c, s = math.cos(a), math.sin(a)
            return all(point_in_polygon((x + i * reach * c - j * wide / 2 * s,
                                         y + i * reach * s + j * wide / 2 * c), self.floor)
                       for i in (-1, 1) for j in (-1, 1))
        if yaw is None:
            if all(fits(a, open_pct) for a in range(0, 180, 15)):
                return None, open_pct                    # clear all round: any direction
            return next(((a, open_pct) for a in (0, 90, 45, 135) if fits(a, open_pct)), None)
        # near a wall, turn the jaws a little off the short side or open them less, whichever
        # changes the grip least; a toy turns itself straight as the jaws close
        ways = [(abs(turn) + 0.5 * (open_pct - p), yaw + turn, p)
                for turn in range(-30, 31, 5) for p in {open_pct, min(open_pct, 78), min(open_pct, 70)}]
        return next(((y, p) for _, y, p in sorted(ways) if fits(y, p)), None)

    def _outline(self, d: Detection, image):
        cu, cv = d.center
        p, q = self.table.to_table(cu - 20, cv), self.table.to_table(cu + 20, cv)
        px_per_mm = 40 / max(1000 * math.dist(p, q), 1e-6)
        length, width = self.cfg.size_mm[d.label]
        # the top of a toy is nearer the camera, so it looks a little bigger than it is
        return orient.outline(image, (d.u, d.v, d.w, d.h), max_length=1.12 * length * px_per_mm,
                              max_width=1.12 * width * px_per_mm)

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

    def _home(self) -> None:
        if self.arm.at_hamper:
            self.arm.rest()

    # ------------------------------------------------------------ one cycle
    def step(self, dets: list[Detection], image=None) -> dict:
        if all(self.ledger.is_complete(h) for h in range(self.ledger.hampers)):
            self._home()
            return {"action": "done", "message": status_message(self.ledger, [])}

        located = self.locate(dets, image)
        usable = [l for l in located if not self._failed_here(l.item.xyz)]
        # items whose direction is unclear (usually touching another) wait until the rest are packed
        pick = (next_pick(self.ledger, [l.item for l in usable if l.clear], self.cfg.min_conf)
                or next_pick(self.ledger, [l.item for l in usable], self.cfg.min_conf))
        if pick is None:
            self._home()
            note = (f"{self.near_wall} item(s) too close to the tray wall: nudge them inwards. "
                    if self.near_wall else "")
            return {"action": "idle", "message": note + status_message(self.ledger, [l.item for l in located])}
        chosen = next(l for l in usable if l.item is pick.item)

        rec = {"t": self.clock(), "label": pick.item.label, "hamper": pick.hamper,
               "xyz": [round(v, 4) for v in pick.item.xyz], "yaw": None if chosen.yaw_deg is None else round(chosen.yaw_deg, 1)}
        x, y, z = pick.item.xyz
        # a missed pick is usually a little high: go lower on the next try at the same spot
        z -= self.cfg.retry_lower_m * sum(1 for fx, fy in self.fails
                                          if math.hypot(fx - x, fy - y) < self.cfg.fail_radius_m)
        try:
            ok = self.arm.pick(x, y, z, chosen.yaw_deg, chosen.open_pct)
            result = "missed"
            if ok:
                result = "packed" if self.arm.place(pick.hamper) else "dropped"
                if result == "packed":
                    self.ledger.record(pick.hamper, pick.item.label)
            finished = all(self.ledger.is_complete(h) for h in range(self.ledger.hampers))
            if result != "packed" or finished or not self.cfg.look_from_hamper:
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
