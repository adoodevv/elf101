"""Camera pixels -> points on the table, for a camera fixed above a flat table.

With a fixed table height there is no need for depth: a homography maps the pixel
centre of a detection straight to (x, y) in the arm's base frame. It is fitted from a
few pixel/arm point pairs collected by tools/calibrate_table.py, in the same pixel
space the item detector publishes, so the detector's resizing never matters.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np


def fit_homography(pixels, points) -> np.ndarray:
    """Least-squares DLT homography from >= 4 pixel (u, v) to table (x, y) pairs."""
    px = np.asarray(pixels, float)
    pt = np.asarray(points, float)
    if len(px) < 4 or len(px) != len(pt):
        raise ValueError("need at least 4 matching pixel/point pairs")

    # normalise both sides for a well-conditioned solve
    def norm(a):
        c = a.mean(0)
        s = np.sqrt(2) / max(np.mean(np.linalg.norm(a - c, axis=1)), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    tp, tq = norm(px), norm(pt)
    a = np.c_[px, np.ones(len(px))] @ tp.T
    b = np.c_[pt, np.ones(len(pt))] @ tq.T
    rows = []
    for (u, v, _), (x, y, _) in zip(a, b):
        rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
        rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(tq) @ h @ tp
    return h / h[2, 2]


def apply_homography(h, uv) -> np.ndarray:
    p = np.asarray(h) @ np.array([uv[0], uv[1], 1.0])
    return p[:2] / p[2]


def point_in_polygon(xy, poly) -> bool:
    x, y = xy
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def is_convex_quad(p) -> bool:
    """True if 4 points, in this order, go round a proper four-sided shape."""
    p = np.asarray(p, float)
    turns = []
    for i in range(4):
        a, b = p[(i + 1) % 4] - p[i], p[(i + 2) % 4] - p[(i + 1) % 4]
        turns.append(a[0] * b[1] - a[1] * b[0])
    return all(t > 0 for t in turns) or all(t < 0 for t in turns)


@dataclass
class TableModel:
    homography: list                       # 3x3, pixels -> metres in the arm frame
    table_z: float                         # TCP height when touching the table, metres
    tray: list = field(default_factory=list)   # polygon [(x, y), ...] in metres; empty = no check
    rms_mm: float | None = None
    plane: list | None = None              # [a, b, c]: touch height = a*x + b*y + c; None = table_z

    @classmethod
    def load(cls, path: str) -> "TableModel":
        with open(path) as f:
            d = json.load(f)
        return cls(d["homography"], d["table_z"], d.get("tray", []), d.get("rms_mm"),
                   d.get("plane"))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"homography": np.asarray(self.homography).tolist(), "table_z": self.table_z,
                       "tray": self.tray, "rms_mm": self.rms_mm, "plane": self.plane}, f, indent=2)

    @classmethod
    def fit(cls, pixels, points_xyz, tray=None) -> "TableModel":
        pts = np.asarray(points_xyz, float)
        h = fit_homography(pixels, pts[:, :2])
        err = [np.linalg.norm(apply_homography(h, uv) - p[:2]) for uv, p in zip(pixels, pts)]
        # Small joint offsets make a flat table read slightly sloped in the arm's frame, so
        # use a sloped height when the points agree on one; otherwise the middle height.
        plane = None
        if len(pts) >= 6:
            a = np.c_[pts[:, :2], np.ones(len(pts))]
            c = np.linalg.lstsq(a, pts[:, 2], rcond=None)[0]
            if np.sqrt(np.mean((a @ c - pts[:, 2]) ** 2)) < 0.002 and np.hypot(c[0], c[1]) < 0.12:
                plane = c.tolist()
        return cls(h.tolist(), float(np.median(pts[:, 2])), tray or [],
                   float(np.sqrt(np.mean(np.square(err))) * 1000), plane)

    def z_at(self, x: float, y: float) -> float:
        """Tool point height when the fingertips touch the table at (x, y)."""
        if not self.plane:
            return self.table_z
        a, b, c = self.plane
        return float(a * x + b * y + c)

    def to_table(self, u: float, v: float) -> tuple[float, float]:
        x, y = apply_homography(self.homography, (u, v))
        return float(x), float(y)

    def in_tray(self, xy) -> bool:
        return not self.tray or point_in_polygon(xy, self.tray)
