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


@dataclass
class TableModel:
    homography: list                       # 3x3, pixels -> metres in the arm frame
    table_z: float                         # TCP height when touching the table, metres
    tray: list = field(default_factory=list)   # polygon [(x, y), ...] in metres; empty = no check
    rms_mm: float | None = None

    @classmethod
    def load(cls, path: str) -> "TableModel":
        with open(path) as f:
            d = json.load(f)
        return cls(d["homography"], d["table_z"], d.get("tray", []), d.get("rms_mm"))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"homography": np.asarray(self.homography).tolist(), "table_z": self.table_z,
                       "tray": self.tray, "rms_mm": self.rms_mm}, f, indent=2)

    @classmethod
    def fit(cls, pixels, points_xyz, tray=None) -> "TableModel":
        pts = np.asarray(points_xyz, float)
        h = fit_homography(pixels, pts[:, :2])
        err = [np.linalg.norm(apply_homography(h, uv) - p[:2]) for uv, p in zip(pixels, pts)]
        return cls(h.tolist(), float(np.median(pts[:, 2])), tray or [],
                   float(np.sqrt(np.mean(np.square(err))) * 1000))

    def to_table(self, u: float, v: float) -> tuple[float, float]:
        x, y = apply_homography(self.homography, (u, v))
        return float(x), float(y)

    def in_tray(self, xy) -> bool:
        return not self.tray or point_in_polygon(xy, self.tray)
